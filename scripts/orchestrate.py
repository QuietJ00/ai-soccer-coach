#!/usr/bin/env python3
"""Multi-agent orchestrator.

For each open, unclaimed GitHub issue labelled ``agent:<name>``:

    claim issue (scripts/start_task.sh)
      -> run the agent headless in its worktree (codex exec / claude -p)
      -> gate: area check + ruff + pytest   (retry with the failure log, --max-fix times)
      -> push + open PR
      -> a second agent reviews the diff    (send back for fixes, --max-review times)
      -> default: STOP, a human merges.
         --auto: wait for CI (fix failures), merge only on APPROVE + green CI,
                 then the next round picks up newly unblocked issues; when nothing is
                 left, a planner agent files the next issues. Stops when the planner
                 says the project is done, nothing progresses, or --max-rounds is hit.

Usage (from any checkout of the repo):

    scripts/orchestrate.py --dry-run                 # show what would run, touch nothing
    scripts/orchestrate.py                           # claude + codex, one issue each
    scripts/orchestrate.py --auto                    # merge + continue until done
    scripts/orchestrate.py --agents codex --issue 6  # a single issue
    scripts/orchestrate.py --agents antigravity --runner antigravity=claude

Only the Python standard library is used, so no pyproject.toml change is needed.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

AGENTS = ("claude", "codex", "antigravity")
RUNNERS = ("claude", "codex", "agy", "none")

# Shared contract (AGENTS.md): only a human-approved, dedicated PR may touch these.
CONTRACT = (
    "src/soccer_coach/mdp/spaces.py",
    "src/soccer_coach/mdp/transition.py",
    "docs/MDP_SPEC.md",
    "docs/DECISIONS.md",
    "pyproject.toml",
)

# Paths each agent may change (fnmatch patterns; "*" also matches "/").
ALLOWED: dict[str, tuple[str, ...]] = {
    "claude": (
        "src/soccer_coach/mdp/*",
        "src/soccer_coach/solver/*",
        "src/soccer_coach/sim/*",
        "tests/test_*.py",
    ),
    "codex": ("src/soccer_coach/data/*", "tests/test_data*.py"),
    "antigravity": (
        "src/soccer_coach/viz/*",
        "notebooks/*",
        "docs/presentation/*",
        "tests/test_viz*.py",
    ),
}
# Carve-outs from an agent's broad patterns that belong to someone else.
DENIED: dict[str, tuple[str, ...]] = {
    "claude": ("tests/test_data*", "tests/test_viz*", "tests/test_spaces*"),
    "codex": (),
    "antigravity": (),
}

DEFAULT_RUNNER = {"claude": "claude", "codex": "codex", "antigravity": "agy"}
# Reviewer defaults to a different model family than the author.
DEFAULT_REVIEWER = {"claude": "codex", "codex": "claude", "antigravity": "codex"}

# (model, effort) per runner. Mid-tier on purpose so a long --auto run does not burn quota.
# agy encodes the effort in the model name, so its effort is left empty.
DEFAULT_MODELS: dict[str, tuple[str, str]] = {
    "claude": ("opus", "medium"),
    "codex": ("gpt-6.1-sol", "high"),
    "agy": ("gemini-4-neon-medium", ""),
}
RUNNER_BINARY = {"claude": "claude", "codex": "codex", "agy": "agy"}

GATE_STEPS: tuple[tuple[str, ...], ...] = (
    (".venv/bin/ruff", "check", "."),
    (".venv/bin/ruff", "format", "--check", "."),
    (".venv/bin/pytest", "-q"),
)
GATE_TEXT = ".venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/pytest -q"

MAX_DIFF_CHARS = 150_000
TAIL_LINES = 80
CI_POLL_SECONDS = 30
MERGE_METHODS = ("squash", "merge", "rebase")

_print_lock = threading.Lock()


# --------------------------------------------------------------------------- pure helpers


def strip_area_tag(title: str) -> str:
    """'[data] Estimate goal rates' -> 'Estimate goal rates'."""
    return re.sub(r"^\s*\[[^\]]*\]\s*", "", title)


def slugify(title: str, max_words: int = 4) -> str:
    """'[data] Estimate goal rates (Poisson…)' -> 'estimate-goal-rates-poisson'."""
    words = re.findall(r"[a-z0-9]+", strip_area_tag(title).lower())
    return "-".join(words[:max_words]) or "task"


def area_violations(agent: str, changed: Sequence[str]) -> list[str]:
    """Return a human-readable reason for every changed path the agent may not touch."""
    problems: list[str] = []
    for path in changed:
        if path in CONTRACT:
            problems.append(f"{path}: 공유 계약 파일 (사람 승인 + 별도 PR 필요)")
        elif any(fnmatch.fnmatch(path, p) for p in DENIED[agent]) or not any(
            fnmatch.fnmatch(path, p) for p in ALLOWED[agent]
        ):
            problems.append(f"{path}: {agent} 담당 영역 밖")
    return problems


def parse_marker(text: str, marker: str) -> str | None:
    """Last value of a `MARKER: value` line, tolerating markdown bold/backticks."""
    pattern = rf"^[\s>*`_-]*{marker}\s*[:：]\s*[*`_]*\s*(.+?)\s*[*`_]*\s*$"
    found = re.findall(pattern, text, flags=re.MULTILINE)
    return found[-1] if found else None


def parse_verdict(text: str) -> str | None:
    value = parse_marker(text, "VERDICT")
    if value is None:
        return None
    value = value.upper()
    if value.startswith("APPROVE"):
        return "APPROVE"
    if value.startswith("CHANGES"):
        return "CHANGES"
    return None


_DEPENDS = re.compile(r"(?:depends on|blocked by|선행)\s*[:：]?\s*((?:#\d+[\s,]*)+)", re.I)


def dependencies(body: str | None) -> set[int]:
    """Issue numbers named in 'Depends on #5', 'Blocked by #4, #5' or '선행: #5' lines."""
    deps: set[int] = set()
    for group in _DEPENDS.findall(body or ""):
        deps.update(int(n) for n in re.findall(r"#(\d+)", group))
    return deps


def eligible_issues(
    issues: Sequence[dict], only: Sequence[int] = (), open_numbers: set[int] | None = None
) -> list[dict]:
    """Open issues not yet claimed (AGENTS.md: never touch `status:in-progress`)
    whose declared dependencies are all closed."""
    open_numbers = open_numbers or set()
    picked = []
    for issue in sorted(issues, key=lambda i: i["number"]):
        labels = {lab["name"] for lab in issue.get("labels", [])}
        if "status:in-progress" in labels:
            continue
        if only and issue["number"] not in only:
            continue
        if dependencies(issue.get("body")) & open_numbers:
            continue
        picked.append(issue)
    return picked


def ci_state(checks: Sequence[dict]) -> str:
    """Fold `gh pr checks --json bucket` rows into pass / fail / pending."""
    buckets = [c.get("bucket", "pending") for c in checks]
    if not buckets:
        return "pending"  # the run has not registered yet
    if any(b in ("fail", "cancel") for b in buckets):
        return "fail"
    if any(b == "pending" for b in buckets):
        return "pending"
    return "pass"


def extract_json(text: str) -> object | None:
    """The last ```json fenced block, else the outermost {...} in the text."""
    fenced = re.findall(r"```(?:json)?\s*\n(.*?)```", text, flags=re.S)
    candidates = [*reversed(fenced)]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for raw in candidates:
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            continue
    return None


@dataclass
class Plan:
    done: bool
    issues: list[dict]
    needs_human: list[str]


def parse_plan(text: str, agents: Sequence[str], max_new: int) -> Plan | None:
    """Validate the planner's JSON. Drops issues for agents that cannot run."""
    data = extract_json(text)
    if not isinstance(data, dict):
        return None
    issues = []
    for raw in data.get("issues") or []:
        if not isinstance(raw, dict):
            continue
        agent, title = raw.get("agent"), str(raw.get("title") or "").strip()
        if agent not in agents or not title:
            continue
        issues.append(
            {
                "agent": agent,
                "title": title,
                "body": str(raw.get("body") or "").strip(),
                "depends_on": [int(d) for d in raw.get("depends_on") or [] if str(d).isdigit()],
                "after": [int(i) for i in raw.get("after") or [] if str(i).isdigit()],
            }
        )
    issues = issues[:max_new]
    for i, issue in enumerate(issues):  # "after" may only point at earlier items
        issue["after"] = [j for j in issue["after"] if 0 <= j < i]
    needs = [str(x) for x in data.get("needs_human") or []]
    return Plan(done=bool(data.get("done")) and not issues, issues=issues, needs_human=needs)


def branch_issue(agent: str, branch: str) -> int | None:
    """'codex/6-estimate-goal-rates' -> 6 for that agent's own task branches."""
    match = re.fullmatch(rf"{re.escape(agent)}/(\d+)-[\w.-]+", branch)
    return int(match.group(1)) if match else None


def first_paragraph(text: str, limit: int = 300) -> str:
    """First prose paragraph of an agent's final message, skipping marker lines."""
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [ln for ln in block.splitlines() if not re.match(r"\s*(BLOCKED|SUMMARY)\s*:", ln)]
        para = " ".join(" ".join(lines).split())
        if para:
            return para[:limit]
    return ""


def commit_message(agent: str, issue: int, summary: str) -> str:
    """First line from the agent's SUMMARY (short), full summary in the body."""
    summary = " ".join(summary.split())
    subject = summary if len(summary) <= 72 else summary[:69].rstrip() + "..."
    head = f"[{agent}] #{issue} {subject or 'implement issue'}"
    return head if subject == summary else f"{head}\n\n{summary}"


def tail(text: str, n: int = TAIL_LINES) -> str:
    lines = text.rstrip().splitlines()
    return "\n".join(lines[-n:])


def parse_models(
    model_args: Sequence[str], effort_args: Sequence[str]
) -> dict[str, tuple[str, str]]:
    """Apply `--model RUNNER=MODEL` / `--effort RUNNER=LEVEL` on top of DEFAULT_MODELS."""
    models = dict(DEFAULT_MODELS)
    for values, slot in ((model_args, 0), (effort_args, 1)):
        for item in values:
            runner, sep, value = item.partition("=")
            if not sep or runner not in DEFAULT_MODELS or not value:
                raise SystemExit(
                    f"잘못된 지정: {item!r} (형식 RUNNER=값, RUNNER는 claude/codex/agy)"
                )
            pair = list(models[runner])
            pair[slot] = value
            models[runner] = (pair[0], pair[1])
    return models


def parse_assignments(values: Sequence[str], defaults: dict[str, str]) -> dict[str, str]:
    """['antigravity=claude'] -> defaults updated, validated."""
    out = dict(defaults)
    for item in values:
        agent, sep, runner = item.partition("=")
        if not sep or agent not in AGENTS or runner not in RUNNERS:
            raise SystemExit(f"잘못된 지정: {item!r} (형식 AGENT=RUNNER, RUNNER는 {RUNNERS})")
        out[agent] = runner
    return out


# --------------------------------------------------------------------------- prompts


def author_prompt(
    agent: str,
    issue: dict,
    branch: str,
    guide: str,
    feedback: str | None = None,
    *,
    runner: str = "",
) -> str:
    allowed = ", ".join(ALLOWED[agent])
    parts = [
        f"너는 이 저장소의 **{agent}** 에이전트다.",
        "사람 없이 자동 실행 중이라 질문해도 답할 사람이 없다.",
        "먼저 AGENTS.md를 읽고 따른다.",
        "판단이 필요하면 보수적으로 정하고 결정 이유를 커밋 메시지에 남긴다.",
        "",
        f"## 이번 작업: GitHub 이슈 #{issue['number']} {issue['title']}",
        issue.get("body") or "(본문 없음)",
        "",
        "## 오케스트레이터 규칙 (AGENTS.md보다 우선하는 부분)",
        f"- 브랜치 `{branch}`가 이미 체크아웃되어 있다. 브랜치를 바꾸거나 새로 만들지 마라.",
        "- push, PR 생성, 이슈 라벨·코멘트는 오케스트레이터가 한다.",
        "  `git push`와 `gh` 명령은 쓰지 마라.",
        f"- 수정 가능한 경로: {allowed}",
        f"- 공유 계약 파일은 절대 수정하지 마라: {', '.join(CONTRACT)}",
        f"- 끝내기 전에 완료 기준을 통과시켜라: `{GATE_TEXT}`",
        "- **커밋하지 마라** (`git add`/`git commit` 금지). 샌드박스가 .git 쓰기를 막을 수 있다.",
        "  변경은 작업 디렉터리에 두면 오케스트레이터가 SUMMARY를 메시지로 커밋한다.",
        "- 사람의 결정 없이는 진행할 수 없으면 마지막 줄에 `BLOCKED: <이유>`만 쓰고 멈춰라.",
        "- 다 끝나면 마지막 줄에 `SUMMARY: <무엇을 했는지 한두 문장>`을 써라.",
    ]
    if runner == "agy":
        parts += [
            "",
            "## 셸 명령 제한 (중요)",
            "이 실행에서는 아래 명령만 쓸 수 있다. 목록에 없는 명령을 한 번이라도 쓰면 실행 전체가",
            "즉시 중단되고 작업이 모두 무효가 된다.",
            "`" + "`, `".join(agy_command_names()) + "`",
            "- 명령은 한 번에 하나씩 실행하라. `&&`, `;`, `|`로 묶지 마라.",
            "- 파일 읽기와 수정은 가능하면 셸 대신 파일 도구로 하라.",
            "- 다른 도구가 필요하면 `.venv/bin/python -c ...`나",
            "  `.venv/bin/python 스크립트.py`로 하라.",
        ]
    if guide:
        parts += [
            "",
            "## 참고 지침 (사람이 쓴 작업 프롬프트)",
            "이 지침의 브랜치 생성·push·PR 단계는 무시하고 위 오케스트레이터 규칙을 따른다.",
            "",
            guide,
        ]
    if feedback:
        parts += [
            "",
            "## 이전 시도에 대한 피드백 — 이것부터 고쳐라",
            "이전 작업은 브랜치와 작업 디렉터리에 남아 있다.",
            "처음부터 다시 하지 말고 아래 문제만 고쳐라.",
            "",
            feedback,
        ]
    return "\n".join(parts)


def review_prompt(agent: str, issue: dict, diff: str) -> str:
    if len(diff) > MAX_DIFF_CHARS:
        diff = diff[:MAX_DIFF_CHARS] + "\n... (diff 잘림)"
    return "\n".join(
        [
            "너는 이 저장소의 코드 리뷰어다.",
            f"**{agent}** 에이전트가 이슈 #{issue['number']}를 위해 만든 변경을 리뷰한다.",
            "파일은 수정하지 마라 (읽기 전용). AGENTS.md와 docs/MDP_SPEC.md를 참고해도 된다.",
            "",
            f"## 이슈 #{issue['number']} {issue['title']}",
            issue.get("body") or "(본문 없음)",
            "",
            "## 지적할 것 (이것만)",
            "- 버그, 잘못된 계산, 확률 합이 1이 아닌 경우 등 정확성 문제",
            "- 이슈 요구사항 누락",
            "- 담당 영역·공유 계약 위반",
            "- 새 기능에 테스트가 없거나 테스트가 실제로 검증하지 못하는 경우",
            "스타일 취향, 사소한 이름 문제는 지적하지 마라.",
            "",
            "## 출력 형식",
            "문제마다 한 줄: `파일:줄 — 문제 — 고치는 방법`. 문제가 없으면 '문제 없음'.",
            "마지막 줄은 반드시 `VERDICT: APPROVE` 또는 `VERDICT: CHANGES` 중 하나.",
            "",
            "## diff (origin/main...HEAD)",
            "```diff",
            diff,
            "```",
        ]
    )


def planner_prompt(agents: Sequence[str], state: str, guide: str, max_new: int) -> str:
    areas = "\n".join(f"- {a}: {', '.join(ALLOWED[a])}" for a in agents)
    today = datetime.now().strftime("%Y-%m-%d")
    return "\n".join(
        [
            "너는 이 저장소의 프로젝트 리드다. 오늘은 " + today + ".",
            "열린 이슈가 다 처리돼서 다음에 할 작업을 정해야 한다.",
            "파일은 수정하지 마라 (읽기 전용).",
            "",
            "## 먼저 읽을 것",
            "- AGENTS.md, README.md, docs/MDP_SPEC.md, docs/ 아래 로드맵·발표 자료",
            "- 아래 '사람이 쓴 작업 지침' (있으면)",
            "- 최신 코드는 `git show origin/main:<경로>`, `git log origin/main`으로 본다.",
            "",
            "## 목표",
            "COSE361 학기 프로젝트(MDP 축구 코치)를 완성한다: 데이터로 추정한 전이모델 → Value",
            "Iteration 정책 → 시뮬레이션·베이스라인 비교 → 시각화 → 보고서/발표 자료.",
            "마감(중간보고 11/30 등)에 가까운 일을 먼저 한다.",
            "",
            "## 이슈를 만들 수 있는 에이전트와 영역 (이 밖의 에이전트에게는 배정하지 마라)",
            areas,
            "",
            "## 규칙",
            f"- 최대 {max_new}개. 각 이슈는 PR 하나, 에이전트 한 번 실행(45분 안)으로 끝날 크기.",
            "- 이미 열려 있거나 끝난 이슈와 겹치지 않게 한다.",
            "- 각 이슈가 만들거나 고치는 파일은 **모두 그 에이전트 영역 안**이어야 한다(위 목록).",
            "  다른 영역에 넘길 결과물(CSV 등)도 자기 영역 경로에 두고,",
            "  받는 쪽 이슈가 그 경로를 읽게 한다.",
            "  영역 밖 파일을 쓰게 하면 완료 검사에서 반드시 실패한다.",
            "- 공유 계약 파일(spaces.py, transition.py, MDP_SPEC.md, pyproject.toml) 변경이나",
            "  사람만 할 수 있는 일(발표, 제출, 과제 해석 결정)은 이슈 대신 needs_human에 적는다.",
            "- 본문에 완료 조건과 관련 강의 개념을 적는다.",
            "- 선행 작업이 있으면 depends_on(기존 이슈 번호)",
            "  또는 after(이 목록 안의 앞 항목 index)를 쓴다.",
            "- 수업 범위에서 할 일이 더 없으면 done을 true로 하고 issues는 비운다.",
            "",
            "## 현재 상태",
            state,
            "",
            "## 사람이 쓴 작업 지침",
            guide or "(없음)",
            "",
            "## 출력 (마지막에 json 블록 하나만)",
            "```json",
            '{"done": false, "issues": [{"agent": "claude", "title": "[sim] ...", "body": "...",',
            '  "depends_on": [6], "after": []}], "needs_human": ["..."]}',
            "```",
        ]
    )


# --------------------------------------------------------------------------- shell plumbing


@dataclass
class Ctx:
    main_repo: Path
    worktrees: Path
    prompt_dir: Path
    log_dir: Path
    dry_run: bool
    timeout: int
    max_budget_usd: float | None
    auto_merge: bool = False
    merge_method: str = "squash"
    ci_timeout: int = 30 * 60
    runner_max_wait: int = 6 * 3600
    models: dict[str, tuple[str, str]] = field(default_factory=lambda: dict(DEFAULT_MODELS))


def sh(
    cmd: Sequence[str],
    cwd: Path,
    *,
    check: bool = True,
    stdin: str | None = None,
    timeout: int | None = 600,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    full_env = {**os.environ, **(env or {})}
    proc = subprocess.run(
        list(cmd),
        cwd=cwd,
        input=stdin,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=full_env,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"명령 실패 ({proc.returncode}): {' '.join(cmd)}\n{tail(proc.stdout + proc.stderr, 30)}"
        )
    return proc


def runner_command(
    runner: str,
    cwd: Path,
    git_dir: Path,
    last_msg: Path,
    *,
    read_only: bool,
    budget: float | None,
    models: dict[str, tuple[str, str]] | None = None,
) -> list[str]:
    """argv for one headless agent run, without the prompt (see `invocation`)."""
    model, effort = (models or DEFAULT_MODELS).get(runner, ("", ""))
    if runner == "codex":
        cmd = ["codex", "exec", "-C", str(cwd), "-o", str(last_msg)]
        if model:
            cmd += ["-m", model]
        if effort:
            cmd += ["-c", f'model_reasoning_effort="{effort}"']
        if read_only:
            cmd += ["-s", "read-only"]
        else:
            # Worktree commits write into the main repo's .git, outside the workspace root.
            cmd += ["-s", "workspace-write", "--add-dir", str(git_dir)]
        return [*cmd, "-"]
    if runner == "claude":
        cmd = ["claude", "-p", "--no-session-persistence"]
        if model:
            cmd += ["--model", model]
        if effort:
            cmd += ["--effort", effort]
        if budget is not None:
            cmd += ["--max-budget-usd", str(budget)]
        # Tool lists are variadic, so each rule is its own argv item and they go last.
        if read_only:
            return [
                *cmd,
                "--allowedTools",
                *(
                    "Read",
                    "Grep",
                    "Glob",
                    "Bash(git diff:*)",
                    "Bash(git log:*)",
                    "Bash(git show:*)",
                ),
            ]
        return [
            *cmd,
            "--permission-mode",
            "acceptEdits",
            "--add-dir",
            str(git_dir),
            "--disallowedTools",
            *CLAUDE_DENY,
            "--allowedTools",
            *CLAUDE_ALLOW,
        ]
    if runner == "agy":
        cmd = ["agy"]
        if model:
            cmd += ["--model", model]
        if effort:
            cmd += ["--effort", effort]
        if read_only:
            # Tested: even without --mode, headless agy still deletes files, and "plan" writes a
            # plan document instead of answering. There is no safe read-only mode, so agy is
            # an author only — never a reviewer or planner.
            raise ValueError("agy has no enforceable read-only mode; use it as an author only")
        settings = {"permissions": {"allow": list(AGY_ALLOW), "deny": list(AGY_DENY)}}
        return [
            *cmd,
            "--mode",
            "accept-edits",
            "--add-dir",
            str(git_dir),
            "--settings",
            json.dumps(settings),
        ]
    raise ValueError(f"runner {runner!r} cannot be executed")


def invocation(runner: str, cmd: list[str], prompt: str) -> tuple[list[str], str | None]:
    """codex/claude read the prompt from stdin; agy only takes it as the -p argument."""
    if runner == "agy":
        return [*cmd, "-p", prompt], None
    return cmd, prompt


CLAUDE_ALLOW = (
    "Read",
    "Edit",
    "Write",
    "Grep",
    "Glob",
    "Bash(git:*)",
    "Bash(.venv/bin/*)",
    "Bash(python3:*)",
    "Bash(ls:*)",
    "Bash(mkdir:*)",
)
CLAUDE_DENY = (
    "Bash(git push:*)",
    "Bash(git switch:*)",
    "Bash(git checkout:*)",
    "Bash(git reset --hard:*)",
    "Bash(gh:*)",
)
# agy matches command rules by program (and sub-command) name.
# Headless agy aborts the whole run (no output) on any command outside this list, so it
# covers the everyday read/inspect commands too. File edits go through agy's edit tool.
AGY_ALLOW = (
    "command(git)",
    "command(.venv/bin/ruff)",
    "command(.venv/bin/pytest)",
    "command(.venv/bin/python)",
    "command(.venv/bin/pip)",
    "command(.venv/bin/jupyter)",
    "command(python3)",
    "command(ls)",
    "command(cat)",
    "command(head)",
    "command(tail)",
    "command(grep)",
    "command(rg)",
    "command(find)",
    "command(wc)",
    "command(sort)",
    "command(uniq)",
    "command(diff)",
    "command(echo)",
    "command(printf)",
    "command(pwd)",
    "command(cd)",
    "command(which)",
    "command(file)",
    "command(stat)",
    "command(du)",
    "command(mkdir)",
    "command(touch)",
    "command(cp)",
    "command(mv)",
)
AGY_DENIED_MARK = "auto-denied"


def agy_command_names() -> list[str]:
    return [rule[len("command(") : -1] for rule in AGY_ALLOW]


# The CLI itself could not work (usage limit, auth). Such a run says nothing about the
# code, so it must never count as a review verdict or a failed build attempt.
RUNNER_RETRY_SECONDS = 15 * 60
_RUNNER_DOWN = re.compile(
    r"hit your [\w -]*limit|usage limit|rate[ -]?limit|quota exceeded|limit · resets"
    r"|insufficient (?:credits|quota)|credit balance|not logged in|unauthori[sz]ed"
    r"|authentication (?:failed|error)|invalid api key",
    re.I,
)


class RunnerUnavailable(RuntimeError):
    """A CLI stayed unusable (limit, auth) for longer than --max-wait-hours."""


_ANSWER_MARKER = re.compile(r"^[\s>*`_-]*(?:VERDICT|SUMMARY|BLOCKED)\s*[:：]", re.M)
FAILURE_TAIL_LINES = 15


def runner_failure(reply: str, output: str, returncode: int | None) -> str | None:
    """Why a run produced no usable answer because the CLI failed, or None if it worked.

    Only the reply and the last few log lines are checked: codex echoes the whole session
    (prompt, diffs, git log) to stderr, and that text can mention "usage limit" itself.
    """
    if AGY_DENIED_MARK in output:
        return None  # the agent used a forbidden command; handled as build feedback
    if _ANSWER_MARKER.search(reply) or isinstance(extract_json(reply), dict):
        return None  # a real answer (verdict, summary, plan) means the CLI worked
    if len(reply.strip()) < 600:
        recent = [*reply.splitlines(), *output.splitlines()[-FAILURE_TAIL_LINES:]]
        for line in recent:
            if _RUNNER_DOWN.search(line):
                return line.strip()[:200]
    if returncode not in (0, None) and not reply.strip():
        return f"exit code {returncode}, 출력 없음"
    return None


def ping_runner(runner: str, cwd: Path, git_dir: Path, models: dict[str, tuple[str, str]]) -> bool:
    last = Path(tempfile.gettempdir()) / f"orchestrate-ping-{runner}.txt"
    cmd = runner_command(
        runner, cwd, git_dir, last, read_only=runner != "agy", budget=None, models=models
    )
    argv, stdin = invocation(runner, cmd, "Reply with exactly: PONG")
    try:
        proc = sh(argv, cwd, check=False, stdin=stdin, timeout=300)
    except subprocess.TimeoutExpired:
        return False
    output = proc.stdout + proc.stderr
    return "PONG" in proc.stdout and runner_failure(proc.stdout, output, proc.returncode) is None


def wait_for_runner(
    runner: str,
    cwd: Path,
    git_dir: Path,
    models: dict[str, tuple[str, str]],
    max_wait: int,
    log,
) -> bool:
    """Ping the CLI every RUNNER_RETRY_SECONDS until it answers again, up to max_wait."""
    deadline = time.monotonic() + max_wait
    while time.monotonic() < deadline:
        time.sleep(max(0.0, min(RUNNER_RETRY_SECONDS, deadline - time.monotonic())))
        if ping_runner(runner, cwd, git_dir, models):
            return True
        log(f"{runner} 아직 사용 불가 — {RUNNER_RETRY_SECONDS // 60}분 뒤 다시 확인")
    return False


AGY_DENY = (
    "command(git push)",
    "command(git switch)",
    "command(git checkout)",
    "command(git reset)",
    "command(gh)",
)


class Job:
    """One agent working through its issues in its own worktree."""

    def __init__(
        self,
        ctx: Ctx,
        agent: str,
        runner: str,
        reviewer: str,
        *,
        max_issues: int,
        max_fix: int,
        max_review: int,
        only: Sequence[int],
    ) -> None:
        self.ctx = ctx
        self.agent = agent
        self.runner = runner
        self.reviewer = reviewer
        self.max_issues = max_issues
        self.max_fix = max_fix
        self.max_review = max_review
        self.only = only
        self.wt = ctx.worktrees / agent
        self.git_dir = ctx.main_repo / ".git"
        self.last_summary = ""
        self.last_output = ""
        self.last_failure: str | None = None

    # ---------------------------------------------------------------- logging

    def log(self, msg: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        with _print_lock:
            print(f"{stamp} [{self.agent}] {msg}", flush=True)

    def write_log(self, name: str, text: str) -> Path:
        path = self.ctx.log_dir / f"{self.agent}-{name}"
        path.write_text(text, encoding="utf-8")
        return path

    # ---------------------------------------------------------------- steps

    def guide_text(self) -> str:
        files = sorted(self.ctx.prompt_dir.glob(f"{self.agent}_*.md"))
        return "\n\n".join(f.read_text(encoding="utf-8") for f in files)

    def fetch_issues(self) -> list[dict]:
        out = sh(
            [
                "gh",
                "issue",
                "list",
                "--state",
                "open",
                "--label",
                f"agent:{self.agent}",
                "--limit",
                "100",
                "--json",
                "number,title,body,labels",
            ],
            self.ctx.main_repo,
        ).stdout
        all_open = sh(
            ["gh", "issue", "list", "--state", "open", "--limit", "500", "--json", "number"],
            self.ctx.main_repo,
        ).stdout
        open_numbers = {i["number"] for i in json.loads(all_open)}
        issues = json.loads(out)
        picked = eligible_issues(issues, self.only, open_numbers)
        for issue in issues:
            waiting = dependencies(issue.get("body")) & open_numbers
            if waiting and issue not in picked:
                self.log(f"#{issue['number']} 대기: 선행 이슈 {sorted(waiting)}가 아직 열려 있음")
        return picked[: self.max_issues]

    def run_agent(self, runner: str, prompt: str, tag: str, *, read_only: bool) -> str:
        last = self.ctx.log_dir / f"{self.agent}-{tag}.last.txt"
        cmd = runner_command(
            runner,
            self.wt,
            self.git_dir,
            last,
            read_only=read_only,
            budget=self.ctx.max_budget_usd,
            models=self.ctx.models,
        )
        argv, stdin = invocation(runner, cmd, prompt)
        self.write_log(f"{tag}.prompt.md", prompt)
        model = self.ctx.models.get(runner, ("", ""))[0]
        self.log(f"{tag}: {runner}({model}) 실행 중 (최대 {self.ctx.timeout // 60}분)")
        started = time.monotonic()
        returncode: int | None = None
        try:
            proc = sh(argv, self.wt, check=False, stdin=stdin, timeout=self.ctx.timeout)
            reply = proc.stdout
            returncode = proc.returncode
            output = proc.stdout + ("\n[stderr]\n" + proc.stderr if proc.stderr else "")
        except subprocess.TimeoutExpired as exc:
            partial = exc.stdout or ""
            if isinstance(partial, bytes):
                partial = partial.decode("utf-8", "replace")
            reply = partial
            output = f"TIMEOUT after {self.ctx.timeout}s\n{partial}"
        self.write_log(f"{tag}.out.txt", output)
        self.last_output = output
        self.last_failure = runner_failure(reply, output, returncode)
        self.log(f"{tag}: 끝 ({(time.monotonic() - started) / 60:.1f}분)")
        if runner == "codex" and last.exists():
            return last.read_text(encoding="utf-8")
        return reply

    def run_agent_reliably(self, runner: str, prompt: str, tag: str, *, read_only: bool) -> str:
        """run_agent, but a usage-limit/auth failure waits for the CLI and retries instead of
        being read as the agent's answer."""
        retry = 0
        while True:
            name = tag if retry == 0 else f"{tag}-retry{retry}"
            reply = self.run_agent(runner, prompt, name, read_only=read_only)
            if not self.last_failure:
                return reply
            reason = self.last_failure
            self.log(f"{name}: {runner} 사용 불가 ({reason}) — 풀릴 때까지 기다렸다가 다시 실행")
            notify(f"{runner} 사용 불가, 대기 중: {reason}")
            if not wait_for_runner(
                runner, self.wt, self.git_dir, self.ctx.models, self.ctx.runner_max_wait, self.log
            ):
                raise RunnerUnavailable(f"{runner} 사용 불가: {reason}")
            self.log(f"{runner} 다시 사용 가능 — {tag} 재실행")
            retry += 1

    def commit_changes(self, issue: int) -> None:
        """Agents never commit (sandboxes may block .git); the orchestrator does it for them."""
        if sh(["git", "status", "--porcelain"], self.wt).stdout.strip():
            sh(["git", "add", "-A"], self.wt)
            message = commit_message(self.agent, issue, self.last_summary)
            sh(["git", "commit", "-q", "-F", "-"], self.wt, stdin=message)
            self.log(f"#{issue} 변경 커밋: {message.splitlines()[0]}")

    def gate(self) -> tuple[bool, str]:
        changed = sh(["git", "diff", "--name-only", "origin/main...HEAD"], self.wt).stdout.split()
        if not changed:
            return False, "origin/main 대비 변경이 없다. 이슈를 구현하라."
        report: list[str] = []
        problems = area_violations(self.agent, changed)
        if problems:
            report.append("### 영역 위반 (이 파일들의 변경을 되돌려라)\n" + "\n".join(problems))
        for step in GATE_STEPS:
            proc = sh(step, self.wt, check=False, timeout=1800)
            if proc.returncode != 0:
                report.append(
                    f"### `{' '.join(step)}` 실패\n```\n{tail(proc.stdout + proc.stderr)}\n```"
                )
        return not report, "\n\n".join(report)

    def build_until_green(
        self,
        issue: dict,
        branch: str,
        guide: str,
        feedback: str | None,
        *,
        check_first: bool = False,
    ) -> bool:
        n = issue["number"]
        if check_first:  # resuming: the work may already be done and only need a commit
            self.commit_changes(n)
            ok, report = self.gate()
            if ok:
                self.log(f"#{n} 남아 있던 작업이 완료 검사를 통과함")
                return True
            self.write_log(f"{n}-gate0.md", report)
            feedback = "완료 검사가 실패했다:\n\n" + report
        for attempt in range(1, self.max_fix + 2):
            prompt = author_prompt(self.agent, issue, branch, guide, feedback, runner=self.runner)
            reply = self.run_agent_reliably(
                self.runner, prompt, f"{n}-build{attempt}", read_only=False
            )
            blocked = parse_marker(reply, "BLOCKED")
            if blocked:
                self.log(f"#{n} 에이전트가 멈춤: {blocked}")
                self.last_summary = f"BLOCKED: {blocked}"
                return False
            self.last_summary = parse_marker(reply, "SUMMARY") or self.last_summary
            self.commit_changes(n)
            ok, report = self.gate()
            if ok:
                self.log(f"#{n} 완료 검사 통과 (시도 {attempt})")
                return True
            if self.runner == "agy" and AGY_DENIED_MARK in self.last_output:
                report = (
                    "### 실행이 중단됨\n허용되지 않은 셸 명령을 써서 agy 실행 전체가 중단됐다. "
                    "'셸 명령 제한'의 목록에 있는 명령만, 하나씩 써라.\n\n" + report
                )
                self.log(f"#{n} agy가 허용되지 않은 명령을 써서 중단됨")
            self.write_log(f"{n}-gate{attempt}.md", report)
            self.log(f"#{n} 완료 검사 실패 (시도 {attempt}/{self.max_fix + 1})")
            feedback = "완료 검사가 실패했다:\n\n" + report
        return False

    def open_pr(self, issue: dict) -> str:
        n = issue["number"]
        sh(["git", "push", "-u", "origin", "HEAD"], self.wt)
        merge_note = (
            "리뷰 APPROVE + CI 통과 시 자동 머지된다."
            if self.ctx.auto_merge
            else "머지는 사람이 한다."
        )
        body = (
            f"Closes #{n}\n\n{self.last_summary or ''}\n\n---\n"
            f"자동 생성: `scripts/orchestrate.py` (작성 {self.runner}, 리뷰 {self.reviewer}). "
            + merge_note
        )
        url = sh(
            [
                "gh",
                "pr",
                "create",
                "--head",
                sh(["git", "branch", "--show-current"], self.wt).stdout.strip(),
                "--title",
                f"[{self.agent}] #{n} {strip_area_tag(issue['title'])}",
                "--body",
                body,
            ],
            self.wt,
        ).stdout.strip()
        self.log(f"#{n} PR 생성: {url}")
        return url

    def wait_ci(self, pr: str) -> tuple[str, str]:
        """Poll the PR's checks until they settle. Returns (pass|fail|timeout, failure log)."""
        deadline = time.monotonic() + self.ctx.ci_timeout
        time.sleep(CI_POLL_SECONDS)  # give GitHub a moment to register the new run
        while True:
            proc = sh(
                ["gh", "pr", "checks", pr, "--json", "name,bucket,link"], self.wt, check=False
            )
            try:
                checks = json.loads(proc.stdout or "[]")
            except json.JSONDecodeError:
                checks = []
            state = ci_state(checks)
            if state == "pass":
                return "pass", ""
            if state == "fail":
                return "fail", self.ci_failure_log(checks)
            if time.monotonic() > deadline:
                return "timeout", ""
            time.sleep(CI_POLL_SECONDS)

    def ci_failure_log(self, checks: Sequence[dict]) -> str:
        logs = []
        for check in checks:
            if check.get("bucket") != "fail":
                continue
            match = re.search(r"/runs/(\d+)", check.get("link", ""))
            if match:
                out = sh(
                    ["gh", "run", "view", match.group(1), "--log-failed"], self.wt, check=False
                )
                logs.append(f"### CI `{check.get('name')}` 실패\n```\n{tail(out.stdout)}\n```")
        return "\n\n".join(logs) or "CI가 실패했다 (로그를 가져오지 못함)."

    def try_merge(self, pr: str) -> tuple[bool, str]:
        proc = sh(["gh", "pr", "merge", pr, f"--{self.ctx.merge_method}"], self.wt, check=False)
        return proc.returncode == 0, tail(proc.stdout + proc.stderr, 10)

    def rebase_onto_main(self) -> bool:
        """Bring our own branch up to date after another PR merged first."""
        sh(["git", "fetch", "origin"], self.wt)
        if sh(["git", "rebase", "origin/main"], self.wt, check=False).returncode != 0:
            sh(["git", "rebase", "--abort"], self.wt, check=False)
            return False
        ok, _ = self.gate()
        if ok:
            sh(["git", "push", "--force-with-lease"], self.wt)
        return ok

    def merge_loop(self, issue: dict, branch: str, guide: str, pr: str) -> tuple[bool, str]:
        """After review approval: wait for CI, fix CI failures, merge. Never merges red CI."""
        n = issue["number"]
        rebased = False
        for attempt in range(1, self.max_fix + 2):
            self.log(f"#{n} CI 기다리는 중")
            state, log = self.wait_ci(pr)
            if state == "timeout":
                return False, "CI 시간 초과 — 사람 확인 필요"
            if state == "fail":
                self.write_log(f"{n}-ci{attempt}.md", log)
                self.log(f"#{n} CI 실패 (시도 {attempt}/{self.max_fix + 1})")
                if attempt > self.max_fix:
                    return False, "CI 실패가 계속됨 — 사람 확인 필요"
                if not self.build_until_green(issue, branch, guide, "CI가 실패했다:\n\n" + log):
                    sh(["git", "push"], self.wt, check=False)
                    return False, "CI 수정 중 검사 실패 — 사람 확인 필요"
                sh(["git", "push"], self.wt)
                continue
            merged, out = self.try_merge(pr)
            if merged:
                self.log(f"#{n} 자동 머지 완료")
                notify(f"#{n} 자동 머지: {strip_area_tag(issue['title'])}")
                return True, "자동 머지됨"
            if rebased or not self.rebase_onto_main():
                return False, f"머지 실패 (충돌 등) — 사람 확인 필요: {out.splitlines()[-1:]}"
            rebased = True
            self.log(f"#{n} main에 맞춰 rebase 후 다시 시도")
        return False, "머지하지 못함 — 사람 확인 필요"

    def review_loop(self, issue: dict, branch: str, guide: str, pr: str) -> tuple[bool, str]:
        n = issue["number"]
        for rnd in range(1, self.max_review + 1):
            diff = sh(["git", "diff", "origin/main...HEAD"], self.wt).stdout
            reply = self.run_agent_reliably(
                self.reviewer,
                review_prompt(self.agent, issue, diff),
                f"{n}-review{rnd}",
                read_only=True,
            )
            verdict = parse_verdict(reply) or "CHANGES"
            comment = f"**자동 리뷰 {rnd}회차 ({self.reviewer})** — {verdict}\n\n{reply.strip()}"
            sh(["gh", "pr", "comment", pr, "--body-file", "-"], self.wt, stdin=comment)
            self.log(f"#{n} 리뷰 {rnd}회차: {verdict}")
            if verdict == "APPROVE":
                return True, "리뷰 통과 — 머지 대기"
            if rnd == self.max_review:
                break
            feedback = "리뷰어가 수정을 요청했다:\n\n" + reply.strip()
            if not self.build_until_green(issue, branch, guide, feedback):
                sh(["git", "push"], self.wt, check=False)
                return False, "리뷰 반영 중 검사 실패 — 사람 확인 필요"
            sh(["git", "push"], self.wt)
        return False, f"리뷰 {self.max_review}회 후에도 수정 요청 — 사람 확인 필요"

    def handle(self, issue: dict, guide: str) -> dict:
        n = issue["number"]
        slug = slugify(issue["title"])
        branch = f"{self.agent}/{n}-{slug}"
        result = {"agent": self.agent, "issue": n, "title": issue["title"], "pr": "", "status": ""}
        self.last_summary = ""
        if self.ctx.dry_run:
            prompt = author_prompt(self.agent, issue, branch, guide)
            path = self.write_log(f"{n}-build1.prompt.md", prompt)
            cmd = runner_command(
                self.runner,
                self.wt,
                self.git_dir,
                Path("last.txt"),
                read_only=False,
                budget=None,
                models=self.ctx.models,
            )
            if self.runner == "agy":  # the JSON settings blob is noise in a preview
                cmd = cmd[: cmd.index("--settings")] + ["--settings", "{…}", "-p", "<프롬프트>"]
            review_model = self.ctx.models.get(self.reviewer, ("", ""))
            self.log(f"[dry-run] #{n} → 브랜치 {branch}")
            self.log(f"[dry-run]   실행: {' '.join(cmd)}  (프롬프트 {path})")
            self.log(
                f"[dry-run]   리뷰: {self.reviewer}({' '.join(filter(None, review_model))}), "
                f"수정 최대 {self.max_fix}회, 리뷰 {self.max_review}회"
            )
            result["status"] = "dry-run"
            return result
        sh(
            ["scripts/start_task.sh", str(n), slug],
            self.wt,
            env={"AGENT_NAME": self.agent},
            timeout=120,
        )
        sh(["git", "branch", "--unset-upstream"], self.wt, check=False)
        self.log(f"#{n} 시작: {branch}")
        return self.pipeline(issue, branch, guide, result)

    def pipeline(
        self, issue: dict, branch: str, guide: str, result: dict, *, resume: bool = False
    ) -> dict:
        if not self.build_until_green(issue, branch, guide, None, check_first=resume):
            sh(["git", "push", "-u", "origin", "HEAD"], self.wt, check=False)
            if self.last_summary.startswith("BLOCKED"):
                result["status"] = self.last_summary
            else:
                result["status"] = "완료 검사 실패 — 사람 확인 필요 (브랜치 push됨, PR 없음)"
            return result
        result["pr"] = result["pr"] or self.open_pr(issue)
        if self.reviewer == "none":
            result["status"] = "PR 생성 — 리뷰 생략, 머지 대기"
            return result
        approved, result["status"] = self.review_loop(issue, branch, guide, result["pr"])
        if approved and self.ctx.auto_merge:
            result["merged"], result["status"] = self.merge_loop(issue, branch, guide, result["pr"])
        return result

    def started_by_orchestrator(self, n: int) -> bool:
        """A real (non dry-run) orchestrator run left agent output for this issue."""
        return any(self.ctx.log_dir.parent.glob(f"*/{self.agent}-{n}-build*.out.txt"))

    def previous_summary(self, n: int) -> str:
        logs = sorted(
            self.ctx.log_dir.parent.glob(f"*/{self.agent}-{n}-build*.*.txt"),
            key=lambda f: f.stat().st_mtime,
        )
        for f in reversed(logs):
            summary = parse_marker(f.read_text(encoding="utf-8", errors="replace"), "SUMMARY")
            if summary:
                return summary
        # No SUMMARY line (e.g. the run ended in BLOCKED): use the final message's first paragraph.
        for f in reversed([f for f in logs if f.name.endswith(".last.txt")]):
            paragraph = first_paragraph(f.read_text(encoding="utf-8", errors="replace"))
            if paragraph:
                return paragraph
        return ""

    def try_resume(self) -> dict | None:
        """Pick up an issue an earlier orchestrator run started but did not finish."""
        branch = sh(["git", "branch", "--show-current"], self.wt).stdout.strip()
        n = branch_issue(self.agent, branch)
        if n is None or not self.started_by_orchestrator(n):
            return None
        issue = json.loads(
            sh(
                ["gh", "issue", "view", str(n), "--json", "number,title,body,labels,state"],
                self.ctx.main_repo,
            ).stdout
        )
        if issue.get("state") != "OPEN":
            return None
        prs = json.loads(
            sh(
                ["gh", "pr", "list", "--head", branch, "--state", "open", "--json", "url"],
                self.ctx.main_repo,
            ).stdout
            or "[]"
        )
        result = {
            "agent": self.agent,
            "issue": n,
            "title": issue["title"],
            "pr": prs[0]["url"] if prs else "",
            "status": "",
        }
        self.last_summary = self.previous_summary(n)
        if self.ctx.dry_run:
            self.log(
                f"[dry-run] #{n} 이어서 진행 예정 (브랜치 {branch}, PR {result['pr'] or '없음'})"
            )
            result["status"] = "dry-run (이어서 진행)"
            return result
        self.log(f"#{n} 이전 실행에서 멈춘 작업을 이어서 진행 (브랜치 {branch})")
        try:
            return self.pipeline(issue, branch, self.guide_text(), result, resume=True)
        except Exception as exc:
            self.log(f"#{n} 오류: {exc}")
            result["status"] = f"오류: {str(exc).splitlines()[0]}"
            return result

    def run(self) -> list[dict]:
        if self.runner == "none":
            self.log("실행기가 none이라 건너뜀")
            return []
        missing = [
            r
            for r in {self.runner, self.reviewer} - {"none"}
            if shutil.which(RUNNER_BINARY[r]) is None
        ]
        if missing:
            self.log(f"CLI가 설치돼 있지 않아 건너뜀: {', '.join(missing)}")
            return []
        if not self.wt.is_dir():
            self.log(f"worktree 없음: {self.wt} (scripts/setup_worktrees.sh)")
            return []
        resumed = self.try_resume()
        if resumed is not None:
            return [resumed]
        if sh(["git", "status", "--porcelain"], self.wt).stdout.strip():
            self.log("worktree에 커밋 안 된 변경이 있어 건너뜀")
            return []
        issues = self.fetch_issues()
        if not issues:
            self.log("할 수 있는 이슈 없음 (열린 이슈가 없거나 모두 status:in-progress)")
            return []
        guide = self.guide_text()
        results: list[dict] = []
        for issue in issues:
            try:
                results.append(self.handle(issue, guide))
            except Exception as exc:  # keep other agents running
                self.log(f"#{issue['number']} 오류: {exc}")
                results.append(
                    {
                        "agent": self.agent,
                        "issue": issue["number"],
                        "title": issue["title"],
                        "pr": "",
                        "status": f"오류: {str(exc).splitlines()[0]}",
                    }
                )
        return results


# --------------------------------------------------------------------------- main


def notify(message: str) -> None:
    if sys.platform == "darwin":
        script = f'display notification {json.dumps(message)} with title "orchestrate"'
        subprocess.run(["osascript", "-e", script], check=False, capture_output=True)


def project_state(ctx: Ctx) -> str:
    def gh_list(*args: str) -> str:
        return sh(["gh", *args], ctx.main_repo, check=False).stdout.strip() or "(없음)"

    issue_fmt = '.[] | "#\\(.number) [\\([.labels[].name] | join(","))] \\(.title)"'
    return "\n".join(
        [
            "### 열린 이슈",
            gh_list(
                "issue", "list", "--state", "open", "--json", "number,title,labels", "-q", issue_fmt
            ),
            "### 최근 닫힌 이슈",
            gh_list(
                "issue",
                "list",
                "--state",
                "closed",
                "--limit",
                "30",
                "--json",
                "number,title,labels",
                "-q",
                issue_fmt,
            ),
            "### 열린 PR",
            gh_list(
                "pr",
                "list",
                "--state",
                "open",
                "--json",
                "number,title",
                "-q",
                '.[] | "#\\(.number) \\(.title)"',
            ),
            "### origin/main 최근 커밋",
            sh(["git", "log", "--oneline", "-25", "origin/main"], ctx.main_repo).stdout.strip(),
        ]
    )


def plan_next_issues(ctx: Ctx, agents: Sequence[str], max_new: int, rnd: int) -> Plan | None:
    """Ask a read-only Claude what to do next, then file its issues on GitHub."""
    guide = "\n\n".join(
        f"### {f.name}\n{f.read_text(encoding='utf-8')[:20_000]}"
        for f in sorted(ctx.prompt_dir.glob("*.md"))
    )
    prompt = planner_prompt(agents, project_state(ctx), guide, max_new)
    (ctx.log_dir / f"plan{rnd}.prompt.md").write_text(prompt, encoding="utf-8")
    cmd = runner_command(
        "claude",
        ctx.main_repo,
        ctx.main_repo / ".git",
        Path("unused"),
        read_only=True,
        budget=ctx.max_budget_usd,
        models=ctx.models,
    )
    print(f"{datetime.now():%H:%M:%S} [planner] 다음 작업 계획 중")
    while True:
        try:
            proc = sh(cmd, ctx.main_repo, check=False, stdin=prompt, timeout=ctx.timeout)
            reply, failure = (
                proc.stdout,
                runner_failure(proc.stdout, proc.stdout + proc.stderr, proc.returncode),
            )
        except subprocess.TimeoutExpired:
            reply, failure = "", None
        if not failure:
            break
        print(f"[planner] claude 사용 불가 ({failure}) — 풀릴 때까지 대기")
        if not wait_for_runner(
            "claude", ctx.main_repo, ctx.main_repo / ".git", ctx.models, ctx.runner_max_wait, print
        ):
            print("[planner] claude가 계속 사용 불가 — 멈춤")
            return None
    (ctx.log_dir / f"plan{rnd}.out.txt").write_text(reply, encoding="utf-8")
    plan = parse_plan(reply, agents, max_new)
    if plan is None:
        print("[planner] 계획을 읽지 못함 — 멈춤")
        return None
    created: list[int] = []
    for issue in plan.issues:
        deps = issue["depends_on"] + [created[j] for j in issue["after"] if j < len(created)]
        body = issue["body"] + "\n\n---\n자동 계획: `scripts/orchestrate.py --auto`"
        if deps:
            body += "\n\nDepends on " + ", ".join(f"#{d}" for d in deps)
        url = sh(
            [
                "gh",
                "issue",
                "create",
                "--title",
                issue["title"],
                "--body-file",
                "-",
                "--label",
                f"agent:{issue['agent']}",
            ],
            ctx.main_repo,
            stdin=body,
        ).stdout.strip()
        created.append(int(url.rstrip("/").rsplit("/", 1)[-1]))
        print(f"[planner] 이슈 생성 {url}  ({issue['agent']}) {issue['title']}")
    for item in plan.needs_human:
        print(f"[planner] 사람이 할 일: {item}")
    plan.issues = [{**i, "number": n} for i, n in zip(plan.issues, created, strict=False)]
    return plan


def summary_markdown(results: Sequence[dict]) -> str:
    lines = ["| 에이전트 | 이슈 | PR | 상태 |", "|---|---|---|---|"]
    for r in results:
        lines.append(
            f"| {r['agent']} | #{r['issue']} {r['title']} | {r['pr'] or '-'} | {r['status']} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--agents", default=",".join(AGENTS), help="쉼표 구분 (기본: claude,codex,antigravity)"
    )
    ap.add_argument(
        "--model",
        action="append",
        default=[],
        help="RUNNER=MODEL, 예: claude=sonnet (기본: claude=opus, codex=gpt-6.1-sol, "
        "agy=gemini-4-neon-medium)",
    )
    ap.add_argument(
        "--effort",
        action="append",
        default=[],
        help="RUNNER=LEVEL, 예: codex=medium (기본: claude=medium, codex=high)",
    )
    ap.add_argument("--issue", type=int, action="append", default=[], help="이 이슈만 (반복 가능)")
    ap.add_argument(
        "--runner", action="append", default=[], help="AGENT=RUNNER, 예: antigravity=claude"
    )
    ap.add_argument(
        "--reviewer", action="append", default=[], help="AGENT=RUNNER, none이면 리뷰 생략"
    )
    ap.add_argument(
        "--max-issues", type=int, default=1, help="에이전트당 이번 실행에서 처리할 이슈 수"
    )
    ap.add_argument("--max-fix", type=int, default=3, help="완료 검사 실패 시 재시도 횟수")
    ap.add_argument("--max-review", type=int, default=2, help="리뷰 회차 상한")
    ap.add_argument("--timeout", type=int, default=45 * 60, help="에이전트 1회 실행 제한(초)")
    ap.add_argument("--max-budget-usd", type=float, default=None, help="claude 1회 실행 비용 상한")
    ap.add_argument("--sequential", action="store_true", help="에이전트를 동시에 말고 차례로")
    ap.add_argument("--dry-run", action="store_true", help="이슈 선택과 명령만 보여주고 실행 안 함")
    ap.add_argument(
        "--auto",
        action="store_true",
        help="자동 머지 + 다음 라운드 + 이슈 자동 계획 (= --auto-merge --loop --plan)",
    )
    ap.add_argument("--auto-merge", action="store_true", help="리뷰 APPROVE + CI 통과 시 머지")
    ap.add_argument("--loop", action="store_true", help="머지되면 다음 라운드로 계속")
    ap.add_argument("--plan", action="store_true", help="할 이슈가 없으면 플래너가 새 이슈 생성")
    ap.add_argument("--max-rounds", type=int, default=8, help="--loop 라운드 상한")
    ap.add_argument("--max-new-issues", type=int, default=3, help="플래너 1회당 새 이슈 상한")
    ap.add_argument("--merge-method", choices=MERGE_METHODS, default="squash")
    ap.add_argument("--ci-timeout", type=int, default=30 * 60, help="CI 대기 상한(초)")
    ap.add_argument(
        "--max-wait-hours",
        type=float,
        default=6,
        help="CLI 사용량 한도·로그인 문제로 막혔을 때 풀리기를 기다리는 최대 시간",
    )
    args = ap.parse_args(argv)
    if args.auto:
        args.auto_merge = args.loop = args.plan = True

    agents = [a.strip() for a in args.agents.split(",") if a.strip()]
    for a in agents:
        if a not in AGENTS:
            ap.error(f"알 수 없는 에이전트: {a}")
    runners = parse_assignments(args.runner, DEFAULT_RUNNER)
    reviewers = parse_assignments(args.reviewer, DEFAULT_REVIEWER)
    models = parse_models(args.model, args.effort)
    if any(reviewers[a] == "agy" for a in agents):
        ap.error("agy는 읽기 전용을 보장할 수 없어 리뷰어로 쓸 수 없다 (작성자로만 사용)")
    if args.auto_merge and any(reviewers[a] == "none" for a in agents):
        ap.error("--auto-merge에는 리뷰가 필요하다 (--reviewer AGENT=none과 함께 쓸 수 없음)")

    here = Path(__file__).resolve().parent
    common = sh(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], here).stdout
    main_repo = Path(common.strip()).parent
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = main_repo / "runs" / "orchestrator" / stamp
    log_dir.mkdir(parents=True, exist_ok=True)
    ctx = Ctx(
        main_repo=main_repo,
        worktrees=main_repo.parent / f"{main_repo.name}-worktrees",
        prompt_dir=main_repo.parent / "prompts",
        log_dir=log_dir,
        dry_run=args.dry_run,
        timeout=args.timeout,
        max_budget_usd=args.max_budget_usd,
        auto_merge=args.auto_merge and not args.dry_run,
        merge_method=args.merge_method,
        ci_timeout=args.ci_timeout,
        runner_max_wait=int(args.max_wait_hours * 3600),
        models=models,
    )
    print(f"로그: {log_dir}")
    if not args.dry_run:
        sh(["git", "fetch", "origin"], main_repo)

    jobs = [
        Job(
            ctx,
            a,
            runners[a],
            reviewers[a],
            max_issues=args.max_issues,
            max_fix=args.max_fix,
            max_review=args.max_review,
            only=args.issue,
        )
        for a in agents
    ]
    runnable = [job.agent for job in jobs if job.runner != "none"]

    def run_round() -> list[dict]:
        if args.sequential:
            return [r for job in jobs for r in job.run()]
        with ThreadPoolExecutor(max_workers=len(jobs) or 1) as pool:
            return [r for rs in pool.map(Job.run, jobs) for r in rs]

    results: list[dict] = []
    stop_reason = "한 라운드 실행 완료"
    for rnd in range(1, args.max_rounds + 1):
        if args.loop:
            print(f"\n===== 라운드 {rnd}/{args.max_rounds} =====")
            if rnd > 1:
                sh(["git", "fetch", "origin"], main_repo)
        batch = run_round()
        results += batch
        if not args.loop or args.dry_run:
            break
        if any(r.get("merged") for r in batch):
            continue  # merges may have unblocked dependent issues
        if batch:
            stop_reason = "이번 라운드에 머지된 PR이 없음 — 사람 확인 필요한 항목이 남음"
            break
        if not args.plan:
            stop_reason = "할 수 있는 이슈가 없음"
            break
        plan = plan_next_issues(ctx, runnable, args.max_new_issues, rnd)
        if plan is None:
            stop_reason = "플래너 출력을 읽지 못함"
            break
        if plan.done:
            stop_reason = "플래너 판단: 프로젝트 완료"
            break
        if not plan.issues:
            stop_reason = "플래너가 새 이슈를 만들지 않음"
            break
    else:
        stop_reason = f"--max-rounds {args.max_rounds} 도달"

    table = summary_markdown(results)
    (log_dir / "summary.md").write_text(f"{table}\n\n종료 이유: {stop_reason}\n", encoding="utf-8")
    print("\n" + table)
    print(f"\n종료 이유: {stop_reason}")
    if not ctx.auto_merge:
        print("머지는 직접 하세요: gh pr list  →  확인 후  gh pr merge <번호>")
    if not args.dry_run:
        merged = sum(1 for r in results if r.get("merged"))
        notify(f"오케스트레이터 끝: 이슈 {len(results)}개, 머지 {merged}개 — {stop_reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
