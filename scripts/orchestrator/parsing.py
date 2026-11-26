"""Pure text helpers: issue titles, areas, review verdicts, plans, CLI assignments."""

from __future__ import annotations

import fnmatch
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from orchestrator.config import (
    AGENTS,
    ALLOWED,
    CONTRACT,
    DEFAULT_MODELS,
    DENIED,
    RUNNERS,
    TAIL_LINES,
)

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
