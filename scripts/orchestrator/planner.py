"""The planner: read the project state and file the next issues."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from orchestrator.config import RUNNER_BINARY, Ctx
from orchestrator.parsing import Plan, parse_plan
from orchestrator.prompts import planner_prompt
from orchestrator.runners import runner_command, runner_failure, sh, wait_for_runner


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
    if shutil.which(RUNNER_BINARY["claude"]) is None:
        print("[planner] claude CLI가 없어 다음 작업을 계획할 수 없음 — 멈춤")
        return None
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
