#!/usr/bin/env python3
"""Multi-agent orchestrator.

For each open, unclaimed GitHub issue labelled ``agent:<name>``:

    claim issue (scripts/start_task.sh)
      -> run the agent headless in its worktree (codex exec / claude -p / agy -p)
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
    scripts/orchestrate.py                           # every agent, one issue each
    scripts/orchestrate.py --auto                    # merge + continue until done
    scripts/orchestrate.py --agents codex --issue 6  # a single issue
    scripts/orchestrate.py --agents antigravity --runner antigravity=claude

Only the Python standard library is used, so no pyproject.toml change is needed.
The building blocks live in scripts/orchestrator/ (config, parsing, prompts, runners, job,
planner); this file is the command-line entry point.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

# the building blocks live next to this file in scripts/orchestrator/
sys.path.insert(0, str(Path(__file__).resolve().parent))

from orchestrator.config import (  # noqa: E402
    AGENTS,
    ALLOWED,
    CI_POLL_SECONDS,
    CONTRACT,
    DEFAULT_MODELS,
    DEFAULT_REVIEWER,
    DEFAULT_RUNNER,
    DENIED,
    GATE_STEPS,
    GATE_TEXT,
    MAX_DIFF_CHARS,
    MERGE_METHODS,
    RUNNER_BINARY,
    RUNNERS,
    TAIL_LINES,
    Ctx,
    _print_lock,
)
from orchestrator.job import (  # noqa: E402
    Job,
)
from orchestrator.parsing import (  # noqa: E402
    _DEPENDS,
    Plan,
    area_violations,
    branch_issue,
    ci_state,
    commit_message,
    dependencies,
    eligible_issues,
    extract_json,
    first_paragraph,
    parse_assignments,
    parse_marker,
    parse_models,
    parse_plan,
    parse_verdict,
    slugify,
    strip_area_tag,
    tail,
)
from orchestrator.planner import (  # noqa: E402
    plan_next_issues,
    project_state,
)
from orchestrator.prompts import (  # noqa: E402
    author_prompt,
    planner_prompt,
    review_prompt,
)
from orchestrator.runners import (  # noqa: E402
    _ANSWER_MARKER,
    _RUNNER_DOWN,
    AGY_ALLOW,
    AGY_DENIED_MARK,
    AGY_DENY,
    CLAUDE_ALLOW,
    CLAUDE_DENY,
    FAILURE_TAIL_LINES,
    RUNNER_RETRY_SECONDS,
    RunnerUnavailable,
    agy_command_names,
    invocation,
    notify,
    ping_runner,
    runner_command,
    runner_failure,
    sh,
    wait_for_runner,
)

__all__ = [
    "AGENTS",
    "RUNNERS",
    "CONTRACT",
    "ALLOWED",
    "DENIED",
    "DEFAULT_RUNNER",
    "DEFAULT_REVIEWER",
    "DEFAULT_MODELS",
    "RUNNER_BINARY",
    "GATE_STEPS",
    "GATE_TEXT",
    "MAX_DIFF_CHARS",
    "TAIL_LINES",
    "CI_POLL_SECONDS",
    "MERGE_METHODS",
    "_print_lock",
    "Ctx",
    "strip_area_tag",
    "slugify",
    "area_violations",
    "parse_marker",
    "parse_verdict",
    "_DEPENDS",
    "dependencies",
    "eligible_issues",
    "ci_state",
    "extract_json",
    "Plan",
    "parse_plan",
    "branch_issue",
    "first_paragraph",
    "commit_message",
    "tail",
    "parse_models",
    "parse_assignments",
    "author_prompt",
    "review_prompt",
    "planner_prompt",
    "sh",
    "runner_command",
    "invocation",
    "CLAUDE_ALLOW",
    "CLAUDE_DENY",
    "AGY_ALLOW",
    "AGY_DENIED_MARK",
    "agy_command_names",
    "RUNNER_RETRY_SECONDS",
    "_RUNNER_DOWN",
    "RunnerUnavailable",
    "_ANSWER_MARKER",
    "FAILURE_TAIL_LINES",
    "runner_failure",
    "ping_runner",
    "wait_for_runner",
    "AGY_DENY",
    "notify",
    "Job",
    "project_state",
    "plan_next_issues",
    "summary_markdown",
    "main",
]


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
