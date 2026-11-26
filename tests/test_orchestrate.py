"""Tests for the pure helpers in scripts/orchestrate.py (no git, gh or agent calls)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "orchestrate.py"
_spec = importlib.util.spec_from_file_location("orchestrate", _PATH)
assert _spec and _spec.loader
orch = importlib.util.module_from_spec(_spec)
# @dataclass looks the module up in sys.modules (Python ≤3.12), so register it first.
sys.modules[_spec.name] = orch
_spec.loader.exec_module(orch)
# the Job and planner code live in scripts/orchestrator/: patch the names where they are used
orch_job = sys.modules["orchestrator.job"]
orch_runners = sys.modules["orchestrator.runners"]
orch_planner = sys.modules["orchestrator.planner"]


def test_slugify_drops_area_tag_and_punctuation():
    title = "[data] Estimate goal rates (Poisson regression on xG) as a TransitionModel"
    assert orch.slugify(title) == "estimate-goal-rates-poisson"
    assert orch.slugify("[viz] ???") == "task"


@pytest.mark.parametrize(
    ("agent", "path"),
    [
        ("codex", "src/soccer_coach/data/goal_rates.py"),
        ("codex", "tests/test_data_goal_rates.py"),
        ("antigravity", "notebooks/interim.ipynb"),
        ("antigravity", "src/soccer_coach/viz/curves.py"),
        ("claude", "src/soccer_coach/solver/dqn.py"),
        ("claude", "tests/test_simulate.py"),
    ],
)
def test_own_area_is_allowed(agent, path):
    assert orch.area_violations(agent, [path]) == []


@pytest.mark.parametrize(
    ("agent", "path"),
    [
        ("codex", "src/soccer_coach/solver/dqn.py"),
        ("codex", "src/soccer_coach/mdp/transition.py"),
        ("claude", "src/soccer_coach/mdp/spaces.py"),
        ("claude", "tests/test_data_statsbomb.py"),
        ("claude", "src/soccer_coach/viz/policy_heatmap.py"),
        ("antigravity", "pyproject.toml"),
        ("antigravity", "README.md"),
    ],
)
def test_foreign_area_and_contract_are_rejected(agent, path):
    problems = orch.area_violations(agent, [path])
    assert len(problems) == 1 and problems[0].startswith(path)


def test_parse_verdict_takes_last_line_and_tolerates_markdown():
    text = "VERDICT: APPROVE 예시\n문제 목록...\n**VERDICT: CHANGES**"
    assert orch.parse_verdict(text) == "CHANGES"
    assert orch.parse_verdict("ok\n`VERDICT: approve`") == "APPROVE"
    assert orch.parse_verdict("no verdict here") is None


def test_parse_marker_summary_and_blocked():
    assert orch.parse_marker("work...\nSUMMARY: added loader", "SUMMARY") == "added loader"
    assert orch.parse_marker("BLOCKED: 계약 변경 필요", "BLOCKED") == "계약 변경 필요"
    assert orch.parse_marker("nothing", "BLOCKED") is None


def test_eligible_issues_skips_claimed_and_filters():
    issues = [
        {"number": 8, "labels": [{"name": "status:in-progress"}]},
        {"number": 6, "labels": [{"name": "agent:codex"}]},
        {"number": 5, "labels": []},
    ]
    assert [i["number"] for i in orch.eligible_issues(issues)] == [5, 6]
    assert [i["number"] for i in orch.eligible_issues(issues, only=[6, 8])] == [6]


def test_dependencies_parsing():
    assert orch.dependencies("Fit λ.\n\nDepends on #5") == {5}
    assert orch.dependencies("Blocked by #4, #5") == {4, 5}
    assert orch.dependencies("선행: #7") == {7}
    assert orch.dependencies("mentions #9 in passing") == set()
    assert orch.dependencies(None) == set()


def test_eligible_issues_waits_for_open_dependencies():
    issues = [{"number": 6, "labels": [], "body": "Depends on #5"}]
    assert orch.eligible_issues(issues, open_numbers={5, 6}) == []
    assert [i["number"] for i in orch.eligible_issues(issues, open_numbers={6})] == [6]


def test_parse_assignments_validates():
    got = orch.parse_assignments(["antigravity=claude"], orch.DEFAULT_RUNNER)
    assert got["antigravity"] == "claude" and got["codex"] == "codex"
    with pytest.raises(SystemExit):
        orch.parse_assignments(["gemini=claude"], orch.DEFAULT_RUNNER)


def test_runner_commands_never_allow_push_for_claude(tmp_path):
    cmd = orch.runner_command(
        "claude", tmp_path, tmp_path / ".git", tmp_path / "last", read_only=False, budget=None
    )
    deny = cmd[cmd.index("--disallowedTools") + 1 : cmd.index("--allowedTools")]
    assert "Bash(git push:*)" in deny and "Bash(gh:*)" in deny
    review = orch.runner_command(
        "codex", tmp_path, tmp_path / ".git", tmp_path / "last", read_only=True, budget=None
    )
    assert review[review.index("-s") + 1] == "read-only"


def test_author_prompt_includes_issue_rules_and_feedback():
    issue = {"number": 6, "title": "[data] Goal rates", "body": "Fit log λ"}
    text = orch.author_prompt("codex", issue, "codex/6-goal-rates", "", feedback="pytest failed")
    assert "#6" in text and "Fit log λ" in text and "codex/6-goal-rates" in text
    assert "git push" in text and "pytest failed" in text


@pytest.mark.parametrize(
    ("buckets", "state"),
    [
        ([], "pending"),
        (["pass", "skipping"], "pass"),
        (["pass", "pending"], "pending"),
        (["pending", "fail"], "fail"),
        (["cancel"], "fail"),
    ],
)
def test_ci_state(buckets, state):
    assert orch.ci_state([{"bucket": b} for b in buckets]) == state


def test_parse_plan_validates_and_links_items():
    reply = """계획입니다.
```json
{"done": false,
 "issues": [
   {"agent": "claude", "title": "[sim] connect data model", "body": "b", "depends_on": [6]},
   {"agent": "antigravity", "title": "[viz] skipped: not runnable"},
   {"agent": "codex", "title": "[data] report coefficients", "after": [0, 5]},
   {"agent": "claude", "title": ""}
 ],
 "needs_human": ["발표 리허설"]}
```"""
    plan = orch.parse_plan(reply, ["claude", "codex"], max_new=3)
    assert plan is not None and not plan.done
    assert [i["title"] for i in plan.issues] == [
        "[sim] connect data model",
        "[data] report coefficients",
    ]
    assert plan.issues[0]["depends_on"] == [6]
    assert plan.issues[1]["after"] == [0]  # out-of-range index dropped
    assert plan.needs_human == ["발표 리허설"]


def test_parse_plan_done_and_garbage():
    assert orch.parse_plan('{"done": true, "issues": []}', ["claude"], 3).done
    # "done" with leftover issues is not done
    reply = '{"done": true, "issues": [{"agent": "claude", "title": "x"}]}'
    assert not orch.parse_plan(reply, ["claude"], 3).done
    assert orch.parse_plan("no json here", ["claude"], 3) is None


def test_parse_plan_caps_issue_count():
    issues = [{"agent": "claude", "title": f"t{i}"} for i in range(5)]
    plan = orch.parse_plan(json.dumps({"issues": issues}), ["claude"], max_new=2)
    assert [i["title"] for i in plan.issues] == ["t0", "t1"]


def test_planner_prompt_lists_only_runnable_agents():
    text = orch.planner_prompt(["codex"], "### 열린 이슈\n#6", "guide body", 3)
    assert "- codex:" in text and "- claude:" not in text
    assert "guide body" in text and "#6" in text and "최대 3개" in text


def test_auto_merge_requires_reviewer():
    with pytest.raises(SystemExit):
        orch.main(["--dry-run", "--auto", "--agents", "codex", "--reviewer", "codex=none"])


def test_default_models_are_mid_tier_and_reach_the_cli(tmp_path):
    claude = orch.runner_command(
        "claude", tmp_path, tmp_path, tmp_path, read_only=True, budget=None
    )
    assert claude[claude.index("--model") + 1] == "opus"
    assert claude[claude.index("--effort") + 1] == "medium"
    codex = orch.runner_command("codex", tmp_path, tmp_path, tmp_path, read_only=True, budget=None)
    assert codex[codex.index("-m") + 1] == "gpt-6.1-sol"
    assert 'model_reasoning_effort="high"' in codex
    agy = orch.runner_command("agy", tmp_path, tmp_path, tmp_path, read_only=False, budget=None)
    assert agy[agy.index("--model") + 1] == "gemini-4-neon-medium"
    assert "--effort" not in agy


def test_parse_models_overrides_and_validates():
    got = orch.parse_models(["claude=sonnet"], ["codex=medium"])
    assert got["claude"] == ("sonnet", "medium")
    assert got["codex"] == ("gpt-6.1-sol", "medium")
    assert got["agy"] == orch.DEFAULT_MODELS["agy"]
    with pytest.raises(SystemExit):
        orch.parse_models(["gemini=x"], [])


def test_agy_takes_prompt_as_argument_and_blocks_push(tmp_path):
    cmd = orch.runner_command(
        "agy", tmp_path, tmp_path / ".git", tmp_path, read_only=False, budget=None
    )
    settings = json.loads(cmd[cmd.index("--settings") + 1])
    assert "command(git push)" in settings["permissions"]["deny"]
    assert "command(git)" in settings["permissions"]["allow"]
    argv, stdin = orch.invocation("agy", cmd, "do the thing")
    assert argv[-2:] == ["-p", "do the thing"] and stdin is None
    argv, stdin = orch.invocation("codex", ["codex", "exec", "-"], "do the thing")
    assert stdin == "do the thing" and argv[-1] == "-"
    with pytest.raises(ValueError):
        orch.runner_command("agy", tmp_path, tmp_path, tmp_path, read_only=True, budget=None)


def test_agy_cannot_review():
    with pytest.raises(SystemExit):
        orch.main(["--dry-run", "--agents", "codex", "--reviewer", "codex=agy"])


def test_antigravity_runs_on_agy_by_default():
    assert orch.DEFAULT_RUNNER["antigravity"] == "agy"


def test_branch_issue_only_matches_own_task_branches():
    assert orch.branch_issue("codex", "codex/6-estimate-goal-rates-poisson") == 6
    assert orch.branch_issue("codex", "claude/6-x") is None
    assert orch.branch_issue("codex", "agent/codex") is None
    assert orch.branch_issue("codex", "codex/orchestrator") is None


def test_commit_message_uses_summary():
    assert orch.commit_message("codex", 6, "") == "[codex] #6 implement issue"
    short = orch.commit_message("codex", 6, "add Poisson model")
    assert short == "[codex] #6 add Poisson model"
    long = orch.commit_message("codex", 6, "x " * 60)
    subject, _, body = long.partition("\n\n")
    assert len(subject) <= len("[codex] #6 ") + 72 and subject.endswith("...")
    assert body.startswith("x x")


def test_author_prompt_tells_agent_not_to_commit():
    issue = {"number": 6, "title": "t", "body": "b"}
    text = orch.author_prompt("codex", issue, "codex/6-t", "")
    assert "커밋하지 마라" in text


def test_first_paragraph_skips_markers():
    text = "\nPoisson 모델을 구현했다.\n테스트 통과.\n\nBLOCKED: git 권한"
    assert orch.first_paragraph(text) == "Poisson 모델을 구현했다. 테스트 통과."
    assert orch.first_paragraph("BLOCKED: x") == ""


def test_agy_prompt_lists_allowed_commands_and_no_chaining():
    issue = {"number": 38, "title": "t", "body": "b"}
    text = orch.author_prompt("antigravity", issue, "antigravity/38-t", "", runner="agy")
    assert "셸 명령 제한" in text and "`cat`" in text and "`.venv/bin/pytest`" in text
    assert "&&" in text
    assert "셸 명령 제한" not in orch.author_prompt("codex", issue, "codex/38-t", "")


def test_agy_allow_list_has_read_commands_but_never_push():
    names = orch.agy_command_names()
    assert {"cat", "grep", "find", "echo", "git"} <= set(names)
    assert "rm" not in names and "gh" not in names
    assert "command(git push)" in orch.AGY_DENY


def test_planner_prompt_keeps_outputs_inside_areas():
    text = orch.planner_prompt(["claude", "antigravity"], "state", "", 3)
    assert "모두 그 에이전트 영역 안" in text


def test_runner_failure_detects_limits_but_not_real_answers():
    limit = "You've hit your 5-hour limit · resets 2am (Asia/Seoul)"
    warn = "Warning: this sign-in can end at any time from now until 2026-11-27."
    assert orch.runner_failure(limit, limit + "\n[stderr]\n" + warn, 1) == limit
    # the routine sign-in warning alone is not a failure
    assert orch.runner_failure("VERDICT: APPROVE", "VERDICT: APPROVE\n" + warn, 0) is None
    # a long real review that merely mentions a rate limit is not a failure
    review = "src/x.py:10 — rate limit handling missing — add retry\n" * 20 + "VERDICT: CHANGES"
    assert orch.runner_failure(review, review, 0) is None
    assert orch.runner_failure("", "boom", 2) == "exit code 2, 출력 없음"
    denied = "jetski: no output produced — ... auto-denied"
    assert orch.runner_failure("", denied, 1) is None


def test_failed_review_is_not_a_verdict():
    # the old bug: an error message parsed as no verdict, then defaulted to CHANGES
    assert orch.parse_verdict("You've hit your 5-hour limit · resets 2am") is None


def test_run_agent_reliably_waits_then_retries(tmp_path, monkeypatch):
    ctx = orch.Ctx(
        main_repo=tmp_path,
        worktrees=tmp_path,
        prompt_dir=tmp_path,
        log_dir=tmp_path,
        dry_run=False,
        timeout=1,
        max_budget_usd=None,
    )
    job = orch.Job(ctx, "codex", "codex", "claude", max_issues=1, max_fix=1, max_review=1, only=[])
    replies = iter([("You've hit your limit", "hit your limit"), ("VERDICT: APPROVE", None)])
    tags = []

    def fake_run(runner, prompt, tag, *, read_only):
        tags.append(tag)
        reply, failure = next(replies)
        job.last_failure = failure
        return reply

    waits = []
    monkeypatch.setattr(job, "run_agent", fake_run)
    monkeypatch.setattr(orch_job, "notify", lambda msg: None)
    monkeypatch.setattr(orch_job, "wait_for_runner", lambda *a, **k: waits.append(a[0]) or True)
    assert job.run_agent_reliably("claude", "p", "43-review1", read_only=True) == "VERDICT: APPROVE"
    assert tags == ["43-review1", "43-review1-retry1"] and waits == ["claude"]

    monkeypatch.setattr(orch_job, "wait_for_runner", lambda *a, **k: False)
    replies = iter([("limit", "hit your limit")])
    with pytest.raises(orch.RunnerUnavailable):
        job.run_agent_reliably("claude", "p", "43-review1", read_only=True)


def test_runner_failure_ignores_echoed_session_text():
    # codex prints the whole session to stderr; a git log line there mentions "usage limits"
    echoed = "\n".join(
        ["OpenAI Codex v0.169.0", "906a856 [claude] orchestrator: wait out CLI usage limits"]
        + [f"line {i}" for i in range(40)]
    )
    reply = "문제 없음\nVERDICT: APPROVE"
    assert orch.runner_failure(reply, reply + "\n[stderr]\n" + echoed, 0) is None
    # even without a marker, text far above the tail is not scanned
    assert orch.runner_failure("ok", "ok\n[stderr]\n" + echoed, 0) is None
    # but a limit error at the end of the log still counts
    tail_error = echoed + "\nERROR: You've hit your usage limit. Try again later."
    assert orch.runner_failure("", tail_error, 1).startswith("ERROR: You've hit")


def _make_job(tmp_path, *, auto_merge=False, reviewer="claude", max_fix=1, max_review=2):
    ctx = orch.Ctx(
        main_repo=tmp_path,
        worktrees=tmp_path,
        prompt_dir=tmp_path,
        log_dir=tmp_path,
        dry_run=False,
        timeout=1,
        max_budget_usd=None,
        auto_merge=auto_merge,
    )
    return orch.Job(
        ctx,
        "codex",
        "codex",
        reviewer,
        max_issues=1,
        max_fix=max_fix,
        max_review=max_review,
        only=[],
    )


def test_job_pipeline_build_failure_and_blocked(tmp_path, monkeypatch):
    pushed = []
    monkeypatch.setattr(orch_job, "sh", lambda cmd, *a, **k: pushed.append(tuple(cmd)))
    issue = {"number": 10, "title": "[data] Fit"}

    job = _make_job(tmp_path)
    monkeypatch.setattr(job, "build_until_green", lambda *a, **k: False)
    res = job.pipeline(issue, "codex/10-fit", "", {"pr": "", "status": ""})
    assert res["pr"] == "" and "완료 검사 실패" in res["status"]
    assert ("git", "push", "-u", "origin", "HEAD") in pushed

    job2 = _make_job(tmp_path)

    def blocked_build(*a, **k):
        job2.last_summary = "BLOCKED: need contract change"
        return False

    monkeypatch.setattr(job2, "build_until_green", blocked_build)
    res2 = job2.pipeline(issue, "codex/10-fit", "", {"pr": "", "status": ""})
    assert res2["status"] == "BLOCKED: need contract change"


def test_job_pipeline_reviewer_none_review_and_auto_merge(tmp_path, monkeypatch):
    issue = {"number": 11, "title": "[data] Fit"}

    # reviewer == "none": opens PR and skips review/merge
    job_no_rev = _make_job(tmp_path, reviewer="none")
    monkeypatch.setattr(job_no_rev, "build_until_green", lambda *a, **k: True)
    monkeypatch.setattr(job_no_rev, "open_pr", lambda _issue: "https://example/pr/11")
    r1 = job_no_rev.pipeline(issue, "codex/11-fit", "", {"pr": "", "status": ""})
    assert r1["pr"] == "https://example/pr/11" and "리뷰 생략" in r1["status"]

    # auto_merge=True + resume=True with existing PR: passes check_first=True, pushes, runs
    # review + merge
    monkeypatch.setattr(orch_job, "sh", lambda cmd, *a, **k: None)
    job_auto = _make_job(tmp_path, auto_merge=True)
    seen_check_first = []

    def ok_build(*a, check_first=False):
        seen_check_first.append(check_first)
        return True

    monkeypatch.setattr(job_auto, "build_until_green", ok_build)
    monkeypatch.setattr(job_auto, "review_loop", lambda *a: (True, "리뷰 통과"))
    monkeypatch.setattr(job_auto, "merge_loop", lambda *a: (True, "자동 머지됨"))
    r2 = job_auto.pipeline(
        issue, "codex/11-fit", "", {"pr": "https://example/pr/99", "status": ""}, resume=True
    )
    assert seen_check_first == [True]
    assert r2["pr"] == "https://example/pr/99"
    assert r2["merged"] is True and r2["status"] == "자동 머지됨"


def test_job_merge_loop_ci_fix_rebase_and_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(orch_job, "notify", lambda _msg: None)
    pushes = []
    monkeypatch.setattr(orch_job, "sh", lambda cmd, *a, **k: pushes.append(tuple(cmd)))
    issue = {"number": 12, "title": "[data] Fit"}

    # 1) CI fails once -> build_until_green fixes -> push -> CI passes -> merge conflicts once ->
    #    rebase_onto_main succeeds -> CI passes -> merge succeeds
    job = _make_job(tmp_path, auto_merge=True, max_fix=2)
    ci_states = iter([("fail", "ruff failed"), ("pass", ""), ("pass", "")])
    merges = iter([(False, "out of date"), (True, "merged")])
    builds = []
    monkeypatch.setattr(job, "wait_ci", lambda _pr: next(ci_states))
    monkeypatch.setattr(job, "build_until_green", lambda *_a: builds.append(True) or True)
    monkeypatch.setattr(job, "try_merge", lambda _pr: next(merges))
    monkeypatch.setattr(job, "rebase_onto_main", lambda: True)
    reviews = []
    monkeypatch.setattr(job, "review_loop", lambda *a: reviews.append(a) or (True, "리뷰 통과"))
    merged, status = job.merge_loop(issue, "codex/12-fit", "", "https://example/pr/12")
    assert merged is True and status == "자동 머지됨"
    assert len(builds) == 1 and ("git", "push") in pushes
    assert len(reviews) == 1  # the CI fix was reviewed again before merging
    assert (tmp_path / "codex-12-ci1.md").is_file()

    # 2) CI timeout never merges
    job_to = _make_job(tmp_path, auto_merge=True)
    monkeypatch.setattr(job_to, "wait_ci", lambda _pr: ("timeout", ""))
    assert job_to.merge_loop(issue, "codex/12-fit", "", "pr") == (
        False,
        "CI 시간 초과 — 사람 확인 필요",
    )

    # 3) Persistent red CI exhausts max_fix without merging
    job_red = _make_job(tmp_path, auto_merge=True, max_fix=1)
    monkeypatch.setattr(job_red, "wait_ci", lambda _pr: ("fail", "boom"))
    monkeypatch.setattr(job_red, "build_until_green", lambda *_a: True)
    monkeypatch.setattr(job_red, "review_loop", lambda *a: (True, "리뷰 통과"))
    ok_red, msg_red = job_red.merge_loop(issue, "codex/12-fit", "", "pr")
    assert not ok_red and "CI 실패가 계속됨" in msg_red

    # 4) Failed rebase aborts cleanly
    job_reb = _make_job(tmp_path, auto_merge=True)
    monkeypatch.setattr(job_reb, "wait_ci", lambda _pr: ("pass", ""))
    monkeypatch.setattr(job_reb, "try_merge", lambda _pr: (False, "conflict"))
    monkeypatch.setattr(job_reb, "rebase_onto_main", lambda: False)
    ok_reb, msg_reb = job_reb.merge_loop(issue, "codex/12-fit", "", "pr")
    assert not ok_reb and "머지 실패" in msg_reb


def test_job_review_loop_changes_then_approve(tmp_path, monkeypatch):
    class Proc:
        stdout = "diff --git a/x b/x"

    cmds = []
    monkeypatch.setattr(orch_job, "sh", lambda cmd, *a, **k: cmds.append(tuple(cmd)) or Proc())
    job = _make_job(tmp_path, max_review=2)
    replies = iter(["x.py:1 — bug — fix\nVERDICT: CHANGES", "문제 없음\nVERDICT: APPROVE"])
    monkeypatch.setattr(job, "run_agent_reliably", lambda *a, **k: next(replies))
    monkeypatch.setattr(job, "build_until_green", lambda *a, **k: True)
    ok, status = job.review_loop({"number": 15, "title": "t"}, "codex/15-t", "", "pr15")
    assert ok is True and "리뷰 통과" in status
    assert ("git", "push") in cmds


# --- #63 (R-05) -----------------------------------------------------------------------------


def test_ci_fix_that_is_not_approved_is_never_merged(tmp_path, monkeypatch):
    monkeypatch.setattr(orch_job, "notify", lambda _msg: None)
    monkeypatch.setattr(orch_job, "sh", lambda cmd, *a, **k: None)
    job = _make_job(tmp_path, auto_merge=True, max_fix=2)
    monkeypatch.setattr(job, "wait_ci", lambda _pr: ("fail", "boom"))
    monkeypatch.setattr(job, "build_until_green", lambda *_a: True)
    monkeypatch.setattr(job, "review_loop", lambda *a: (False, "수정 요청"))
    merges = []
    monkeypatch.setattr(job, "try_merge", lambda pr: merges.append(pr) or (True, ""))
    ok, status = job.merge_loop({"number": 13, "title": "t"}, "codex/13-t", "", "pr13")
    assert not ok and "CI 수정 후 리뷰" in status and merges == []


def test_resumed_job_pushes_before_reviewing_an_open_pr(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(orch_job, "sh", lambda cmd, *a, **k: calls.append(("sh", tuple(cmd))))
    job = _make_job(tmp_path)
    monkeypatch.setattr(job, "build_until_green", lambda *a, **k: True)
    monkeypatch.setattr(job, "open_pr", lambda _issue: calls.append(("open_pr",)) or "new")
    monkeypatch.setattr(
        job, "review_loop", lambda *a: calls.append(("review", a[3])) or (True, "리뷰 통과")
    )
    res = job.pipeline(
        {"number": 14, "title": "t"}, "codex/14-t", "", {"pr": "pr14", "status": ""}, resume=True
    )
    assert res["pr"] == "pr14"
    assert calls == [("sh", ("git", "push", "-u", "origin", "HEAD")), ("review", "pr14")]


def test_ping_uses_its_own_file_and_reads_codex_output(tmp_path, monkeypatch):
    seen = []

    class Proc:
        stdout = "session log without the answer"
        stderr = ""
        returncode = 0

    def fake_sh(argv, cwd, **k):
        last = Path(argv[argv.index("-o") + 1])
        seen.append(last)
        last.write_text("PONG", encoding="utf-8")
        return Proc()

    monkeypatch.setattr(orch_runners, "sh", fake_sh)
    assert orch_runners.ping_runner("codex", tmp_path, tmp_path / ".git", dict(orch.DEFAULT_MODELS))
    assert orch_runners.ping_runner("codex", tmp_path, tmp_path / ".git", dict(orch.DEFAULT_MODELS))
    assert len(set(seen)) == 2 and not any(p.exists() for p in seen)  # per call, cleaned up


def test_planner_stops_without_claude_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(orch_planner.shutil, "which", lambda _name: None)
    ctx = orch.Ctx(
        main_repo=tmp_path,
        worktrees=tmp_path,
        prompt_dir=tmp_path,
        log_dir=tmp_path,
        dry_run=False,
        timeout=1,
        max_budget_usd=None,
    )
    assert orch.plan_next_issues(ctx, ["codex"], 1, 1) is None
    assert "claude CLI가 없어" in capsys.readouterr().out


def test_dry_run_prompt_names_the_runner(tmp_path):
    job = orch.Job(
        orch.Ctx(
            main_repo=tmp_path,
            worktrees=tmp_path,
            prompt_dir=tmp_path,
            log_dir=tmp_path,
            dry_run=True,
            timeout=1,
            max_budget_usd=None,
        ),
        "claude",
        "agy",
        "codex",
        max_issues=1,
        max_fix=1,
        max_review=1,
        only=[],
    )
    job.handle({"number": 5, "title": "[sim] x", "body": ""}, "")
    prompt = (tmp_path / "claude-5-build1.prompt.md").read_text(encoding="utf-8")
    assert prompt == orch.author_prompt(
        "claude", {"number": 5, "title": "[sim] x", "body": ""}, "claude/5-x", "", runner="agy"
    )
