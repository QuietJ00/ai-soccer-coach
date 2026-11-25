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
    monkeypatch.setattr(orch, "notify", lambda msg: None)
    monkeypatch.setattr(orch, "wait_for_runner", lambda *a, **k: waits.append(a[0]) or True)
    assert job.run_agent_reliably("claude", "p", "43-review1", read_only=True) == "VERDICT: APPROVE"
    assert tags == ["43-review1", "43-review1-retry1"] and waits == ["claude"]

    monkeypatch.setattr(orch, "wait_for_runner", lambda *a, **k: False)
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
