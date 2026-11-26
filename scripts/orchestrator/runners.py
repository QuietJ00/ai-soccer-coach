"""Running the agent CLIs (claude / codex / agy): commands, failures, waiting out limits."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

from orchestrator.config import DEFAULT_MODELS
from orchestrator.parsing import extract_json, tail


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
    # one file per call: jobs ping from several threads at once
    fd, name = tempfile.mkstemp(prefix=f"orchestrate-ping-{runner}-", suffix=".txt")
    os.close(fd)
    last = Path(name)
    try:
        cmd = runner_command(
            runner, cwd, git_dir, last, read_only=runner != "agy", budget=None, models=models
        )
        argv, stdin = invocation(runner, cmd, "Reply with exactly: PONG")
        try:
            proc = sh(argv, cwd, check=False, stdin=stdin, timeout=300)
        except subprocess.TimeoutExpired:
            return False
        reply = proc.stdout
        if runner == "codex" and last.exists():  # codex writes its final answer to -o
            reply = last.read_text(encoding="utf-8") or reply
        output = proc.stdout + proc.stderr
        return "PONG" in reply and runner_failure(reply, output, proc.returncode) is None
    finally:
        last.unlink(missing_ok=True)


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


# --------------------------------------------------------------------------- main


def notify(message: str) -> None:
    if sys.platform == "darwin":
        script = f'display notification {json.dumps(message)} with title "orchestrate"'
        subprocess.run(["osascript", "-e", script], check=False, capture_output=True)
