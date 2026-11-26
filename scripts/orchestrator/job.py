"""One agent's run: claim an issue, build until the gate passes, PR, review, merge."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from orchestrator.config import CI_POLL_SECONDS, GATE_STEPS, RUNNER_BINARY, Ctx, _print_lock
from orchestrator.parsing import (
    area_violations,
    branch_issue,
    ci_state,
    commit_message,
    dependencies,
    eligible_issues,
    first_paragraph,
    parse_marker,
    parse_verdict,
    slugify,
    strip_area_tag,
    tail,
)
from orchestrator.prompts import author_prompt, review_prompt
from orchestrator.runners import (
    AGY_DENIED_MARK,
    RunnerUnavailable,
    invocation,
    notify,
    runner_command,
    runner_failure,
    sh,
    wait_for_runner,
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
                # the CI fix is new code: it needs its own APPROVE before it can be merged
                approved, status = self.review_loop(issue, branch, guide, pr)
                if not approved:
                    return False, f"CI 수정 후 리뷰: {status}"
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
            prompt = author_prompt(self.agent, issue, branch, guide, runner=self.runner)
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
        if result["pr"]:  # resumed with an open PR: review and merge what is pushed, not stale
            sh(["git", "push", "-u", "origin", "HEAD"], self.wt)
        else:
            result["pr"] = self.open_pr(issue)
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
