"""Prompts for the author, the reviewer and the planner."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from orchestrator.config import ALLOWED, CONTRACT, GATE_TEXT, MAX_DIFF_CHARS
from orchestrator.runners import agy_command_names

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
