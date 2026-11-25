# AGENTS.md — 모든 AI 에이전트 공통 규칙

이 저장소는 **Claude Code, Codex, Antigravity** 세 에이전트가 동시에 개발한다.
이 파일이 유일한 기준(single source of truth)이다. `CLAUDE.md`, `GEMINI.md`, `.agent/rules/`는 모두 이 파일을 가리킨다.

## 프로젝트
AI 축구 코치: 선수 교체·전술 결정을 **MDP**로 정의하고, 데이터(StatsBomb)로 전이확률을 추정한 뒤
**유한 horizon Value Iteration(backward induction)**으로 최적 정책을 계산한다. 설계는 `docs/MDP_SPEC.md`.

## 너는 누구인가 → 담당 영역
작업 디렉터리 이름(worktree 폴더명)이 곧 에이전트 이름이다: `claude` / `codex` / `antigravity`.

| 에이전트 | 담당 영역 (이 경로만 수정) |
|---|---|
| claude | `src/soccer_coach/mdp/` (spaces.py 제외), `solver/`, `sim/`, 해당 테스트 |
| codex | `src/soccer_coach/data/`, 데이터 기반 TransitionModel, 해당 테스트 |
| antigravity | `src/soccer_coach/viz/`, `notebooks/`, `docs/presentation/`, 해당 테스트 |

- 남의 영역 파일은 **수정하지 않는다**. 필요하면 해당 영역 이슈에 코멘트로 요청한다.
- **공유 계약(contract)**: `src/soccer_coach/mdp/spaces.py`, `mdp/transition.py`, `docs/MDP_SPEC.md`, `pyproject.toml`.
  바꿀 때는 그 변경만 담은 별도 PR을 만들고 `docs/DECISIONS.md`에 한 줄 기록한다.
- 다른 영역의 결과물이 아직 없으면 기다리지 말고 **가짜 데이터/가짜 policy로 개발**한다 (계약의 타입만 맞추면 된다).

## 작업 흐름
1. 할 일은 **GitHub Issues**에 있다: `gh issue list --label agent:<내이름>`
2. 시작: `scripts/start_task.sh <이슈번호> <짧은-slug>`
   → `origin/main`에서 `<내이름>/<이슈번호>-<slug>` 브랜치 생성 + 이슈에 `status:in-progress` 라벨.
   이미 `status:in-progress`인 이슈는 건드리지 않는다.
3. 작업 중 main이 바뀌었으면: `scripts/sync.sh` (rebase onto origin/main)
4. 끝나면 아래 "완료 기준"을 통과시킨 뒤:
   ```bash
   git push -u origin HEAD
   gh pr create --fill --title "[<내이름>] #<이슈번호> <요약>" --body "Closes #<이슈번호>"
   ```
5. **main에 직접 push 금지. PR 머지는 사람(사용자)만 한다.**
   예외: 사용자가 `scripts/orchestrate.py --auto`를 실행하면, 리뷰 APPROVE와 CI 통과를 모두 만족한 PR만
   오케스트레이터가 자동 머지한다 (`docs/ORCHESTRATOR.md`). 에이전트가 직접 `gh pr merge`를 하지는 않는다. 다른 에이전트의 브랜치를 수정·force-push하지 않는다.

## 완료 기준 (PR 전 필수)
```bash
.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/pytest -q
```
- 새 기능에는 테스트를 함께 넣는다. CI(GitHub Actions)가 같은 검사를 돌린다.
- 커밋 메시지: `[<내이름>] <무엇을 왜>` (예: `[codex] add 5-min interval table from StatsBomb events`)

## 환경
- Python ≥ 3.11, 각 worktree마다 자체 `.venv` (`python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"`)
- 영역별 추가 의존성: data → `pip install -e ".[data,dev]"`, viz → `pip install -e ".[viz,dev]"`
- 의존성 추가는 `pyproject.toml` 변경이므로 계약 변경 규칙을 따른다.
- 원본 데이터는 `data/raw/`, 가공 데이터는 `data/processed/` (git에 올리지 않음). 강의자료 PDF/zip도 커밋 금지.

## 코딩 규칙
- 타입 힌트 사용, 함수는 작고 순수하게. 상태/행동은 반드시 `spaces.py`의 `State`/`Action`을 쓴다.
- Policy 형식: `dict[State, Action]`, Value 형식: `dict[State, float]` (`spaces.Policy`, `spaces.Values`).
- 확률을 반환하는 함수는 합이 1인지 테스트로 확인한다.
