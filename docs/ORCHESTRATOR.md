# 오케스트레이터 (`scripts/orchestrate.py`)

이슈를 골라 에이전트에게 맡기고 PR과 리뷰까지 진행한다.
기본 모드는 거기서 **멈추고 사람이 머지**한다. `--auto` 모드는 머지하고 다음 작업으로 넘어간다.

```
열린 이슈 (agent:<이름>, status:in-progress 아님, 선행 이슈 닫힘)
  → scripts/start_task.sh 로 이슈 선점 + 브랜치 생성
  → 에이전트를 headless로 실행 (codex exec / claude -p / agy -p), 해당 worktree에서
  → 완료 검사: 담당 영역 확인 + ruff check + ruff format --check + pytest
       실패하면 실패 로그를 넣어 다시 실행 (--max-fix, 기본 3회)
  → push + PR 생성 (Closes #n)
  → 다른 에이전트가 diff 리뷰 → PR 코멘트로 남김
       VERDICT: CHANGES 면 수정 → 검사 → push → 재리뷰 (--max-review, 기본 2회)
  → 기본: 멈춤. 요약표 출력 + macOS 알림

  --auto 일 때 이어서:
  → GitHub CI 대기. 실패하면 CI 로그를 넣어 수정 → push → 다시 대기
  → 리뷰 APPROVE + CI 통과면 머지 (기본 squash). 충돌이면 main에 rebase 후 한 번 더 시도
  → 다음 라운드: 머지로 선행 조건이 풀린 이슈를 처리
  → 처리할 이슈가 없으면 플래너(Claude, 읽기 전용)가 다음 이슈를 최대 3개 만든다
  → 반복
```

## 사용법

```bash
scripts/orchestrate.py --dry-run                     # 무엇을 할지만 보여줌 (아무것도 안 바꿈)
scripts/orchestrate.py                               # 세 에이전트 각각 이슈 1개씩, 머지는 사람이
scripts/orchestrate.py --auto                        # 머지까지 하고 끝날 때까지 계속
scripts/orchestrate.py --auto --max-rounds 3         # 라운드 수 제한
scripts/orchestrate.py --agents codex --issue 6      # 이슈 하나만
scripts/orchestrate.py --agents antigravity --runner antigravity=claude   # Antigravity 대신 Claude
scripts/orchestrate.py --model claude=sonnet --effort codex=medium         # 모델 바꾸기
scripts/orchestrate.py --max-budget-usd 5            # claude 1회 실행 비용 상한
```

`--auto`는 `--auto-merge --loop --plan`을 합친 것이라 하나씩 따로 켤 수도 있다.
예를 들어 `--auto-merge --loop`만 쓰면 새 이슈는 만들지 않고 있는 이슈만 끝까지 처리한다.

로그와 프롬프트, 에이전트 출력, 검사 실패 내용은 `runs/orchestrator/<시각>/`에 남는다 (git에는 안 올라감).
마지막 줄의 **종료 이유**를 보면 왜 멈췄는지 알 수 있다.

## 모델 (기본값, `--model`로 바꿀 수 있음)

| 실행기 | 에이전트 | 모델 | effort |
|---|---|---|---|
| `claude -p` | claude, 리뷰어, 플래너 | `opus` | `medium` |
| `codex exec` | codex, 리뷰어 | `gpt-6.1-sol` | `high` |
| `agy -p` | antigravity | `gemini-4-neon-medium` | (모델 이름에 포함) |

`--model RUNNER=MODEL`, `--effort RUNNER=LEVEL`로 바꿀 수 있다 (RUNNER는 `claude`/`codex`/`agy`).

## 무인 실행 전 로그인

- **Claude:** 오래 돌릴 거면 `claude setup-token`으로 장기 토큰을 만들어 둔다. 일반 로그인은 중간에 만료될 수 있다.
- **Codex, Antigravity:** 각 앱/CLI에 로그인돼 있으면 된다 (`codex login`, `agy`).

## 사용량 한도·로그인 문제

CLI가 사용량 한도(예: Claude의 5시간 한도)나 로그인 문제로 답을 못 하면, 그 실행은 **리뷰 결과나 실패한 시도로 세지 않는다.** 대신 15분마다 짧은 확인 요청(`Reply with exactly: PONG`)을 보내며 기다리고, 풀리면 같은 단계를 다시 실행한다. 최대 대기 시간은 `--max-wait-hours`(기본 6시간)다. 그 안에 풀리지 않으면 그 이슈는 "사용 불가"로 표시되고 멈춘다. 다음 실행에서 이어서 진행한다.

## `--auto`가 멈추는 경우

- **완료:** 플래너가 수업 범위에서 할 일이 더 없다고 판단했다.
- **사람 확인 필요:** 한 라운드에서 머지된 PR이 하나도 없다. 예를 들어 리뷰가 두 번 연속 반려됐거나, CI가 계속 실패했거나, 에이전트가 `BLOCKED`를 냈거나, 머지 충돌이 났다. 그 PR이나 브랜치는 남아 있으니 확인한 뒤 다시 실행하면 이어서 진행한다.
- **상한 도달:** `--max-rounds`(기본 8)에 도달했다.
- **사람만 할 수 있는 일:** 공유 계약 변경, 발표, 제출 같은 일은 이슈로 만들지 않는다. 대신 출력에 `[planner] 사람이 할 일:`로 표시한다.

## 규칙

- **자동 머지 조건:** 리뷰 `VERDICT: APPROVE`와 GitHub CI 통과를 둘 다 만족해야 한다. CI 실패를 고친 커밋도 새 코드이므로 다시 리뷰를 받아 APPROVE가 나와야 머지한다. `--auto-merge`는 리뷰를 끈 상태(`--reviewer X=none`)와 함께 쓸 수 없다. 사용자 결정이며 `docs/DECISIONS.md`에 기록돼 있다.
- **선행 이슈:** 이슈 본문에 `Depends on #5`, `Blocked by #4, #5`, `선행: #5` 중 하나를 쓰면 그 이슈가 닫힐 때까지 기다린다. 플래너가 만드는 이슈에도 자동으로 붙는다.
- **담당 영역:** AGENTS.md 표를 그대로 검사한다. 공유 계약 파일(`spaces.py`, `transition.py`, `MDP_SPEC.md`, `DECISIONS.md`, `pyproject.toml`)을 바꾸면 검사에서 실패한다. 계약 변경은 사람이 따로 PR로 한다.
- **에이전트 권한:** 에이전트는 push, `gh`, 브랜치 전환을 못 한다. Claude는 도구 차단 목록으로, Codex는 workspace-write 샌드박스로 막는다. push, PR, 머지는 오케스트레이터만 한다.
- **다른 세션과 같이 쓰지 않기:** 오케스트레이터는 `ai-soccer-coach-worktrees/<에이전트>` 폴더의 브랜치를 바꾼다. 실행하는 동안에는 Codex 앱, Antigravity, Claude 채팅 세션이 그 폴더에서 작업하지 않게 한다.
- **Antigravity:** Antigravity CLI `agy`로 돌린다. 파일 수정은 허용하고, 명령은 허용 목록(`git`, `.venv/bin/ruff`, `.venv/bin/pytest` 등)만 쓸 수 있다. `git push`, `gh`, 브랜치 전환은 차단 목록으로 막는다. Codex와 달리 OS 샌드박스가 없으니, 담당 영역 검사와 리뷰가 안전장치다. 실험해 보니 agy는 읽기 전용 모드를 보장할 수 없어서, **작성자로만 쓰고 리뷰어나 플래너로는 쓸 수 없다.** Antigravity 작업의 리뷰는 Codex가 맡는다. `agy`가 없는 Mac에서는 자동으로 건너뛴다.
- **커밋은 오케스트레이터가:** 에이전트는 커밋하지 않는다 (프롬프트로 금지). worktree의 git 데이터는 메인 저장소의 `.git` 안에 있어서 Codex·agy에는 `--add-dir`로 그 폴더를 열어 준다. 오케스트레이터가 에이전트의 `SUMMARY`를 메시지로 커밋한다.
- **이어서 진행:** 이전 실행이 멈춘 이슈는 다음 실행에서 이어서 처리한다. 대상은 worktree가 그 이슈 브랜치에 있고, 그 이슈를 오케스트레이터가 실제로 실행한 기록(`runs/orchestrator/*/<에이전트>-<번호>-build*.out.txt`)이 있는 경우다. 남은 변경을 먼저 커밋하고 검사해서, 통과하면 에이전트를 다시 돌리지 않고 바로 PR로 넘어간다. 이미 열린 PR이 있으면 먼저 push해서, 리뷰와 머지가 로컬과 같은 커밋을 보게 한다.
- **건너뛰는 경우:** worktree에 커밋 안 된 변경이 있는데 위의 '이어서 진행' 대상이 아니면, 그 에이전트는 건너뛴다. 사람이나 앱이 작업 중일 수 있기 때문이다.
- **Codex 네트워크:** Codex 샌드박스는 기본적으로 네트워크가 꺼져 있다. 데이터 다운로드나 `pip install`이 필요하면 `~/.codex/config.toml`에서 `sandbox_workspace_write.network_access = true`를 켠다.

## 코드 구조

`scripts/orchestrate.py`는 명령줄 진입점이고, 나머지는 `scripts/orchestrator/`에 있다 (표준 라이브러리만 사용).

| 모듈 | 내용 |
|---|---|
| `config.py` | 에이전트·담당 영역·기본 실행기/모델 상수, 실행 설정 `Ctx` |
| `parsing.py` | 이슈 제목·담당 영역·리뷰 판정·계획 JSON·명령줄 지정 파싱 (순수 함수) |
| `prompts.py` | 작성자·리뷰어·플래너 프롬프트 |
| `runners.py` | `claude`/`codex`/`agy` 실행 명령, 사용량 한도 감지와 대기, 알림 |
| `job.py` | 에이전트 한 명의 실행: 이슈 선점 → 검사 통과까지 작성 → PR → 리뷰 → 머지 |
| `planner.py` | 프로젝트 상태를 읽고 다음 이슈를 만드는 플래너 |

`scripts/`와 `docs/ORCHESTRATOR.md`는 어느 에이전트의 담당 영역도 아니다. 그래서 오케스트레이터 자체의 수정은 오케스트레이터로 돌릴 수 없고 (담당 영역 검사에서 멈춘다), 사람이나 대화형 세션이 직접 PR로 한다.

