# 반자동 오케스트레이터 (`scripts/orchestrate.py`)

이슈를 골라 에이전트에게 맡기고 PR과 리뷰까지 진행한 뒤 **멈춘다. 머지는 사람이 한다.**

```
열린 이슈 (agent:<이름>, status:in-progress 아님, 선행 이슈 닫힘)
  → scripts/start_task.sh 로 이슈 선점 + 브랜치 생성
  → 에이전트를 headless로 실행 (codex exec / claude -p), 해당 worktree에서
  → 완료 검사: 담당 영역 확인 + ruff check + ruff format --check + pytest
       실패하면 실패 로그를 넣어 다시 실행 (--max-fix, 기본 3회)
  → push + PR 생성 (Closes #n)
  → 다른 에이전트가 diff 리뷰 → PR 코멘트로 남김
       VERDICT: CHANGES 면 수정 → 검사 → push → 재리뷰 (--max-review, 기본 2회)
  → 멈춤. 요약표 출력 + macOS 알림
```

## 사용법

```bash
scripts/orchestrate.py --dry-run                     # 무엇을 할지만 보여줌 (아무것도 안 바꿈)
scripts/orchestrate.py                               # claude, codex 각각 이슈 1개씩, 동시에
scripts/orchestrate.py --agents codex --issue 6      # 이슈 하나만
scripts/orchestrate.py --agents antigravity --runner antigravity=claude   # Antigravity 대신 Claude
scripts/orchestrate.py --max-budget-usd 5            # claude 1회 실행 비용 상한
```

로그와 프롬프트, 에이전트 출력, 검사 실패 내용은 `runs/orchestrator/<시각>/`에 남는다 (git에는 안 올라감).

## 규칙

- **선행 이슈:** 이슈 본문에 `Depends on #5`, `Blocked by #4, #5`, `선행: #5` 중 하나를 쓰면 그 이슈가 닫힐 때까지 기다린다.
- **담당 영역:** AGENTS.md 표를 그대로 검사한다. 공유 계약 파일(`spaces.py`, `transition.py`, `MDP_SPEC.md`, `DECISIONS.md`, `pyproject.toml`)을 바꾸면 검사에서 실패한다. 계약 변경은 사람이 따로 PR로 한다.
- **에이전트 권한:** 에이전트는 push, `gh`, 브랜치 전환을 못 한다. Claude는 도구 차단 목록으로, Codex는 workspace-write 샌드박스로 막는다. push와 PR은 오케스트레이터만 한다.
- **Antigravity:** CLI가 없어 기본으로 건너뛴다. `--runner antigravity=claude`로 Claude가 antigravity worktree에서 대신 작업하게 할 수 있다.
- **건너뛰는 경우:** worktree에 커밋 안 된 변경이 있으면 그 에이전트는 건너뛴다.
- **Codex 네트워크:** Codex 샌드박스는 기본적으로 네트워크가 꺼져 있다. 데이터 다운로드나 `pip install`이 필요하면 `~/.codex/config.toml`에서 `sandbox_workspace_write.network_access = true`를 켠다.
