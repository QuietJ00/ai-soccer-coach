# AI Soccer Coach ⚽

선수 교체와 전술 변화를 **MDP**로 정의하고 Value Iteration으로 최적 정책을 찾는 AI 축구 코치.
(COSE361 인공지능 optional term project)

## 구조
```
src/soccer_coach/
  mdp/      State·Action·Reward·Transition 정의 (spaces.py = 공유 계약)
  solver/   유한 horizon Value Iteration
  sim/      Monte Carlo 시뮬레이션, 베이스라인 정책
  data/     StatsBomb Open Data → 5분 구간 테이블, 득점률 추정
  viz/      정책 히트맵, 발표용 그림
docs/       MDP_SPEC.md (설계), DECISIONS.md (계약 변경 기록)
```

## 멀티 에이전트 개발
Claude Code · Codex · Antigravity가 **각자의 git worktree**에서 동시에 작업하고, PR로 main에 합친다.
규칙은 [AGENTS.md](AGENTS.md) 하나에 모여 있다.

```bash
scripts/setup_worktrees.sh   # ../ai-soccer-coach-worktrees/{claude,codex,antigravity} 생성
```

| 에이전트 | 여는 폴더 | 담당 |
|---|---|---|
| Claude Code | `ai-soccer-coach-worktrees/claude` | MDP·solver·시뮬레이션 |
| Codex | `ai-soccer-coach-worktrees/codex` | 데이터 파이프라인·득점률 추정 |
| Antigravity | `ai-soccer-coach-worktrees/antigravity` | 시각화·노트북·발표자료 |

이 폴더(`ai-soccer-coach`)는 `main` 통합/리뷰용으로 남겨둔다.

## 개발
```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -q
```

## 데모 실행
```bash
.venv/bin/python -m soccer_coach.sim.demo                      # 경기 1판 + 정책 표 + 베이스라인 비교
.venv/bin/python -m soccer_coach.sim.demo --scheme knockout    # 토너먼트 보상
.venv/bin/python -m soccer_coach.sim.demo --section match --seed 7
```
지금은 손으로 정한 toy 모델(`mdp/toy_model.py`)을 쓴다. 데이터로 추정한 모델이 들어오면 교체된다.
