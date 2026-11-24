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

### FM 스타일 실시간 경기 화면
```bash
.venv/bin/python -m soccer_coach.sim.live                                  # 90분 전체, MDP 코치
.venv/bin/python -m soccer_coach.sim.live --speed 3 --seed 7               # 3배속, 다른 경기
.venv/bin/python -m soccer_coach.sim.live --minute 60 --score 0-1 --subs 2 # 60분 0-1에서 시작
.venv/bin/python -m soccer_coach.sim.live --coach chase_or_protect         # 베이스라인 코치로
```
21×13 바둑판 경기장 위에서 22명과 공이 30초 단위로 움직이고, 오른쪽 패널에 코치의 5분마다의 결정과
대안들의 Q값(기대 승점)이 뜬다. 파랑 = 우리(→ 방향 공격), 빨강 = 상대, 노랑 = 공 가진 선수, 흐린 번호 = 지친 선수.
전술(수비적/균형/공격적)은 포메이션(5-4-1 / 4-4-2 / 4-3-3)으로 보인다.
득점·실점·퇴장은 전이모델이 정하고(같은 seed의 `simulate_match`와 상태 궤적이 동일), 경기장은 그 결과를 연출한다.
터미널 폭이 108칸보다 좁으면 패널이 경기장 아래로 간다. `--no-anim`은 주요 장면만 출력한다.

### 이전 경기로 학습하는 코치 (딥러닝)
```bash
.venv/bin/python -m soccer_coach.solver.train                  # model-based, 20000경기 (~45초)
.venv/bin/python -m soccer_coach.solver.train --resume         # 이어서 더 학습
.venv/bin/python -m soccer_coach.solver.train --method dqn     # model-free DQN 비교 (~100초)
.venv/bin/python -m soccer_coach.sim.live --coach learned --record   # 학습 코치로 경기, 기록 추가
```
학습 코치는 전이확률을 모르고 **경기 결과만** 본다. 둔 경기는 전부 `runs/matches.jsonl`에 쌓이고
(`live --record`로 본 경기도 포함), 학습할 때마다 그 전체 기록을 쓴다.

| 방법 | 학습하는 것 | 20000경기 후 기대 승점 |
|---|---|---|
| model-based (기본) | 신경망이 (상황, 결정) → 5분 뒤 득점·실점·퇴장·피로 확률을 예측, 그 모델을 value iteration으로 계획 | ≈1.36 (최적의 99%) |
| DQN | 신경망 Q(s,a)를 경기 결과로 직접 학습 (experience replay, target network, Double DQN) | ≈1.22–1.26 (40000경기) |
| 참고: MDP (모델을 다 앎) / 최고 베이스라인 | | 1.378 / 1.259 |

DQN이 느린 이유: 승점(3/1/0)의 잡음에 비해 행동 간 Q값 차이가 0.003점 정도로 작아서, 결과만으로는
구분하기 어렵다. 5분마다 라벨이 생기는 model-based 쪽이 훨씬 적은 경기로 배운다.
신경망은 numpy로 직접 구현했다 (새 의존성 없음).

지금은 손으로 정한 toy 모델(`mdp/toy_model.py`)을 쓴다. 데이터로 추정한 모델이 들어오면 교체된다.
