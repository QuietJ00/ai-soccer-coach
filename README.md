# AI Soccer Coach ⚽

선수 교체와 전술 변화를 **MDP**로 정의하고 Value Iteration으로 최적 정책을 찾는 AI 축구 코치.
(COSE361 인공지능 optional term project)

## 구조
```
src/soccer_coach/
  mdp/      State·Action·Reward·Transition 정의 (spaces.py = 공유 계약), toy 전이모델
  solver/   유한 horizon Value Iteration, expectimax, 혼합 모델, 학습 코치 (model-based·DQN·온라인)
  sim/      Monte Carlo 시뮬레이션, 베이스라인 정책, 실시간 경기 화면, 모델 교차·강건 평가
  data/     StatsBomb Open Data → 5분 구간 테이블, data/hybrid 전이모델 추정
  viz/      정책 히트맵, 발표용 그림
docs/       MDP_SPEC.md (설계), DECISIONS.md (계약 변경 기록), REVIEW.md, presentation/
scripts/    worktree 준비, 작업 시작, 멀티 에이전트 오케스트레이터 (orchestrate.py + orchestrator/)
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
python3 -m venv .venv && .venv/bin/pip install -e ".[data,viz,dev]"   # 데이터·그림 테스트까지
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
터미널 폭이 110칸보다 좁으면 패널이 경기장 아래로 간다. `--no-anim`은 주요 장면만 출력한다.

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

### 랜덤 상대와 경기마다 배우는 코치
```bash
.venv/bin/python -m soccer_coach.sim.learn --fresh               # 사전지식(toy)에서 3경기
.venv/bin/python -m soccer_coach.sim.learn --fresh --prior none  # 아무것도 모르는 코치로
.venv/bin/python -m soccer_coach.sim.learn --matches 5 --speed 3 # 이어서 5경기 더
.venv/bin/python -m soccer_coach.sim.learn --practice 100        # 경기 사이 빠른 연습 100경기
.venv/bin/python -m soccer_coach.sim.learn --same-seed           # 같은 상대·같은 seed 반복
```
- **상대는 매 경기 랜덤이고 코치는 모른다.** 처음에 손으로 정한 `ToyParams`(우리/상대 공격력, 역습,
  밀집수비, 지고 있을 때 압박, 체력 소모 속도, 퇴장 확률)를 경기마다 무작위로 뽑는다 (`sim/opponents.py`).
- **매 5분 최선의 선택**: 지금까지 배운 확률로 계획한 기대 승점이 가장 높은 결정을 고른다.
  가끔(처음 50%, 경험이 쌓이면 10%) 다른 결정을 시도한다. 안 그러면 더 나은 선택을 영영 모른다.
- **경기가 끝나면 확률 수정**: 그 경기 결과로 "다음 5분 득점·실점·퇴장·피로 확률"을 업데이트하고 다시
  계획한다. 기본은 **사전지식 + 보정**: 사전지식 모델(`--prior`, 기본 toy)의 예측에서 출발하고,
  신경망은 그 예측과의 차이만 배운다. 경기가 적으면 사전지식을 따르고, 쌓일수록 경험이 반영된다.
  `--prior none`이면 처음엔 모든 확률이 1/3(아무것도 모름)이다.
- 경기마다 상대 정보 공개, 코치가 믿는 확률 변화(학습 전 → 후), 처음 보는 상대 40팀 상대 실력이 나온다.
  코치는 `runs/online/`에 저장돼 다음 실행 때 이어서 배운다.

처음 보는 상대 40팀 평균 기대 승점:

| 코치 | 기대 승점 |
|---|---|
| 아무것도 모르는 코치 (= 아무것도 안 바꾸기) | 1.126 |
| 아무것도 모르는 코치, 400경기 학습 후 | 1.084 |
| 일부러 틀린 사전지식 + 보정: 처음 → 400경기 후 | 1.176 → 1.276 |
| 맞는 사전지식(toy) + 보정: 처음 → 400경기 후 | 1.284 → 1.282 |
| 고정 규칙 (지면 공격, 이기면 수비) | 1.174 |
| 기본 상대용 MDP (상대 정보 없음) | 1.284 |
| 상대를 다 아는 최적 | 1.305 |

아무것도 모르는 상태에서 배우면 400경기로는 오르지 않는다: (상황, 결정)마다 관측이 몇 번뿐이라
예측 오차가 결정 간 실제 차이보다 크고, 계획이 그 오차를 유리한 쪽으로 골라 쓴다 (#61).
사전지식에서 출발하면 틀린 사전지식이라도 경험으로 고쳐지며 오른다.
같은 seed만 반복(`--same-seed`)하면 그 경기의 운을 규칙으로 외워서 일반 실력은 떨어진다.

전이모델은 세 가지다 (`--model`): 손으로 정한 `toy`(`mdp/toy_model.py`), StatsBomb 230경기로 추정한
`data`, toy를 사전분포로 둔 `hybrid`(`data/`). 데이터 모델은 관측 교란 때문에 계수를 인과적 전술 효과로
읽을 수 없고, 모델 간 강건성은 `sim/cross_eval.py`, `sim/robust_eval.py`가 평가한다.
