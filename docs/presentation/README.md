# 발표 자료 및 시각화 그림 목록 (COSE361 AI Soccer Coach)

이 디렉터리는 중간보고서(`notebooks/interim_report.ipynb`), 중간보고(11/30) 발표 슬라이드 원고([`interim_slides.md`](interim_slides.md)), 및 최종 발표에 사용하는 모든 그림(`figures/*.png`)과 학습 곡선 원천 데이터(`data/*.csv`)를 보관한다.

## 1. 그림 목록 표

| 파일명 | 보여주는 것 | 강의 개념 (COSE361) | 핵심 메시지 한 줄 |
|---|---|---|---|
| `figures/mdp_diagram.png` | State(5변수) → Action(전술×교체) → Transition(5분) → Reward 구조도 | 5. MDP (p.13–14, 29) Decision Network & MDP | 축구 교체·전술을 5분 단위 유한 horizon MDP로 정식화했다. |
| `figures/toy_stance_rates.png` | 전술(수비/균형/공격)별 우리·상대 득점률 배수 막대 | 5. MDP (p.29, 36) Transition Model | 공격하면 더 넣지만 더 많이 먹히므로 점수·시간에 맞는 전술 전환이 필수적이다. |
| `figures/value_iteration_progress.png` | 85분→60분→30분→0분 역산 과정 4장면 | 5. MDP (p.47–49) Time-Limited Value `V_k(s)` | 경기 끝(90분) 보상에서 거꾸로 한 번 훑으면 정확한 최적 가치가 채워진다. |
| `figures/values_league.png` | 리그전 상태 가치 히트맵 `V*(t, 점수차)` | 5. MDP (p.47–49) Value Function `V*(s)` | 킥오프 기대 승점은 1.378점이며 막판으로 갈수록 리드는 3점, 열세는 0점에 수렴한다. |
| `figures/policy_league.png` | 리그전(3/1/0) 최적 정책 히트맵 (전술 색 + 교체 기호) | 5. MDP (p.27–32) Grid World 최적 정책 | 리그전은 승리 가중치가 커 후반 체력 저하 구간에서 적극적으로 교체를 활용한다. |
| `figures/policy_knockout.png` | 토너먼트(1/0.5/0) 최적 정책 히트맵 | 5. MDP (p.27–32) Grid World 최적 정책 | 토너먼트는 무승부 가치가 상대적으로 커 후반 교체 구간이 리그전보다 짧다. |
| `figures/policy_compare.png` | 리그전 vs 토너먼트 최적 정책 나란히 비교 | 5. MDP (p.31–32) 보상 변화와 정책 변화 | 같은 경기 역학이라도 보상 체계가 바뀌면 최적 교체 시점과 빈도가 달라진다. |
| `figures/q_values_examples.png` | 70분 0:1 / 80분 1:0 상황에서 12개 행동의 `Q(s,a)` 막대 | 5. MDP (p.76–77) Policy Extraction | 70분 0:1은 공격수 투입(`A+a`), 80분 1:0은 수비수 투입(`D+d`)이 `argmax Q`로 선택된다. |
| `figures/baseline_comparison.png` | MDP 최적 vs 사람 규칙 3개 기대 승점(정확+MC CI) 및 승/무/패 비율 | 5. MDP (p.74–75) Fixed Policy Evaluation | MDP 정책(1.378)이 최고 사람 규칙(1.259)을 +0.119점 앞서며 1만 경기 MC와 일치한다. |
| `figures/learning_model_vs_dqn.png` | Model-Based 신경망 전이모델 vs Model-Free DQN 학습 곡선 & 최적 일치율 | 7. Deep Learning (p.43–45) 신경망 학습 | 5분마다 라벨이 생기는 Model-Based가 최종 승점만 받는 DQN보다 훨씬 적은 경기로 수렴한다. |
| `figures/online_learning_curve.png` | 무지 출발 vs 사전지식(오차/정확 Toy)+보정 `OnlineCoach`의 40팀 held-out 실력 곡선 | 6. ML (p.33) Held-Out Generalization | 무지 출발은 1.126(무변화)에서 400경기 안에 개선되지 않는(1.084) 반면, 오차 사전지식+보정 코치는 1.176→1.276점(최고 1.280)까지 상승해 기본 MDP(1.284)에 근접한다. |
| `figures/overfitting_curve.png` | 사전지식(오차)+보정 코치의 랜덤 상대 학습 vs 같은 상대·seed 반복 학습 과적합 곡선 | 6. ML (p.33, 58) Overfitting | 같은 상대·seed만 반복하면 단일 경기 궤적에 과적합돼 40팀 일반화 실력이 1.176→1.132로 하락하는 반면, 랜덤 상대 학습은 1.276까지 상승한다. |
| `figures/belief_probs_evolution.png` | 학습 전(1/3) → 10 → 100 → 400경기 무지 출발 코치의 예측 득점·실점 확률 변화 | 6. ML (p.72–74) Softmax 출력 확률 | 균등(33.3%)에서 출발한 Softmax 예측이 경기가 쌓일수록 실제 Toy 득점·실점률 수준으로 내려오지만, 400경기만으로는 전술별 정교한 보정에 한계가 남는다. |
| `figures/choice_probs_evolution.png` | 12개 행동의 선택 확률 변화 (Stacked Area) | 5. MDP (p.109–111) · 6. ML 탐색→활용 | 초반에 동률·탐색으로 퍼졌던 선택 확률이 학습과 함께 최선 결정 하나로 수렴한다. |
| `figures/opponent_performance.png` | 벤치마크 40팀별 `(Oracle − 코치)` 기대 승점 격차 막대 | 6. ML (p.33, 38) Error Analysis | 400경기 시점 사전지식+보정 `OnlineCoach`(평균 격차 0.029)는 고정 규칙(0.131)·무지 출발(0.221)을 크게 앞서며, 지면 압박이 강한 상대(T25·T37·T3)에서만 격차가 남는다. |
| `figures/sub_cost_sensitivity.png` | `sub_cost` (0~0.10)에 따른 평균 교체 횟수 & 기대 승점 변화 | 5. MDP (p.32) Living Reward · 6. ML (p.36) Hyperparameter | 교체 비용이 커질수록 평균 교체 횟수가 단조 감소하며 정책의 보수성을 조절한다. |
| `figures/data_vs_toy_policy.png` | StatsBomb 데이터 모델 vs Toy 모델 최적 정책 히트맵 나란히 (리그, `sub_cost=0.02`) | 5. MDP (p.31–32) 모델 변화와 정책 변화 / 6. ML (p.35) MLE | 전이모델이 바뀌면 최적 정책이 크게 달라지며, 교란된 수비 계수 때문에 데이터 모델은 수비 전술을 과도하게 선택한다. |
| `figures/data_coefficients.png` | StatsBomb 데이터 모델의 득점·실점 `exp(β)` 배수 막대 + 95% match bootstrap CI | 3. Bayes Net / 6. ML (p.34–36) Poisson MLE, MAP | 관측 데이터 교란(예: 수비 전술 시 득점률 상승)과 넓은 CI로 인해 계수를 인과적 전술 효과로 해석할 수 없다. |
| `figures/data_model_fit.png` | 테스트셋(35경기) 평균 득점 로그우도 비교 (`constant` / `toy` / `data` / `state_only`) | 6. ML (p.33, 38) Held-Out / Test · Baseline 평가 | 데이터 모델(-0.47876)은 상수 모델(-0.47806)과 거의 동률(Δ=-0.00071)로 예측력 개선이 미미하다. |
| `figures/data_cross_eval.png` | 정책(푼 모델·사람 규칙) × 평가 모델(`toy`/`data`/`hybrid`) 기대 승점 히트맵 (열 최고값 ★ 강조) | 5. MDP (p.31–32, p.74–75) Fixed Policy Evaluation · 6. ML (p.33) 모델 오지정 | 교란된 데이터 모델 정책(`π*_data`)은 Toy 모델에서 0.916점으로 급락해 모델 오지정의 위험을 보여준다. |
| `figures/robust_tradeoff.png` | 혼합 가중치 `w_toy`(0–1)에 따른 평가 모델별 기대 승점 곡선, 최악값 곡선, 최고 사람 규칙 기준선, max-min 최적 `w*` | 2. Game (p.52) 기대값 vs 최악값 기준 · 5. MDP 모델 불확실성 | `w_toy=0.75` 혼합 정책은 최악값 1.356점으로 모든 모델에서 최고 사람 규칙(최악값 1.259)을 상회한다. |
| `figures/robust_regret.png` | 정책별 최대 Regret (`max_m [V*_m − V^π_m]`) 비교 막대 | 2. Game (p.52) Minimax Regret · 5. MDP 모델 불확실성 | `w_toy=0.50` 혼합 정책의 최대 regret(0.209)은 Toy·Data 단일 모델 정책(0.450–0.462) 대비 절반 이하이며, Hybrid 정책(0.306)보다도 낮다. |
| `figures/causal_graph.png` | 팀 실력(관측 안 됨, 점선)·실제 점수 차·시간·전술·교체·체력·득점의 인과 그래프(DAG)와 뒷문 경로 강조 | 3. Bayes Net (1) p.34–43 조건부 독립 · (2) p.13, 17, 22 구조와 분해 | 회귀가 실제 점수 차 대신 ±2 클리핑 관측치만 조건화해 실제 점수 차를 완전히 통제하지 못하므로 뒷문 경로의 잔여 교란이 남을 수 있다. |
| `figures/causal_confounding_evidence.png` | StatsBomb 전술 계수(`stance:DEFENSIVE`, `stance:ATTACKING`)의 득점·실점 `exp(β)` 막대와 상식 기대 방향 화살표 | 3. Bayes Net (2) p.21–22 교란(Confounding) · 6. ML (p.33) 일반화와 한계 | 수비 전술의 득점 배수(×1.42)와 공격 전술의 실점 배수(×0.87)가 상식과 반대로 추정돼 인과적 전술 효과로 해석할 수 없다. |

---

## 2. 최종 발표 슬라이드 순서 제안

1. **문제 정의**: 축구 교체·전술이 왜 순차적 의사결정(MDP)인가
2. **MDP 정의**: State 5변수 · Action 12개 · Transition · Reward (`mdp_diagram.png`)
3. **전이모델 (Toy)**: 전술별 득점·실점 트레이드오프 (`toy_stance_rates.png`)
4. **Value Iteration**: 90분에서 거꾸로 채워지는 `V_k(s)`와 최종 `V*(s)` (`value_iteration_progress.png`, `values_league.png`)
5. **최적 정책 히트맵 & Policy Extraction**: LEAGUE vs KNOCKOUT 비교 + 70분/80분 Q값 (`policy_compare.png`, `q_values_examples.png`, `sub_cost_sensitivity.png`)
6. **베이스라인 비교**: MDP 최적 vs 사람 규칙 3개 (`baseline_comparison.png`)
7. **학습 코치 (딥러닝 & 온라인 학습)**: Model-Based vs DQN, 랜덤 상대 일반화, 과적합, Softmax 확률·선택 수렴, 40팀 상대별 분석 (`learning_model_vs_dqn.png`, `online_learning_curve.png`, `overfitting_curve.png`, `belief_probs_evolution.png`, `choice_probs_evolution.png`, `opponent_performance.png`)
8. **데이터 기반 모델 (StatsBomb) & 인과 교란·교차 평가**: 230경기(161/34/35 분할) Poisson MLE·Laplace smoothing 추정 계수, 테스트 로그우도 비교, Bayes Net 인과 그래프(뒷문 경로와 ±2 클리핑 잔여 교란), Toy 대비 정책 변화 및 교차평가 하락 (`data_coefficients.png`, `data_model_fit.png`, `causal_graph.png`, `causal_confounding_evidence.png`, `data_vs_toy_policy.png`, `data_cross_eval.png`)
9. **모델 불확실성·강건한 정책과 한계/확장**: 혼합 정책(`w_toy`)의 max-min 최악값 트레이드오프(`w=0.75`)와 minimax regret 절충(`w=0.50`), 상태 공간 추상화(score_diff 클리핑), 선수 개인 능력치/포지션 확장, 실시간 경기장 데모(`sim.live`) 시연 (`robust_tradeoff.png`, `robust_regret.png`)

---

## 3. 재생성 명령어

```bash
# 전체 그림 24종 일괄 재생성 (~12초)
.venv/bin/python -m soccer_coach.viz.report --all

# 이슈 #7: 정책·가치 히트맵 4종 (~2초)
.venv/bin/python -m soccer_coach.viz.policy_heatmap

# 이슈 #8: 중간보고 그림 전체 (~3초)
.venv/bin/python -m soccer_coach.viz.report --interim

# 이슈 #38: 데이터 모델 그림 4종 (~2초)
.venv/bin/python -m soccer_coach.viz.data_model

# 이슈 #45: 모델 불확실성·강건성 그림 3종 (~1초)
.venv/bin/python -m soccer_coach.viz.robustness

# 이슈 #51: 중간보고(11/30) 발표 슬라이드 원고 생성 (~1초)
.venv/bin/python -m soccer_coach.viz.slides

# 이슈 #57: 인과 그래프(Bayes Net) 및 교란 증거 그림 2종 (~1초)
.venv/bin/python -m soccer_coach.viz.causal_graph

# 3단계: 학습 곡선 CSV에서 그림만 빠르게 재생성 (~2초)
.venv/bin/python -m soccer_coach.viz.learning

# 3단계: CSV부터 새로 계산 후 그림 생성 (~2분, --online-matches 2000 옵션 가능)
.venv/bin/python -m soccer_coach.viz.learning --compute
```
