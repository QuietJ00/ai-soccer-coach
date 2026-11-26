# MDP 명세 (공유 계약)

코드상의 정의는 `src/soccer_coach/mdp/spaces.py`가 기준이다. 이 문서는 그 의도를 설명한다.

## State
| 변수 | 값 | 비고 |
|---|---|---|
| t | 0..18 (5분 단위, 18 = 종료) | 종료 상태 = terminal |
| score_diff | -2..+2 (clip) | 우리 - 상대 |
| subs_left | 0..5 | 0이면 교체 행동 불가 |
| man_adv | -1, 0, +1 | 퇴장 반영 |
| fatigue | LOW / MID / HIGH | 시간에 따라 증가, 교체 1회(종류 무관)로 한 단계 감소 |
| (확장) momentum | HMM belief | 추후 계약 변경으로 추가 |

## Action
`Stance` {DEFENSIVE, BALANCED, ATTACKING} × `SubType` {NONE, LIKE_FOR_LIKE, ATTACKING, DEFENSIVE}

## Transition
5분 동안 {우리 득점, 상대 득점, 무득점} (+ 낮은 확률의 퇴장). 득점률 λ(score_diff, t, stance, man_adv, fatigue).
- Toy 모델: 손으로 정한 λ (발표 중간보고용)
- Data 모델: StatsBomb xG 기반 Poisson 회귀로 λ 추정

## Reward
- LEAGUE: 승 3 / 무 1 / 패 0 (terminal)
- KNOCKOUT: 승 1 / 무 0.5 / 패 0 (terminal)
- 선택: 교체 1회당 `-sub_cost` (living reward)

## Solver
γ = 1, 유한 horizon → t = 18부터 거꾸로 backward induction (강의의 V_k 정의와 동일).

## 평가
베이스라인(무변경, 60/70/80분 습관적 교체)과 Monte Carlo 기대 승점 비교, 정책 히트맵, reward scheme별 정책 비교.
