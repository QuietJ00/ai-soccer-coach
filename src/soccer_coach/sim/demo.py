"""Terminal demo: one simulated match, the policy table and a baseline comparison.

    python -m soccer_coach.sim.demo                    # everything, league scoring
    python -m soccer_coach.sim.demo --scheme knockout --seed 7
    python -m soccer_coach.sim.demo --section policy
    python -m soccer_coach.sim.demo --model data       # StatsBomb-fitted transition model

Default model: the hand-set ToyTransitionModel (`--model toy`).
"""

from __future__ import annotations

import argparse
import random
import unicodedata
from collections.abc import Sequence

from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import (
    N_STEPS,
    SCORE_DIFF_MAX,
    SCORE_DIFF_MIN,
    STEP_MINUTES,
    Action,
    Fatigue,
    Policy,
    State,
    Values,
    initial_state,
)
from soccer_coach.mdp.transition import TransitionModel
from soccer_coach.sim.baselines import BASELINES
from soccer_coach.sim.models import DEFAULT_MODEL, MODEL_KO, MODEL_NAMES, load_model
from soccer_coach.sim.simulate import evaluate_mc, simulate_match
from soccer_coach.solver.value_iteration import evaluate_policy, solve

STANCE_KO = {"DEFENSIVE": "수비적", "BALANCED": "균형", "ATTACKING": "공격적"}
SUB_KO = {
    "NONE": "",
    "LIKE_FOR_LIKE": " + 교체(같은 포지션)",
    "ATTACKING": " + 교체(공격수 투입)",
    "DEFENSIVE": " + 교체(수비수 투입)",
}
FATIGUE_KO = {Fatigue.LOW: "낮음", Fatigue.MID: "중간", Fatigue.HIGH: "높음"}
STANCE_SHORT = {"DEFENSIVE": "D", "BALANCED": "B", "ATTACKING": "A"}
SUB_SHORT = {"NONE": "", "LIKE_FOR_LIKE": "+s", "ATTACKING": "+a", "DEFENSIVE": "+d"}
BASELINE_KO = {
    "never_change": "아무것도 안 바꿈",
    "habitual_subs": "60/70/80분 습관 교체",
    "chase_or_protect": "지면 공격, 이기면 수비",
}


def describe(action: Action) -> str:
    return STANCE_KO[action.stance.name] + SUB_KO[action.sub.name]


def short(action: Action) -> str:
    return STANCE_SHORT[action.stance.name] + SUB_SHORT[action.sub.name]


def pad(text: str, width: int, right: bool = False) -> str:
    """Pad by terminal display width (Korean characters take two columns)."""
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)
    space = " " * max(0, width - w)
    return space + text if right else text + space


def typical_fatigue(t: int) -> Fatigue:
    """Fatigue assumed for the policy table: low in the first half, high after 70'."""
    minute = t * STEP_MINUTES
    return Fatigue.LOW if minute < 45 else Fatigue.MID if minute < 70 else Fatigue.HIGH


def step_event(s: State, nxt: State) -> str:
    events = []
    if nxt.score_diff > s.score_diff:
        events.append("⚽ 득점")
    elif nxt.score_diff < s.score_diff:
        events.append("실점")
    if nxt.man_adv < s.man_adv:
        events.append("우리 팀 퇴장")
    elif nxt.man_adv > s.man_adv:
        events.append("상대 퇴장")
    return ", ".join(events)


def format_match(trajectory: Sequence[tuple[State, Action | None]], values: Values) -> str:
    cols = [("분", 4), ("점수차", 7), ("피로도", 7), ("남은 교체", 10), ("V*", 6)]
    head = "".join(pad(name, w) for name, w in cols) + pad("AI 코치 결정", 30) + "이번 5분"
    lines = [head, "-" * 80]
    for (s, a), (nxt, _) in zip(trajectory, trajectory[1:], strict=False):
        lines.append(
            pad(f"{s.t * STEP_MINUTES}'", 4)
            + pad(f"{s.score_diff:+d}", 7)
            + pad(FATIGUE_KO[s.fatigue], 7)
            + pad(str(s.subs_left), 10)
            + pad(f"{values[s]:.2f}", 6)
            + pad(describe(a), 30)
            + step_event(s, nxt)
        )
    final = trajectory[-1][0]
    result = "승" if final.score_diff > 0 else "무" if final.score_diff == 0 else "패"
    lines.append(f"90' 종료: 점수차 {final.score_diff:+d} → {result}")
    return "\n".join(lines)


def format_policy_table(policy: Policy, subs_left: int = 3, man_adv: int = 0) -> str:
    lines = [
        f"가로 = 분, 세로 = 점수차 (남은 교체 {subs_left}장, 수적 상황 {man_adv:+d}, "
        "피로도는 전반 낮음 / 70분 전 중간 / 이후 높음으로 가정)",
        "D 수비적, B 균형, A 공격적 | +s 같은 포지션 교체, +a 공격수 투입, +d 수비수 투입",
        "      " + "".join(f"{t * STEP_MINUTES:>5}" for t in range(N_STEPS)),
    ]
    for d in range(SCORE_DIFF_MAX, SCORE_DIFF_MIN - 1, -1):
        cells = [
            short(policy[State(t, d, subs_left, man_adv, typical_fatigue(t))])
            for t in range(N_STEPS)
        ]
        lines.append(f"  {d:+d}  " + "".join(f"{c:>5}" for c in cells))
    return "\n".join(lines)


def format_baselines(
    model: TransitionModel,
    policy: Policy,
    values: Values,
    scheme: RewardScheme,
    sub_cost: float,
    n_matches: int,
    seed: int,
) -> str:
    unit = "기대 승점" if scheme is RewardScheme.LEAGUE else "기대 보상"
    s0 = initial_state()
    rows = [("MDP 정책", values[s0], policy)]
    rows += [
        (BASELINE_KO[name], evaluate_policy(model, fn, scheme, sub_cost)[s0], fn)
        for name, fn in BASELINES.items()
    ]
    lines = [
        pad("정책", 24) + pad(unit, 11) + f"승 / 무 / 패 (시뮬레이션 {n_matches}경기)   평균 교체",
        "-" * 80,
    ]
    for label, exact, fn in rows:
        st = evaluate_mc(model, fn, scheme, n_matches=n_matches, seed=seed, sub_cost=sub_cost)
        lines.append(
            pad(label, 24)
            + pad(f"{exact:.3f}", 11)
            + pad(f"{st.win_rate:.0%} / {st.draw_rate:.0%} / {st.loss_rate:.0%}", 32)
            + f"{st.avg_subs:.1f}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="AI 축구 코치 데모")
    parser.add_argument("--model", choices=MODEL_NAMES, default=DEFAULT_MODEL, help="전이 모델")
    parser.add_argument("--scheme", choices=[s.value for s in RewardScheme], default="league")
    parser.add_argument("--seed", type=int, default=3, help="경기 시뮬레이션 시드")
    parser.add_argument("--sub-cost", type=float, default=0.02, help="교체 1회당 비용")
    parser.add_argument("--n-matches", type=int, default=2000, help="베이스라인 비교 경기 수")
    parser.add_argument("--section", choices=["all", "match", "policy", "baselines"], default="all")
    args = parser.parse_args(argv)

    scheme = RewardScheme(args.scheme)
    model = load_model(args.model)
    values, policy = solve(model, scheme, sub_cost=args.sub_cost)
    label = "리그전 (승 3 / 무 1 / 패 0)" if scheme is RewardScheme.LEAGUE else "토너먼트"
    print(f"AI 축구 코치 데모 | 보상: {label} | 모델: {MODEL_KO[args.model]}\n")

    if args.section in ("all", "match"):
        print(f"[1] 경기 시뮬레이션 (seed {args.seed})")
        trajectory = simulate_match(model, policy, random.Random(args.seed))
        print(format_match(trajectory, values), end="\n\n")
    if args.section in ("all", "policy"):
        print("[2] 정책 표")
        print(format_policy_table(policy), end="\n\n")
    if args.section in ("all", "baselines"):
        print("[3] 베이스라인 비교 (경기 시작 시점)")
        print(
            format_baselines(
                model, policy, values, scheme, args.sub_cost, args.n_matches, args.seed
            )
        )


if __name__ == "__main__":
    main()
