"""Cross-model evaluation: is the data model's optimal policy exploiting its own errors?

    python -m soccer_coach.sim.cross_eval            # league, sub_cost 0.02 -> table + CSV

Policies: pi* solved on each model in `sim.models.MODEL_NAMES` (toy, data, hybrid) and the
three hand-written baselines. Each is evaluated EXACTLY (fixed-policy evaluation, lecture 5
p.74-75) on every model. The diagonal (solve and evaluate on the same model) equals that
model's V*(initial_state); the off-diagonal shows how much a policy loses when the world is
the other model, i.e. its robustness to model misspecification. A pi* that looks great on
its own model but collapses elsewhere is optimising the model's errors (e.g. confounded
coefficients such as DEFENSIVE stance x1.42 goals for), the planning analogue of
overfitting (lecture 6 p.33).
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from soccer_coach.mdp.policy import PolicyLike, policy_fn
from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import (
    STEP_MINUTES,
    Policy,
    State,
    all_states,
)
from soccer_coach.mdp.transition import TransitionModel
from soccer_coach.sim.baselines import BASELINES
from soccer_coach.sim.robust_eval import (
    CSV_FIELDS,
    RULE_SOURCE,
    RobustRow,
    robust_evaluate,
)
from soccer_coach.sim.robust_eval import (
    star_name as mdp_name,
)
from soccer_coach.sim.robust_eval import (
    write_csv as _write_robust_csv,
)
from soccer_coach.sim.ui import BASELINE_KO, describe, pad, typical_fatigue

__all__ = [
    "CSV_FIELDS",
    "DEFAULT_CSV",
    "CrossEval",
    "CrossEvalRow",
    "cross_evaluate",
    "disagreement",
    "format_policy_diff",
    "format_robustness",
    "format_table",
    "main",
    "mdp_name",
    "representative_states",
    "write_csv",
]

# runs/ is gitignored. The CSV uses robust_eval's schema (CSV_FIELDS, LF line endings), so it
# matches the committed sim/results/cross_eval.csv that robust_eval writes and viz reads.
DEFAULT_CSV = Path("runs/cross_eval.csv")
# (minute, score_diff) situations used to show what each policy actually decides
REPRESENTATIVE = ((70, -1), (80, 1))
REPRESENTATIVE_SUBS = 3


@dataclass(frozen=True)
class CrossEvalRow:
    policy: str  # "pi_star_<model>" or a baseline name
    kind: str  # "mdp" | "baseline"
    solved_on: str  # model the policy was optimised for ("" for baselines)
    eval_model: str
    expected_points: float  # V^pi(initial_state) under eval_model
    optimal_points: float  # V*(initial_state) under eval_model
    regret: float  # optimal_points - expected_points (>= 0)


@dataclass(frozen=True)
class CrossEval:
    rows: list[CrossEvalRow]
    policies: dict[str, PolicyLike]
    optimal: dict[str, float]  # eval_model -> V*(initial_state)

    def value(self, policy: str, eval_model: str) -> float:
        for r in self.rows:
            if r.policy == policy and r.eval_model == eval_model:
                return r.expected_points
        raise KeyError((policy, eval_model))


def cross_evaluate(
    scheme: RewardScheme = RewardScheme.LEAGUE,
    sub_cost: float = 0.02,
    models: Mapping[str, TransitionModel] | None = None,
) -> CrossEval:
    """Evaluate every (policy source x evaluation model) pair at kick-off."""
    robust = robust_evaluate(scheme, sub_cost, models, w_toys=())
    policies = {name: info.policy for name, info in robust.policies.items()}
    rows = [
        CrossEvalRow(
            policy=r.policy,
            kind="baseline" if r.solved_on == RULE_SOURCE else "mdp",
            solved_on="" if r.solved_on == RULE_SOURCE else r.solved_on,
            eval_model=r.eval_model,
            expected_points=r.value,
            optimal_points=robust.optimal[r.eval_model],
            regret=r.regret,
        )
        for r in robust.rows
    ]
    return CrossEval(rows, policies, robust.optimal)


def disagreement(a: Policy, b: Policy) -> tuple[float, float]:
    """Fraction of non-terminal states where two policies differ (any action, stance only)."""
    states = [s for s in all_states() if not s.is_terminal]
    any_diff = sum(a[s] != b[s] for s in states)
    stance_diff = sum(a[s].stance != b[s].stance for s in states)
    return any_diff / len(states), stance_diff / len(states)


def representative_states() -> list[State]:
    return [
        State(m // STEP_MINUTES, d, REPRESENTATIVE_SUBS, 0, typical_fatigue(m // STEP_MINUTES))
        for m, d in REPRESENTATIVE
    ]


def _label(name: str) -> str:
    if name.startswith("pi_star_"):
        return f"π* ({name.removeprefix('pi_star_')}로 계획)"
    return BASELINE_KO.get(name, name)


def format_table(result: CrossEval) -> str:
    models = list(result.optimal)
    head = pad("정책 \\ 평가 모델", 28) + "".join(pad(m, 16, right=True) for m in models)
    lines = [head, "-" * (28 + 16 * len(models))]
    for pname in result.policies:
        cells = []
        for m in models:
            v = result.value(pname, m)
            cells.append(pad(f"{v:.3f} ({v - result.optimal[m]:+.3f})", 16, right=True))
        lines.append(pad(_label(pname), 28) + "".join(cells))
    lines.append("괄호 = 그 모델의 최적값 V*(시작) 대비 차이 (0이면 그 모델의 최적 정책)")
    return "\n".join(lines)


def format_robustness(result: CrossEval) -> str:
    models = list(result.optimal)
    lines = []
    for src in models:
        own = result.value(mdp_name(src), src)
        for other in models:
            if other == src:
                continue
            there = result.value(mdp_name(src), other)
            best_baseline = max(
                (result.value(b, other), b) for b in result.policies if b in BASELINES
            )
            lines.append(
                f"π*({src}): {src}에서 {own:.3f} → {other}에서 {there:.3f} "
                f"(하락 {own - there:.3f}, "
                f"{other} 최적 대비 손실 {result.optimal[other] - there:.3f}, "
                f"{other}의 최고 규칙 {BASELINE_KO[best_baseline[1]]} {best_baseline[0]:.3f})"
            )
            if there < best_baseline[0]:
                lines.append(
                    f"  → π*({src})는 {other} 세계에서 단순 규칙보다도 못하다: "
                    f"{src} 모델의 가정{'(교란된 계수)' if src == 'data' else ''}에 "
                    "과적합된 정책이다."
                )
    return "\n".join(lines)


def format_policy_diff(result: CrossEval) -> str:
    models = list(result.optimal)
    lines = []
    for i, m1 in enumerate(models):
        for m2 in models[i + 1 :]:
            a, b = result.policies[mdp_name(m1)], result.policies[mdp_name(m2)]
            any_diff, stance_diff = disagreement(a, b)  # type: ignore[arg-type]
            lines.append(
                f"π*({m1}) vs π*({m2}): 결정이 다른 상태 {any_diff:.1%} "
                f"(전술만 비교하면 {stance_diff:.1%})"
            )
    for s in representative_states():
        lines.append(
            f"{s.t * STEP_MINUTES}분 점수차 {s.score_diff:+d} "
            f"(교체 {s.subs_left}장, 피로 {s.fatigue.name}):"
        )
        for pname, policy in result.policies.items():
            lines.append("    " + pad(_label(pname), 28) + describe(policy_fn(policy)(s)))
    return "\n".join(lines)


def write_csv(result: CrossEval, path: Path) -> None:
    _write_robust_csv(
        [
            RobustRow(
                r.policy,
                r.solved_on or RULE_SOURCE,
                None,
                r.eval_model,
                r.expected_points,
                r.regret,
            )
            for r in result.rows
        ],
        path,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="모델 교차 평가: 각 모델(toy/data/hybrid)로 푼 π*와 규칙들"
    )
    parser.add_argument("--scheme", choices=[s.value for s in RewardScheme], default="league")
    parser.add_argument("--sub-cost", type=float, default=0.02)
    parser.add_argument("--out", type=Path, default=DEFAULT_CSV, help="CSV 저장 경로")
    args = parser.parse_args(argv)

    scheme = RewardScheme(args.scheme)
    result = cross_evaluate(scheme, args.sub_cost)
    print(f"모델 교차 평가 | 보상: {scheme.value} | 교체 비용 {args.sub_cost} | 시작 시점 기대값\n")
    print("[1] 정확한 정책 평가 (행 = 정책, 열 = 평가 모델)")
    print(format_table(result), end="\n\n")
    print("[2] 모델 오지정에 대한 강건성")
    print(format_robustness(result), end="\n\n")
    print("[3] 정책 차이")
    print(format_policy_diff(result))
    write_csv(result, args.out)
    print(f"\nCSV 저장: {args.out}")


if __name__ == "__main__":
    main()
