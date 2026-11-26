"""Measure a coach against a fixed set of opponents it never trained against.

Exact expected points (no dice): the opponents are toy worlds, so their transition
probabilities are known to the benchmark (never to the coach) and every policy can be
evaluated with vectorised backward induction in a few milliseconds per opponent.

    python -m soccer_coach.sim.benchmark                 # MDP coach planned on the toy model
    python -m soccer_coach.sim.benchmark --model data    # ... planned on the StatsBomb model
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence

import numpy as np

from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import N_STEPS, SCORE_DIFF_MIN, Action, State
from soccer_coach.mdp.toy_model import ToyTransitionModel
from soccer_coach.mdp.transition import TransitionModel
from soccer_coach.sim.baselines import BASELINES
from soccer_coach.sim.demo import pad
from soccer_coach.sim.models import DEFAULT_MODEL, MODEL_KO, MODEL_NAMES, load_model
from soccer_coach.sim.opponents import held_out_opponents
from soccer_coach.solver.dqn import ACTION_INDEX, TABLE
from soccer_coach.solver.learned_model import greedy_index, kickoff_value, plan_tensor, toy_probs
from soccer_coach.solver.value_iteration import solve


def policy_index_of(rule: Callable[[State], Action]) -> np.ndarray:
    """A rule (state -> action) as an action-index tensor (N_STEPS, diff, subs, man, fatigue)."""
    pol = np.zeros((N_STEPS, 5, 6, 3, 3), dtype=np.int64)
    for s in TABLE.states:
        if not s.is_terminal:
            cell = (s.t, s.score_diff - SCORE_DIFF_MIN, s.subs_left, s.man_adv + 1, s.fatigue)
            pol[cell] = ACTION_INDEX[rule(s)]
    return pol


class Benchmark:
    def __init__(
        self, scheme: RewardScheme, sub_cost: float, n: int = 40, seed: int = 2024
    ) -> None:
        self.scheme, self.sub_cost = scheme, sub_cost
        self.opponents = held_out_opponents(n, seed)
        self.probs = [toy_probs(ToyTransitionModel(o.params())) for o in self.opponents]

    def value(self, policy: np.ndarray) -> float:
        """Average expected points of a fixed policy over the benchmark opponents."""
        return float(
            np.mean(
                [
                    kickoff_value(plan_tensor(p, self.scheme, self.sub_cost, policy), policy)
                    for p in self.probs
                ]
            )
        )

    def oracle(self) -> float:
        """Average of each opponent's own optimum (a coach that knows every opponent)."""
        return float(
            np.mean([kickoff_value(plan_tensor(p, self.scheme, self.sub_cost)) for p in self.probs])
        )

    def nominal(self) -> float:
        """The MDP solved for the default opponent, played against all of them."""
        q = plan_tensor(toy_probs(ToyTransitionModel()), self.scheme, self.sub_cost)
        return self.value(greedy_index(q))


def planned_policy_index(
    model: TransitionModel, scheme: RewardScheme, sub_cost: float
) -> np.ndarray:
    """pi* of `model` (exact value iteration) as an action-index tensor."""
    if isinstance(model, ToyTransitionModel):  # same backward induction, vectorised
        return greedy_index(plan_tensor(toy_probs(model), scheme, sub_cost))
    _, policy = solve(model, scheme, sub_cost=sub_cost)
    return policy_index_of(policy.__getitem__)


def benchmark_rows(
    model_name: str, scheme: RewardScheme, sub_cost: float, n: int = 40, seed: int = 2024
) -> list[tuple[str, float]]:
    """(label, average expected points over the held-out opponents), oracle first."""
    bench = Benchmark(scheme, sub_cost, n=n, seed=seed)
    model = load_model(model_name)
    rows = [
        ("oracle (상대별 최적)", bench.oracle()),
        (
            f"MDP π* ({model_name} 모델로 계획)",
            bench.value(planned_policy_index(model, scheme, sub_cost)),
        ),
    ]
    rows += [(name, bench.value(policy_index_of(fn))) for name, fn in BASELINES.items()]
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="처음 보는 상대 40팀에 대한 코치 벤치마크")
    parser.add_argument("--model", choices=MODEL_NAMES, default=DEFAULT_MODEL, help="계획용 모델")
    parser.add_argument("--scheme", choices=[s.value for s in RewardScheme], default="league")
    parser.add_argument("--sub-cost", type=float, default=0.02)
    parser.add_argument("--n", type=int, default=40, help="벤치마크 상대 수")
    parser.add_argument("--seed", type=int, default=2024, help="상대 생성 시드")
    args = parser.parse_args(argv)

    scheme = RewardScheme(args.scheme)
    print(
        f"벤치마크 | 계획 모델: {MODEL_KO[args.model]} | 보상: {scheme.value} | "
        f"상대 {args.n}팀 (toy 세계, seed {args.seed})"
    )
    print("-" * 60)
    for label, value in benchmark_rows(args.model, scheme, args.sub_cost, args.n, args.seed):
        print(pad(label, 32) + f"{value:8.3f}")


if __name__ == "__main__":
    main()
