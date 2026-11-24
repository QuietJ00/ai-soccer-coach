"""Measure a coach against a fixed set of opponents it never trained against.

Exact expected points (no dice): the opponents are toy worlds, so their transition
probabilities are known to the benchmark (never to the coach) and every policy can be
evaluated with vectorised backward induction in a few milliseconds per opponent.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import N_STEPS, SCORE_DIFF_MIN, Action, State
from soccer_coach.mdp.toy_model import ToyTransitionModel
from soccer_coach.sim.opponents import held_out_opponents
from soccer_coach.solver.dqn import ACTION_INDEX, TABLE
from soccer_coach.solver.learned_model import greedy_index, kickoff_value, plan_tensor, toy_probs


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
