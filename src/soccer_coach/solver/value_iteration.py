"""Finite-horizon value iteration (backward induction) and fixed-policy evaluation.

The match ends after N_STEPS, so with gamma = 1 the lecture's V_k(s) ("optimal value with k
steps left") is exact: start from the terminal rewards at full time and sweep t backwards once.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable

from soccer_coach.mdp.reward import RewardScheme, step_reward, terminal_reward
from soccer_coach.mdp.spaces import (
    N_STEPS,
    Action,
    Policy,
    Stance,
    State,
    SubType,
    Values,
    all_states,
    legal_actions,
)
from soccer_coach.mdp.transition import TransitionModel

PolicyLike = Policy | Callable[[State], Action]
_EPS = 1e-12


def q_value(
    model: TransitionModel, values: Values, state: State, action: Action, sub_cost: float = 0.0
) -> float:
    """Q(s, a) = R(a) + sum_s' T(s, a, s') V(s') (one-step look-ahead, gamma = 1)."""
    future = sum(p * values[nxt] for nxt, p in model.outcomes(state, action))
    return step_reward(action, sub_cost) + future


def solve(
    model: TransitionModel, scheme: RewardScheme, sub_cost: float = 0.0
) -> tuple[Values, Policy]:
    """Optimal values V*(s) and policy pi*(s) for every state.

    Ties are broken towards "do nothing special": BALANCED stance, no substitution.
    """
    by_t = _states_by_time()
    values: Values = {s: terminal_reward(s.score_diff, scheme) for s in by_t[N_STEPS]}
    policy: Policy = {}
    for t in reversed(range(N_STEPS)):
        for s in by_t[t]:
            best_q, best_a = float("-inf"), None
            for a in sorted(legal_actions(s), key=action_preference):
                q = q_value(model, values, s, a, sub_cost)
                if q > best_q + _EPS:
                    best_q, best_a = q, a
            values[s], policy[s] = best_q, best_a
    return values, policy


def evaluate_policy(
    model: TransitionModel, policy: PolicyLike, scheme: RewardScheme, sub_cost: float = 0.0
) -> Values:
    """V^pi(s): expected reward when following a fixed policy (lecture: policy evaluation)."""
    act = policy.__getitem__ if isinstance(policy, dict) else policy
    by_t = _states_by_time()
    values: Values = {s: terminal_reward(s.score_diff, scheme) for s in by_t[N_STEPS]}
    for t in reversed(range(N_STEPS)):
        for s in by_t[t]:
            values[s] = q_value(model, values, s, act(s), sub_cost)
    return values


def _states_by_time() -> dict[int, list[State]]:
    by_t: dict[int, list[State]] = defaultdict(list)
    for s in all_states():
        by_t[s.t].append(s)
    return by_t


def action_preference(a: Action) -> tuple:
    """Tie-break order: BALANCED first, then no substitution (the "do nothing special" action)."""
    return (a.stance is not Stance.BALANCED, a.sub is not SubType.NONE, a.stance, a.sub)
