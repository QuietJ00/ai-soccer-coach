"""Finite-horizon value iteration (backward induction from full time). Owner: claude.

Expected API:
    solve(model: TransitionModel, scheme: RewardScheme, sub_cost: float = 0.0)
        -> tuple[Values, Policy]
"""

from __future__ import annotations

from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import Policy, Values
from soccer_coach.mdp.transition import TransitionModel


def solve(
    model: TransitionModel, scheme: RewardScheme, sub_cost: float = 0.0
) -> tuple[Values, Policy]:
    raise NotImplementedError("tracked in a GitHub issue (area:solver)")
