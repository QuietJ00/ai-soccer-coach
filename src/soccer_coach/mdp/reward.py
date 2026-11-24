"""Reward functions. Different schemes should produce different optimal policies."""

from __future__ import annotations

from enum import StrEnum

from soccer_coach.mdp.spaces import Action, SubType


class RewardScheme(StrEnum):
    LEAGUE = "league"  # win 3 / draw 1 / loss 0 (expected points)
    KNOCKOUT = "knockout"  # win 1 / draw 0.5 (penalty shoot-out) / loss 0


def terminal_reward(score_diff: int, scheme: RewardScheme | str) -> float:
    scheme = RewardScheme(scheme)  # also accepts "league" / "knockout"
    if scheme is RewardScheme.LEAGUE:
        return 3.0 if score_diff > 0 else 1.0 if score_diff == 0 else 0.0
    if scheme is RewardScheme.KNOCKOUT:
        return 1.0 if score_diff > 0 else 0.5 if score_diff == 0 else 0.0
    raise ValueError(f"unknown scheme: {scheme}")


def step_reward(action: Action, sub_cost: float = 0.0) -> float:
    """Living reward: optional small penalty for spending a substitution."""
    return -sub_cost if action.sub is not SubType.NONE else 0.0
