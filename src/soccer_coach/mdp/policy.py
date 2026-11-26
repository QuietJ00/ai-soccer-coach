"""Shared policy type alias and callable adapter across solver and sim."""

from __future__ import annotations

from collections.abc import Callable

from soccer_coach.mdp.spaces import Action, Policy, State

PolicyLike = Policy | Callable[[State], Action]


def policy_fn(policy: PolicyLike) -> Callable[[State], Action]:
    """Adapt a dict Policy or callable rule into a (state -> action) function."""
    return policy.__getitem__ if isinstance(policy, dict) else policy
