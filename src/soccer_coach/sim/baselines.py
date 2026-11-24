"""Hand-written coaching rules to compare against the MDP policy."""

from __future__ import annotations

from collections.abc import Callable

from soccer_coach.mdp.spaces import STEP_MINUTES, Action, Stance, State, SubType

HABITUAL_SUB_MINUTES = (60, 70, 80)


def never_change(state: State) -> Action:
    """Balanced for 90 minutes, no substitutions."""
    return Action(Stance.BALANCED, SubType.NONE)


def habitual_subs(state: State) -> Action:
    """Balanced, fresh legs at 60', 70', 80' (a common real-world habit)."""
    return Action(Stance.BALANCED, _habit_sub(state))


def chase_or_protect(state: State) -> Action:
    """Habitual subs; attack when behind after 60', defend a lead after 75'."""
    minute = state.t * STEP_MINUTES
    if state.score_diff < 0 and minute >= 60:
        stance = Stance.ATTACKING
    elif state.score_diff > 0 and minute >= 75:
        stance = Stance.DEFENSIVE
    else:
        stance = Stance.BALANCED
    return Action(stance, _habit_sub(state))


def _habit_sub(state: State) -> SubType:
    due = state.t * STEP_MINUTES in HABITUAL_SUB_MINUTES
    return SubType.LIKE_FOR_LIKE if due and state.subs_left > 0 else SubType.NONE


BASELINES: dict[str, Callable[[State], Action]] = {
    "never_change": never_change,
    "habitual_subs": habitual_subs,
    "chase_or_protect": chase_or_protect,
}
