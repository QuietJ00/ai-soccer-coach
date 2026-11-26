"""Toy transition model with hand-set goal rates (for the interim report, before data lands).

One step = 5 minutes. Within a step, independently:
- we score with prob 1 - exp(-lambda_us), they score with prob 1 - exp(-lambda_them)
- our fatigue rises one level with prob `fatigue_rise_prob` (higher in the second half);
  a substitution first lowers it by one level
- a red card for us or for them with small probability
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

from soccer_coach.mdp.spaces import (
    N_STEPS,
    Action,
    Fatigue,
    Stance,
    State,
    SubType,
    clip_score_diff,
)


def _stance_default(defensive: float, balanced: float, attacking: float) -> dict[Stance, float]:
    return {Stance.DEFENSIVE: defensive, Stance.BALANCED: balanced, Stance.ATTACKING: attacking}


@dataclass(frozen=True)
class ToyParams:
    # ~1.35 goals per team per 90 minutes -> per 5-minute step
    base_rate: float = 1.35 / N_STEPS
    # stance multipliers: attacking scores more but concedes even more, defending gives up
    # more of our attack than it saves -> balanced maximises goal difference, the others
    # only pay off through the reward's shape (protecting a lead, chasing a deficit)
    stance_us: dict[Stance, float] = field(default_factory=lambda: _stance_default(0.55, 1.0, 1.35))
    stance_them: dict[Stance, float] = field(
        default_factory=lambda: _stance_default(0.75, 1.0, 1.55)
    )
    # game-state effect: the trailing opponent pushes harder (per goal of lead)
    score_effect_them: float = 0.12
    # man advantage (+1 = they are a player down)
    man_adv_us: float = 0.35
    man_adv_them: float = 0.30
    # our fatigue lowers our attack and helps theirs
    fatigue_us: dict[Fatigue, float] = field(
        default_factory=lambda: {Fatigue.LOW: 1.0, Fatigue.MID: 0.9, Fatigue.HIGH: 0.78}
    )
    fatigue_them: dict[Fatigue, float] = field(
        default_factory=lambda: {Fatigue.LOW: 1.0, Fatigue.MID: 1.1, Fatigue.HIGH: 1.25}
    )
    # prob. that fatigue rises one level per step, (first half, second half)
    fatigue_rise_prob: tuple[float, float] = (0.05, 0.2)
    # extra effect of the substitution type during the step it is made
    sub_us: dict[SubType, float] = field(
        default_factory=lambda: {
            SubType.NONE: 1.0,
            SubType.LIKE_FOR_LIKE: 1.0,
            SubType.ATTACKING: 1.1,
            SubType.DEFENSIVE: 0.85,
        }
    )
    sub_them: dict[SubType, float] = field(
        default_factory=lambda: {
            SubType.NONE: 1.0,
            SubType.LIKE_FOR_LIKE: 1.0,
            SubType.ATTACKING: 1.15,
            SubType.DEFENSIVE: 0.9,
        }
    )
    red_card_prob_us: float = 0.004
    red_card_prob_them: float = 0.004


class ToyTransitionModel:
    """Implements `soccer_coach.mdp.transition.TransitionModel`."""

    def __init__(self, params: ToyParams | None = None) -> None:
        self.params = params or ToyParams()

    def goal_rates(self, state: State, action: Action) -> tuple[float, float]:
        """Expected goals (ours, theirs) in one step, given the fatigue after the substitution."""
        p = self.params
        fatigue = _fatigue_after_sub(state.fatigue, action.sub)
        lam_us = (
            p.base_rate
            * p.stance_us[action.stance]
            * max(0.2, 1 + p.man_adv_us * state.man_adv)  # same floor as lam_them
            * p.fatigue_us[fatigue]
            * p.sub_us[action.sub]
        )
        lam_them = (
            p.base_rate
            * p.stance_them[action.stance]
            * max(0.2, 1 + p.score_effect_them * state.score_diff)
            * max(0.2, 1 - p.man_adv_them * state.man_adv)
            * p.fatigue_them[fatigue]
            * p.sub_them[action.sub]
        )
        return lam_us, lam_them

    def head_marginals(
        self, state: State, action: Action
    ) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
        """Unclipped per-step marginals: (score delta -1/0/+1, man_adv delta -1/0/+1, fatigue)."""
        p = self.params
        lam_us, lam_them = self.goal_rates(state, action)
        p_us = 1 - math.exp(-lam_us)
        p_them = 1 - math.exp(-lam_them)
        p_score = (
            (1 - p_us) * p_them,
            (1 - p_us) * (1 - p_them) + p_us * p_them,
            p_us * (1 - p_them),
        )
        p_man = (
            p.red_card_prob_us,
            1 - p.red_card_prob_us - p.red_card_prob_them,
            p.red_card_prob_them,
        )
        base_fatigue = _fatigue_after_sub(state.fatigue, action.sub)
        rise = p.fatigue_rise_prob[0 if state.t < N_STEPS // 2 else 1]
        if base_fatigue is Fatigue.HIGH:
            p_fatigue = (0.0, 0.0, 1.0)
        elif base_fatigue is Fatigue.MID:
            p_fatigue = (0.0, 1 - rise, rise)
        else:
            p_fatigue = (1 - rise, rise, 0.0)
        return p_score, p_man, p_fatigue

    def outcomes(self, state: State, action: Action) -> list[tuple[State, float]]:
        if state.is_terminal:
            raise ValueError("no transitions from a terminal state")
        if action.sub is not SubType.NONE and state.subs_left == 0:
            raise ValueError("no substitutions left")
        p_score, p_man, p_fatigue = self.head_marginals(state, action)
        subs_left = state.subs_left - (action.sub is not SubType.NONE)
        merged: dict[State, float] = defaultdict(float)
        for d_goal, pg in zip((-1, 0, 1), p_score, strict=True):
            for fatigue, pf in zip(Fatigue, p_fatigue, strict=True):
                if pf == 0.0:
                    continue
                for d_red, pr in zip((-1, 0, 1), p_man, strict=True):
                    nxt = State(
                        t=state.t + 1,
                        score_diff=clip_score_diff(state.score_diff + d_goal),
                        subs_left=subs_left,
                        man_adv=max(-1, min(1, state.man_adv + d_red)),
                        fatigue=fatigue,
                    )
                    merged[nxt] += pg * pf * pr
        return list(merged.items())


def _fatigue_after_sub(fatigue: Fatigue, sub: SubType) -> Fatigue:
    if sub is SubType.NONE or fatigue is Fatigue.LOW:
        return fatigue
    return Fatigue(fatigue - 1)
