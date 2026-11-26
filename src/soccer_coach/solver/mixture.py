"""Mixture-of-models transition: plan when we do not know which model is the real world.

T_mix(s, a, s') = sum_i w_i * T_i(s, a, s')

Reading the model choice as a chance node drawn *independently at every step* with
probabilities w (lecture 2, expectimax), T_mix is again a proper transition function
(non-negative, sums to one, time advances by one), so the unchanged finite-horizon value
iteration (lecture 5 p.46-49) solves it. Note this is not the same as "nature picks one
model for the whole match": V^pi under T_mix is in general NOT the weighted average of the
per-model V^pi, because the mixture re-draws the model at every step.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

from soccer_coach.mdp.spaces import Action, State
from soccer_coach.mdp.transition import TransitionModel

_WEIGHT_TOL = 1e-9


class MixtureModel:
    """Implements `soccer_coach.mdp.transition.TransitionModel` as a weighted mixture."""

    def __init__(self, models: Sequence[TransitionModel], weights: Sequence[float]) -> None:
        if len(models) == 0:
            raise ValueError("a mixture needs at least one model")
        if len(models) != len(weights):
            raise ValueError(f"{len(models)} models but {len(weights)} weights")
        ws = [float(w) for w in weights]
        if any(not math.isfinite(w) or w < 0 for w in ws):
            raise ValueError(f"weights must be finite and non-negative, got {ws}")
        if abs(sum(ws) - 1.0) > _WEIGHT_TOL:
            raise ValueError(f"weights must sum to 1, got {sum(ws)}")
        self.models: tuple[TransitionModel, ...] = tuple(models)
        total = sum(ws)  # within _WEIGHT_TOL of 1; renormalise so outcomes sum to 1 exactly
        self.weights: tuple[float, ...] = tuple(w / total for w in ws)
        # zero-weight components are skipped so that e.g. w = (1, 0) reproduces model 0 exactly
        self._components = tuple(
            (m, w) for m, w in zip(self.models, self.weights, strict=True) if w > 0
        )

    def _active(self) -> tuple[tuple[TransitionModel, float], ...]:
        return self._components

    def outcomes(self, state: State, action: Action) -> list[tuple[State, float]]:
        merged: dict[State, float] = defaultdict(float)
        for model, w in self._active():
            for nxt, p in model.outcomes(state, action):
                merged[nxt] += w * p
        return list(merged.items())

    def goal_rates(self, state: State, action: Action) -> tuple[float, float]:
        """Weighted average of the component models' expected goals (ours, theirs) per step.

        Every component must provide ``goal_rates`` (toy and data models do).
        """
        us = them = 0.0
        for model, w in self._active():
            lam_us, lam_them = model.goal_rates(state, action)  # type: ignore[attr-defined]
            us += w * lam_us
            them += w * lam_them
        return us, them
