"""Learned five-minute TransitionModel (COSE361 MDP lecture 5 p.29/36).

Goals, fatigue, and net dismissals are conditionally independent given (s,a):
lecture 3 (1) p.34-43 / (2) p.13,17,23. Goal counts are Poisson regressions;
outcomes deliberately uses toy_model's Bernoulli approximation 1-exp(-lambda),
so multiple goals per side are collapsed to one. Fatigue uses a small conditional
frequency table (HMM lecture 4 p.28), with half-specific stationarity. Dismissals
are exclusive net events (none/us/them), as in the toy model; simultaneous equal
reds cancel. These assumptions compress T, rather than claiming causal effects.

Reference coding: BALANCED stance, NONE sub, score_diff=0, man_adv=0, LOW fatigue,
first half. Fatigue in the goal regression is AFTER a one-level substitution
reset, matching ToyTransitionModel. Sub coefficients apply only in that interval.
All non-reference coefficients are log rate ratios; exp(beta) is a multiplier.
The state-only ablation disables action indicators and uses pre-action fatigue,
preserving the serialized feature order and transition mechanics.
See fitted/REPORT.md for training provenance, coefficients and limitations.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from soccer_coach.data.serialization import write_json
from soccer_coach.mdp.spaces import (
    N_STEPS,
    Action,
    Fatigue,
    Stance,
    State,
    SubType,
    clip_score_diff,
)

DEFAULT_PARAMS = Path(__file__).with_name("fitted") / "params.json"
FEATURE_NAMES = (
    "intercept",
    "stance:DEFENSIVE",
    "stance:ATTACKING",
    "sub:LIKE_FOR_LIKE",
    "sub:ATTACKING",
    "sub:DEFENSIVE",
    "score:-2",
    "score:-1",
    "score:1",
    "score:2",
    "man:-1",
    "man:1",
    "fatigue:MID",
    "fatigue:HIGH",
    "second_half",
)


def features(state: State, action: Action, *, include_actions: bool = True) -> np.ndarray:
    """Reference-coded x(s,a), controlling for score and time (ML p.66-74)."""
    if not include_actions:
        # State-only ablation also removes the indirect sub effect on workload.
        action = Action(Stance.BALANCED, SubType.NONE)
    fatigue = max(0, int(state.fatigue) - (action.sub is not SubType.NONE))
    return np.array(
        [
            1.0,
            action.stance is Stance.DEFENSIVE,
            action.stance is Stance.ATTACKING,
            action.sub is SubType.LIKE_FOR_LIKE,
            action.sub is SubType.ATTACKING,
            action.sub is SubType.DEFENSIVE,
            state.score_diff == -2,
            state.score_diff == -1,
            state.score_diff == 1,
            state.score_diff == 2,
            state.man_adv == -1,
            state.man_adv == 1,
            fatigue == Fatigue.MID,
            fatigue == Fatigue.HIGH,
            state.t >= N_STEPS // 2,
        ],
        dtype=float,
    )


def fatigue_support(fatigue: int, substituted: bool) -> tuple[int, ...]:
    """At most one level from the ORIGINAL state, with toy-model reset semantics."""
    base = max(0, fatigue - substituted)
    return tuple(range(base, min(2, base + 1) + 1))


class DataTransitionModel:
    """Protocol-compatible factorized transition model; runtime needs only numpy.

    ``fatigue_probabilities[f, half, substituted, next_f]`` stores probabilities
    after masking and renormalizing the three-category Laplace estimate.
    ``red_probabilities`` is (no net red, our net red, opponent net red).
    Numerical prediction bounds [-30,30] prevent floating-point overflow when
    extrapolating; training reports how often these bounds are reached.
    """

    def __init__(
        self,
        coef_for: Any,
        coef_against: Any,
        fatigue_probabilities: Any,
        red_probabilities: Any,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.coef_for = self._array(coef_for, (len(FEATURE_NAMES),), "coef_for")
        self.coef_against = self._array(coef_against, (len(FEATURE_NAMES),), "coef_against")
        self.fatigue_probabilities = self._array(
            fatigue_probabilities, (3, 2, 2, 3), "fatigue_probabilities"
        )
        self.red_probabilities = self._array(red_probabilities, (3,), "red_probabilities")
        for name, probabilities in (
            ("fatigue", self.fatigue_probabilities),
            ("red", self.red_probabilities),
        ):
            if (probabilities < 0).any() or not np.allclose(
                probabilities.sum(axis=-1), 1.0, atol=1e-12, rtol=0
            ):
                raise ValueError(f"{name} probabilities must be nonnegative and sum to one")
        for f in range(3):
            for sub in range(2):
                impossible = set(range(3)) - set(fatigue_support(f, bool(sub)))
                if any((self.fatigue_probabilities[f, :, sub, n] != 0).any() for n in impossible):
                    raise ValueError("fatigue probabilities violate one-level/reset support")
        self.metadata = dict(metadata or {})
        # Prediction configuration is fixed with the read-only parameter arrays;
        # later metadata updates attach reports without changing this model.
        self._include_actions = self.metadata.get("feature_set") != "state_only"
        self._outcome_cache: dict[
            tuple[bool, int, int, Fatigue, Action],
            tuple[tuple[int, int, Fatigue, float], ...],
        ] = {}

    @staticmethod
    def _array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
        result = np.array(value, dtype=float, copy=True)
        if result.shape != shape or not np.isfinite(result).all():
            raise ValueError(f"{name} must be finite with shape {shape}")
        result.setflags(write=False)
        return result

    def goal_rates(self, state: State, action: Action) -> tuple[float, float]:
        """Return expected goals for/against in one five-minute decision step."""
        x = features(state, action, include_actions=self._include_actions)
        return tuple(
            math.exp(max(-30.0, min(30.0, float(x @ coef))))
            for coef in (self.coef_for, self.coef_against)
        )

    def outcomes(self, state: State, action: Action) -> list[tuple[State, float]]:
        """T(s,a,.) with toy scoring, clipping, and aggregation of identical states."""
        if state.is_terminal:
            raise ValueError("no transitions from a terminal state")
        substituted = action.sub is not SubType.NONE
        if substituted and state.subs_left == 0:
            raise ValueError("no substitutions left")
        # Only the half, score, manpower, fatigue and action affect the merged
        # distribution: 1,080 keys rather than 51,030 legal state/action pairs.
        key = (state.t >= N_STEPS // 2, state.score_diff, state.man_adv, state.fatigue, action)
        try:
            transitions = self._outcome_cache[key]
        except KeyError:
            transitions = self._distribution(state, action)
            self._outcome_cache[key] = transitions
        t, subs = state.t + 1, state.subs_left - substituted
        return [(State(t, score, subs, man, fatigue), p) for score, man, fatigue, p in transitions]

    def _distribution(
        self, state: State, action: Action
    ) -> tuple[tuple[int, int, Fatigue, float], ...]:
        """Cache plain tuples; materialize time and substitution counts per call."""
        us, them = (-math.expm1(-rate) for rate in self.goal_rates(state, action))
        goals = (
            (0, (1 - us) * (1 - them) + us * them),
            (1, us * (1 - them)),
            (-1, (1 - us) * them),
        )
        fatigues = self.fatigue_probabilities[
            int(state.fatigue), int(state.t >= N_STEPS // 2), int(action.sub is not SubType.NONE)
        ]
        merged: dict[tuple[int, int, Fatigue], float] = {}
        for diff, pg in goals:
            for f, pf in enumerate(fatigues):
                if pf == 0:
                    continue
                for red, pr in zip((0, -1, 1), self.red_probabilities, strict=True):
                    probability = float(pg * pf * pr)
                    if probability == 0:
                        continue
                    nxt = (
                        clip_score_diff(state.score_diff + diff),
                        max(-1, min(1, state.man_adv + red)),
                        Fatigue(f),
                    )
                    merged[nxt] = merged.get(nxt, 0.0) + probability
        return tuple((*nxt, probability) for nxt, probability in merged.items())

    def save(self, path: str | Path) -> None:
        """Persist versioned, self-describing JSON without any raw observations."""
        payload = {
            "schema_version": 1,
            "feature_names": list(FEATURE_NAMES),
            "coef_for": self.coef_for.tolist(),
            "coef_against": self.coef_against.tolist(),
            "fatigue_probabilities": self.fatigue_probabilities.tolist(),
            "red_probabilities": self.red_probabilities.tolist(),
            "metadata": self.metadata,
        }
        write_json(path, payload)

    @classmethod
    def load(cls, path: str | Path = DEFAULT_PARAMS) -> DataTransitionModel:
        """Load committed coefficients offline, rejecting incompatible schemas."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema_version") != 1 or payload.get("feature_names") != list(
            FEATURE_NAMES
        ):
            raise ValueError("unsupported parameter schema or feature order")
        return cls(
            payload["coef_for"],
            payload["coef_against"],
            payload["fatigue_probabilities"],
            payload["red_probabilities"],
            metadata=payload.get("metadata"),
        )
