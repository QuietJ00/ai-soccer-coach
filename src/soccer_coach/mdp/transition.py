"""Transition model interface T(s, a, s').

Implementations:
- ToyTransitionModel (hand-set goal rates)         -> owner: claude (mdp/)
- data-estimated model (Poisson regression on xG)  -> owner: codex (data/)
Both must satisfy this Protocol.
"""

from __future__ import annotations

from typing import Protocol

from soccer_coach.mdp.spaces import Action, State


class TransitionModel(Protocol):
    def outcomes(self, state: State, action: Action) -> list[tuple[State, float]]:
        """Return [(next_state, probability), ...] for a non-terminal state.

        Probabilities must sum to 1. Time always advances: next_state.t == state.t + 1.
        """
        ...
