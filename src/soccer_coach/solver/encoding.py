"""Shared state/action indexing, feature encoding, and learning curve types."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from soccer_coach.mdp.spaces import (
    MAX_SUBS,
    N_STEPS,
    SCORE_DIFF_MIN,
    Action,
    Fatigue,
    Stance,
    State,
    SubType,
    all_states,
    legal_actions,
)

ACTIONS: tuple[Action, ...] = tuple(Action(st, sb) for st in Stance for sb in SubType)
ACTION_INDEX: dict[Action, int] = {a: i for i, a in enumerate(ACTIONS)}
N_ACTIONS = len(ACTIONS)
N_FEATURES = 14

Transition = tuple[State, Action, float, State]


def encode(s: State) -> np.ndarray:
    """State -> network input: time, one-hot score diff / man advantage / fatigue, subs."""
    x = np.zeros(N_FEATURES)
    x[0] = s.t / N_STEPS
    x[1 + s.score_diff - SCORE_DIFF_MIN] = 1.0
    x[6] = s.subs_left / MAX_SUBS
    x[7] = float(s.subs_left == 0)
    x[8 + s.man_adv + 1] = 1.0
    x[11 + s.fatigue] = 1.0
    return x


@dataclass(frozen=True)
class StateTable:
    """Every state, its encoding and its legal-action mask, indexed once."""

    states: tuple[State, ...]
    index: dict[State, int]
    x: np.ndarray
    legal: np.ndarray  # bool (n_states, N_ACTIONS)

    @classmethod
    def build(cls) -> StateTable:
        states = tuple(all_states())
        legal = np.zeros((len(states), N_ACTIONS), dtype=bool)
        for i, s in enumerate(states):
            for a in legal_actions(s):
                legal[i, ACTION_INDEX[a]] = True
        x = np.stack([encode(s) for s in states])
        return cls(states, {s: i for i, s in enumerate(states)}, x, legal)


TABLE = StateTable.build()


@dataclass
class CurvePoint:
    episodes: int
    epsilon: float
    value: float  # exact V^pi(kickoff) of the greedy policy under the true model
    agreement: float  # share of states where the greedy action equals pi*
    loss: float


def random_start(rng: random.Random) -> State:
    t = rng.randrange(N_STEPS)
    return State(
        t=t,
        score_diff=rng.choice((-2, -1, -1, 0, 0, 0, 1, 1, 2)),
        subs_left=rng.randint(0, MAX_SUBS),
        man_adv=rng.choice((-1, 0, 0, 0, 0, 0, 0, 0, 1)),
        fatigue=Fatigue(min(2, rng.randint(0, 1) + t * 2 // N_STEPS)),
    )
