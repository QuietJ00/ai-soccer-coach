"""State / Action spaces of the AI soccer coach MDP.

THIS FILE IS A SHARED CONTRACT between all agents (Claude, Codex, Antigravity).
Change it only in a dedicated PR and record the change in docs/DECISIONS.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from itertools import product

STEP_MINUTES = 5
N_STEPS = 90 // STEP_MINUTES  # 18 decision steps; t == N_STEPS is full time (terminal)
SCORE_DIFF_MIN, SCORE_DIFF_MAX = -2, 2
MAX_SUBS = 5
MAN_ADV_VALUES = (-1, 0, 1)  # red-card situation: -1 = we are a player down


class Stance(IntEnum):
    DEFENSIVE = 0
    BALANCED = 1
    ATTACKING = 2


class SubType(IntEnum):
    NONE = 0
    LIKE_FOR_LIKE = 1  # fresh legs, same position
    ATTACKING = 2  # e.g. DF out, FW in
    DEFENSIVE = 3  # e.g. FW out, DF in


class Fatigue(IntEnum):
    LOW = 0
    MID = 1
    HIGH = 2


@dataclass(frozen=True, order=True)
class State:
    t: int  # 0..N_STEPS
    score_diff: int  # ours - theirs, clipped to [SCORE_DIFF_MIN, SCORE_DIFF_MAX]
    subs_left: int  # 0..MAX_SUBS
    man_adv: int  # one of MAN_ADV_VALUES
    fatigue: Fatigue

    @property
    def is_terminal(self) -> bool:
        return self.t >= N_STEPS


@dataclass(frozen=True, order=True)
class Action:
    stance: Stance
    sub: SubType


# Solver output formats (used by sim/ and viz/):
Policy = dict[State, Action]
Values = dict[State, float]


def clip_score_diff(diff: int) -> int:
    return max(SCORE_DIFF_MIN, min(SCORE_DIFF_MAX, diff))


def initial_state() -> State:
    return State(t=0, score_diff=0, subs_left=MAX_SUBS, man_adv=0, fatigue=Fatigue.LOW)


def all_states() -> list[State]:
    return [
        State(t, d, k, m, f)
        for t, d, k, m, f in product(
            range(N_STEPS + 1),
            range(SCORE_DIFF_MIN, SCORE_DIFF_MAX + 1),
            range(MAX_SUBS + 1),
            MAN_ADV_VALUES,
            Fatigue,
        )
    ]


def legal_actions(state: State) -> list[Action]:
    if state.is_terminal:
        return []
    subs = list(SubType) if state.subs_left > 0 else [SubType.NONE]
    return [Action(stance, sub) for stance in Stance for sub in subs]
