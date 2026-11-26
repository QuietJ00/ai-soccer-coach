"""Finite-horizon value iteration (backward induction) and fixed-policy evaluation.

The match ends after N_STEPS, so with gamma = 1 the lecture's V_k(s) ("optimal value with k
steps left") is exact: start from the terminal rewards at full time and sweep t backwards once.
"""

from __future__ import annotations

import functools
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from soccer_coach.mdp.policy import PolicyLike, policy_fn
from soccer_coach.mdp.reward import RewardScheme, step_reward, terminal_reward
from soccer_coach.mdp.spaces import (
    MAN_ADV_VALUES,
    MAX_SUBS,
    N_STEPS,
    SCORE_DIFF_MAX,
    SCORE_DIFF_MIN,
    Action,
    Fatigue,
    Policy,
    Stance,
    State,
    SubType,
    Values,
    all_states,
    legal_actions,
)
from soccer_coach.mdp.toy_model import ToyTransitionModel
from soccer_coach.mdp.transition import TransitionModel

__all__ = [
    "CompiledModel",
    "PolicyLike",
    "action_preference",
    "compile_model",
    "evaluate_policy",
    "q_value",
    "solve",
]

N_ACTIONS_MAX = len(Stance) * len(SubType)  # legal actions of a state, at most
_EPS = 1e-12


def q_value(
    model: TransitionModel, values: Values, state: State, action: Action, sub_cost: float = 0.0
) -> float:
    """Q(s, a) = R(a) + sum_s' T(s, a, s') V(s') (one-step look-ahead, gamma = 1)."""
    future = sum(p * values[nxt] for nxt, p in model.outcomes(state, action))
    return step_reward(action, sub_cost) + future


def solve(
    model: TransitionModel, scheme: RewardScheme, sub_cost: float = 0.0
) -> tuple[Values, Policy]:
    """Optimal values V*(s) and policy pi*(s) for every state.

    Ties are broken towards "do nothing special": BALANCED stance, no substitution.
    """
    c = compile_model(model)
    v = c.terminal_values(scheme)
    best_a = np.empty(len(c.states), dtype=np.int64)
    for t in reversed(range(N_STEPS)):
        layer = c.layers[t]
        q = layer.q_matrix(v, sub_cost)
        # sequential scan in preference order, exactly like `if q > best_q + EPS`
        best_q, best_k = q[:, 0].copy(), np.zeros(len(q), dtype=np.int64)
        for k in range(1, q.shape[1]):
            better = q[:, k] > best_q + _EPS
            best_q = np.where(better, q[:, k], best_q)
            best_k = np.where(better, k, best_k)
        v[layer.states] = best_q
        best_a[layer.states] = layer.slot_action[np.arange(len(q)), best_k]
    values = c.to_values(v)
    policy = {c.states[i]: c.actions[best_a[i]] for t in range(N_STEPS) for i in c.layers[t].states}
    return values, policy


def evaluate_policy(
    model: TransitionModel, policy: PolicyLike, scheme: RewardScheme, sub_cost: float = 0.0
) -> Values:
    """V^pi(s): expected reward when following a fixed policy (lecture: policy evaluation)."""
    act = policy_fn(policy)
    c = compile_model(model)
    v = c.terminal_values(scheme)
    for t in reversed(range(N_STEPS)):
        layer = c.layers[t]
        chosen = np.empty(len(layer.states), dtype=np.int64)
        odd: dict[int, Action] = {}  # actions the compiled table does not hold (illegal ones)
        for row, i in enumerate(layer.states):  # same call order as before for stateful policies
            a = act(c.states[i])
            k = c.slot_maps[bool(layer.row_subs[row])].get(a)
            if k is None:
                odd[row] = a
                k = 0
            chosen[row] = k
        q = layer.q_matrix(v, sub_cost)[np.arange(len(chosen)), chosen]
        if odd:
            values = c.to_values(v)
            for row, a in odd.items():  # the model decides (usually: raises)
                q[row] = q_value(model, values, c.states[layer.states[row]], a, sub_cost)
        v[layer.states] = q
    return c.to_values(v)


# --------------------------------------------------------------------------------------
# Vectorised backend: every (state, legal action) -> outcomes is enumerated once into numpy
# arrays, then each backward-induction step is a few array operations. The future value of
# a pair is summed in the model's outcome order the way CPython's sum() would in `q_value`:
# compensated (Neumaier) for Python floats, plain left-to-right addition for other numbers
# (e.g. numpy floats), so values and tie-breaks are bit-identical to the plain loop.


@dataclass(frozen=True)
class _Layer:
    states: np.ndarray  # state indices (all_states order) at this t
    pair_row: np.ndarray  # per (state, action) pair: row in `states`
    pair_slot: np.ndarray  # ... its rank in the preference order of that state's actions
    pair_sub: np.ndarray  # ... whether it spends a substitution
    out_next: np.ndarray  # (pairs, max outcomes): next state index, 0 for padding
    out_prob: np.ndarray  # (pairs, max outcomes): probability, 0.0 for padding
    compensated: np.ndarray  # per pair: True if all its probabilities are Python floats
    mixed: dict[int, list[tuple[int, float]]]  # pairs mixing number types: summed in Python
    slot_action: np.ndarray  # (rows, slots): action index, -1 where there is none
    row_subs: np.ndarray  # per row: whether that state has substitutions left

    def q_matrix(self, v: np.ndarray, sub_cost: float) -> np.ndarray:
        """Q per (row, slot); -inf for slots without an action."""
        x = self.out_prob * v[self.out_next]
        future = np.where(self.compensated, _float_sum(x), _plain_sum(x))
        for j, outs in self.mixed.items():  # rare: let sum() pick its path item by item
            future[j] = sum(p * float(v[n]) for n, p in outs)
        q_pair = np.where(self.pair_sub, -sub_cost, 0.0) + future
        q = np.full(self.slot_action.shape, -np.inf)
        q[self.pair_row, self.pair_slot] = q_pair
        return q


class CompiledModel:
    """A TransitionModel with every outcome enumerated once (the wrapped model must not
    change afterwards). solve/evaluate_policy compile on each call; pass a CompiledModel
    to share that work between many calls on the same model."""

    def __init__(self, model: TransitionModel) -> None:
        self.model = model
        self.states: tuple[State, ...] = _all_states()
        self.index = {s: i for i, s in enumerate(self.states)}
        self.actions: list[Action] = []
        action_id: dict[Action, int] = {}
        by_t = _state_indices_by_time()
        self.layers: list[_Layer] = []
        index = _state_index
        # legal actions in preference order only depend on whether subs are left
        ordered: dict[bool, list[Action]] = {}
        self.slot_maps: dict[bool, dict[Action, int]] = {}
        for t in range(N_STEPS):
            rows = by_t[t]
            pair_row, pair_slot, pair_sub, counts = [], [], [], []
            next_flat: list[int] = []
            prob_flat: list[float] = []
            compensated: list[bool] = []
            mixed: dict[int, list[tuple[int, float]]] = {}
            slot_action = np.full((len(rows), N_ACTIONS_MAX), -1, dtype=np.int64)
            row_subs = np.zeros(len(rows), dtype=bool)
            for row, i in enumerate(rows):
                s = self.states[i]
                key = s.subs_left > 0
                row_subs[row] = key
                if key not in ordered:
                    ordered[key] = sorted(legal_actions(s), key=action_preference)
                    self.slot_maps[key] = {a: k for k, a in enumerate(ordered[key])}
                for k, a in enumerate(ordered[key]):
                    nexts, probs = zip(*model.outcomes(s, a), strict=True)
                    pair_row.append(row)
                    pair_slot.append(k)
                    pair_sub.append(a.sub is not SubType.NONE)
                    counts.append(len(nexts))
                    next_flat.extend(map(index, nexts))
                    prob_flat.extend(probs)
                    kinds = set(map(type, probs))
                    compensated.append(kinds == {float})
                    if float in kinds and len(kinds) > 1:
                        mixed[len(pair_row) - 1] = list(zip(map(index, nexts), probs, strict=True))
                    slot_action[row, k] = action_id.setdefault(a, len(action_id))
            n = np.asarray(counts)
            start = np.repeat(np.cumsum(n) - n, n)
            pos = np.arange(len(next_flat)) - start
            owner = np.repeat(np.arange(len(n)), n)
            nxt_pad = np.zeros((len(n), n.max()), dtype=np.int64)
            prob_pad = np.zeros((len(n), n.max()))
            nxt_pad[owner, pos] = next_flat
            prob_pad[owner, pos] = prob_flat
            self.layers.append(
                _Layer(
                    np.asarray(rows),
                    np.asarray(pair_row),
                    np.asarray(pair_slot),
                    np.asarray(pair_sub),
                    nxt_pad,
                    prob_pad,
                    np.asarray(compensated),
                    mixed,
                    slot_action,
                    row_subs,
                )
            )
        self.actions = sorted(action_id, key=action_id.__getitem__)

    def outcomes(self, state: State, action: Action) -> list[tuple[State, float]]:
        return self.model.outcomes(state, action)

    def terminal_values(self, scheme: RewardScheme) -> np.ndarray:
        v = np.zeros(len(self.states))
        for i in _state_indices_by_time()[N_STEPS]:
            v[i] = terminal_reward(self.states[i].score_diff, scheme)
        return v

    def to_values(self, v: np.ndarray) -> Values:
        return dict(zip(self.states, v.tolist(), strict=True))


def _float_sum(x: np.ndarray) -> np.ndarray:
    """Row sums of x, each exactly as CPython's sum() adds a list of floats (Neumaier).

    Trailing zero padding does not change a sum."""
    f = np.zeros(len(x))
    c = np.zeros(len(x))
    for j in range(x.shape[1]):
        xj = x[:, j]
        t = f + xj
        c += np.where(np.abs(f) >= np.abs(xj), (f - t) + xj, (xj - t) + f)
        f = t
    return np.where((c != 0) & np.isfinite(c), f + c, f)


def _plain_sum(x: np.ndarray) -> np.ndarray:
    """Row sums of x added left to right (sum() of non-float numbers, e.g. numpy floats)."""
    f = np.zeros(len(x))
    for j in range(x.shape[1]):
        f = f + x[:, j]
    return f


def compile_model(model: TransitionModel) -> CompiledModel:
    """The model's enumerated outcomes. Toy models are shared by their (frozen) parameters,
    so the many `solve(ToyTransitionModel(), ...)` calls compile once; wrap any other model
    in a CompiledModel yourself to reuse it across calls."""
    if isinstance(model, CompiledModel):
        return model
    if type(model) is ToyTransitionModel:
        return _compiled_toy(repr(model.params), model)
    return CompiledModel(model)


_TOY_CACHE: dict[str, CompiledModel] = {}
_TOY_CACHE_SIZE = 4  # ~15 MB each


def _compiled_toy(key: str, model: ToyTransitionModel) -> CompiledModel:
    hit = _TOY_CACHE.pop(key, None)
    if hit is None:
        hit = CompiledModel(model)
        while len(_TOY_CACHE) >= _TOY_CACHE_SIZE:
            _TOY_CACHE.pop(next(iter(_TOY_CACHE)))
    _TOY_CACHE[key] = hit  # most recently used last
    return hit


def _state_index(s: State) -> int:
    """Position of s in all_states() (t, score_diff, subs_left, man_adv, fatigue order)."""
    return (
        ((s.t * _N_DIFF + s.score_diff - SCORE_DIFF_MIN) * _N_SUBS + s.subs_left) * _N_MAN
        + s.man_adv
        - MAN_ADV_VALUES[0]
    ) * _N_FATIGUE + s.fatigue


_N_DIFF = SCORE_DIFF_MAX - SCORE_DIFF_MIN + 1
_N_SUBS = MAX_SUBS + 1
_N_MAN = len(MAN_ADV_VALUES)
_N_FATIGUE = len(Fatigue)


@functools.cache
def _all_states() -> tuple[State, ...]:
    return tuple(all_states())


@functools.cache
def _state_indices_by_time() -> tuple[tuple[int, ...], ...]:
    by_t: dict[int, list[int]] = defaultdict(list)
    for i, s in enumerate(_all_states()):
        by_t[s.t].append(i)
    return tuple(tuple(by_t[t]) for t in range(N_STEPS + 1))


def action_preference(a: Action) -> tuple:
    """Tie-break order: BALANCED first, then no substitution (the "do nothing special" action)."""
    return (a.stance is not Stance.BALANCED, a.sub is not SubType.NONE, a.stance, a.sub)
