"""Model-based learning: a neural network learns what happens next from played matches.

Lecture: model-based learning = estimate T(s, a, s') from experience, then solve the MDP
with the estimate. Here the estimate is a neural network that reads (state, action) and
predicts three things about the next 5 minutes:

- score difference change   -1 / 0 / +1   (clipped like the state)
- man advantage change      -1 / 0 / +1
- next fatigue level        LOW / MID / HIGH

The heads are treated as independent and multiplied into a TransitionModel, which value
iteration then solves exactly. Each 5-minute step is one labelled example, so this needs
far fewer matches than learning Q-values from final results (see `dqn.py`).
The reward is known by design (it is our objective), only the dynamics are learned.
"""

from __future__ import annotations

import functools
import random
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from soccer_coach.mdp.reward import RewardScheme, terminal_reward
from soccer_coach.mdp.spaces import (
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
    clip_score_diff,
    initial_state,
)
from soccer_coach.mdp.toy_model import ToyTransitionModel
from soccer_coach.mdp.transition import TransitionModel
from soccer_coach.sim.history import Trajectory, to_transitions
from soccer_coach.sim.simulate import sample_next
from soccer_coach.solver.dqn import (
    ACTION_INDEX,
    ACTIONS,
    N_ACTIONS,
    N_FEATURES,
    TABLE,
    CurvePoint,
    Transition,
    random_start,
)
from soccer_coach.solver.nn import MLP, Adam
from soccer_coach.solver.value_iteration import action_preference, evaluate_policy

# Domain assumption: how many substitutions are left limits what the coach may do, but
# does not change what happens on the pitch in the next 5 minutes. Leaving those two
# features out pools the data of all subs_left values (six times more data per situation)
# and stops the planner from exploiting noise in rarely seen cells.
STATE_FEATURES = [i for i in range(N_FEATURES) if i not in (6, 7)]
# A decision goes in as stance (3) + substitution type (4), not as one of 12 labels, so
# what is learned about "attacking" is shared between "attacking" and "attacking + sub".
N_DECISION = len(Stance) + len(SubType)
N_IN = len(STATE_FEATURES) + N_DECISION
_STANCE_COL = np.array([int(a.stance) for a in ACTIONS])
_SUB_COL = np.array([len(Stance) + int(a.sub) for a in ACTIONS])
HEADS = 3  # score change, man-advantage change, next fatigue; 3 classes each
DELTAS = (-1, 0, 1)


@functools.cache
def _distinct_inputs() -> tuple[np.ndarray, np.ndarray]:
    """States that look the same to the network (they differ only in subs_left).

    Returns (one state index per distinct encoding, distinct-encoding index per state).
    """
    _, first, inverse = np.unique(
        TABLE.x[:, STATE_FEATURES], axis=0, return_index=True, return_inverse=True
    )
    return first, inverse.ravel()


def predict_all(net: MLP, offset: np.ndarray | None = None) -> np.ndarray:
    """Head probabilities for every (state, action), shape (n_states, N_ACTIONS, HEADS, 3).

    The network runs once per distinct input (855 x 12 instead of 5130 x 12): subs_left is
    not an input, so the other rows are copies. `offset` (n_states, N_ACTIONS, HEADS * 3)
    is added to the logits, e.g. a prior's log-probabilities.
    """
    first, inverse = _distinct_inputs()
    s_idx = np.repeat(first, N_ACTIONS)
    a_idx = np.tile(np.arange(N_ACTIONS), len(first))
    logits = net.predict(encode_pairs(s_idx, a_idx)).reshape(len(first), N_ACTIONS, HEADS * 3)
    logits = logits[inverse]
    if offset is not None:
        logits = logits + offset
    probs = softmax_heads(logits.reshape(-1, HEADS * 3))
    return probs.reshape(len(TABLE.states), N_ACTIONS, HEADS, 3)


def encode_pairs(s_idx: np.ndarray, a_idx: np.ndarray) -> np.ndarray:
    n_state = len(STATE_FEATURES)
    x = np.zeros((len(s_idx), N_IN))
    x[:, :n_state] = TABLE.x[s_idx][:, STATE_FEATURES]
    rows = np.arange(len(s_idx))
    x[rows, n_state + _STANCE_COL[a_idx]] = 1.0
    x[rows, n_state + _SUB_COL[a_idx]] = 1.0
    return x


def labels(s: State, s2: State) -> tuple[int, int, int]:
    return s2.score_diff - s.score_diff + 1, s2.man_adv - s.man_adv + 1, int(s2.fatigue)


def softmax_heads(logits: np.ndarray) -> np.ndarray:
    """(n, 9) logits -> (n, 3, 3) probabilities, one softmax per head."""
    z = logits.reshape(len(logits), HEADS, 3)
    z = np.exp(z - z.max(axis=2, keepdims=True))
    return z / z.sum(axis=2, keepdims=True)


class NeuralTransitionModel:
    """Implements `soccer_coach.mdp.transition.TransitionModel` with a learned network."""

    def __init__(self, net: MLP, prior: np.ndarray | None = None) -> None:
        """`prior` (log head probabilities, see `prior_logits`): the network then only
        learns a correction to it, logits = log prior + net(x)."""
        if net.W[0].shape[0] != N_IN:
            raise ValueError("saved model uses an older input layout: train it again")
        self.net = net
        self.prior = prior
        self._probs = predict_all(net, prior)

    def head_probabilities(self, state: State, action: Action) -> np.ndarray:
        return self._probs[TABLE.index[state], ACTION_INDEX[action]]

    def outcomes(self, state: State, action: Action) -> list[tuple[State, float]]:
        if state.is_terminal:
            raise ValueError("no transitions from a terminal state")
        if action.sub is not SubType.NONE and state.subs_left == 0:
            raise ValueError("no substitutions left")
        p_score, p_man, p_fatigue = self.head_probabilities(state, action)
        subs_left = state.subs_left - (action.sub is not SubType.NONE)
        merged: dict[State, float] = defaultdict(float)
        for ds, ps in zip(DELTAS, p_score, strict=True):
            for dm, pm in zip(DELTAS, p_man, strict=True):
                for fatigue, pf in zip(Fatigue, p_fatigue, strict=True):
                    nxt = State(
                        t=state.t + 1,
                        score_diff=clip_score_diff(state.score_diff + ds),
                        subs_left=subs_left,
                        man_adv=max(-1, min(1, state.man_adv + dm)),
                        fatigue=fatigue,
                    )
                    merged[nxt] += ps * pm * pf
        return list(merged.items())


def fit_model(
    transitions: Sequence[Transition],
    *,
    hidden: Sequence[int] = (64,),
    steps: int = 6000,
    batch: int = 1024,
    lr: float = 3e-3,
    lr_end: float = 1e-4,
    seed: int = 0,
    net: MLP | None = None,
    prior: np.ndarray | None = None,
    prior_strength: float = 0.0,
) -> tuple[NeuralTransitionModel, float]:
    """Fit the network by cross-entropy on (s, a) -> s'. Returns the model and final loss.

    The learning rate decays to `lr_end`: the planner reacts to probability errors of a
    few tenths of a percent, so the last weights must not jitter.

    With `prior` the network learns a correction on top of the prior's log-probabilities
    (`NeuralTransitionModel(net, prior)`), and an L2 penalty `prior_strength / len(data)`
    pulls that correction towards zero: like a Bayesian prior worth `prior_strength`
    examples, it dominates while there are few matches and fades as experience grows.
    """
    if len(transitions) == 0:
        raise ValueError("fit_model needs at least one transition")
    rng = np.random.default_rng(seed)
    s_idx = np.array([TABLE.index[s] for s, _, _, _ in transitions])
    a_idx = np.array([ACTION_INDEX[a] for _, a, _, _ in transitions])
    y = np.array([labels(s, s2) for s, _, _, s2 in transitions])
    x = encode_pairs(s_idx, a_idx)
    offset = None if prior is None else prior[s_idx, a_idx]
    net = net or (
        correction_net(hidden, seed) if prior is not None else MLP(N_IN, hidden, HEADS * 3, seed)
    )
    decay = prior_strength / len(transitions)
    opt = Adam(net, lr)
    losses = []
    for step in range(steps):
        opt.lr = lr * (lr_end / lr) ** (step / max(1, steps - 1))  # exponential decay
        k = rng.integers(0, len(x), batch)
        logits, acts = net.forward(x[k])
        if offset is not None:
            logits = logits + offset[k]
        p = softmax_heads(logits)
        target = np.zeros_like(p)
        for h in range(HEADS):
            target[np.arange(batch), h, y[k, h]] = 1.0
        losses.append(-np.mean(np.sum(np.log(p + 1e-12) * target, axis=(1, 2))))
        d_out = ((p - target) / batch).reshape(batch, HEADS * 3)
        g_w, g_b = net.backward(acts, d_out)
        if decay:
            g_w = [g + decay * w for g, w in zip(g_w, net.W, strict=True)]
        opt.step(net, g_w, g_b)
    return NeuralTransitionModel(net, prior), float(np.mean(losses[-200:]))


def correction_net(hidden: Sequence[int] = (32,), seed: int = 0) -> MLP:
    """A network whose output is exactly 0: on top of a prior it starts as the prior."""
    net = MLP(N_IN, hidden, HEADS * 3, seed)
    net.W[-1][:] = 0.0
    net.b[-1][:] = 0.0
    return net


def prior_logits(model: TransitionModel) -> np.ndarray:
    """A transition model as prior knowledge: log head probabilities per (state, action),
    shape (n_states, N_ACTIONS, HEADS * 3), in the learned model's label convention
    (clipped score / man-advantage changes, see `labels`)."""
    probs = toy_probs(model) if isinstance(model, ToyTransitionModel) else _head_probs(model)
    probs = _clip_changes(probs)
    return np.log(np.clip(probs, 1e-9, 1.0)).reshape(len(TABLE.states), N_ACTIONS, HEADS * 3)


def _clip_changes(probs: np.ndarray) -> np.ndarray:
    """At the edge of the score / man-advantage range a further change is not observed
    (the state is clipped): move that probability mass to "no change", like `labels`."""
    out = probs.copy()
    for head, attr, lo, hi in (
        (0, "score_diff", SCORE_DIFF_MIN, SCORE_DIFF_MAX),
        (1, "man_adv", -1, 1),
    ):
        values = np.array([getattr(st, attr) for st in TABLE.states])
        for edge, cls in ((hi, 2), (lo, 0)):
            rows = values == edge
            out[rows, :, head, 1] += out[rows, :, head, cls]
            out[rows, :, head, cls] = 0.0
    return out


def _head_probs(model: TransitionModel) -> np.ndarray:
    """Head marginals of any TransitionModel from its outcomes(), (n_states, A, HEADS, 3).

    Illegal (state, action) pairs (a substitution with none left) and terminal states get
    the probabilities of the same situation with substitutions left: the network does not
    see subs_left either."""
    out = np.full((len(TABLE.states), N_ACTIONS, HEADS, 3), 1 / 3)
    done: dict[tuple, np.ndarray] = {}
    for i, st in enumerate(TABLE.states):
        key = (st.t, st.score_diff, st.man_adv, st.fatigue)
        if st.is_terminal:
            continue
        if key not in done:
            probe = State(st.t, st.score_diff, MAX_SUBS, st.man_adv, st.fatigue)
            rows = np.zeros((N_ACTIONS, HEADS, 3))
            for k, a in enumerate(ACTIONS):
                for nxt, p in model.outcomes(probe, a):
                    for h, c in enumerate(labels(probe, nxt)):
                        rows[k, h, c] += p
            done[key] = rows
        out[i] = done[key]
    return out


def play_matches(
    env: TransitionModel,
    policy: Policy | None,
    n: int,
    rng: random.Random,
    *,
    epsilon: float = 0.2,
    explore_starts: float = 0.5,
) -> list[Trajectory]:
    """Play n matches with an epsilon-greedy coach (random coach if policy is None)."""
    matches: list[Trajectory] = []
    for _ in range(n):
        s = random_start(rng) if rng.random() < explore_starts else initial_state()
        traj: Trajectory = []
        while not s.is_terminal:
            legal = np.flatnonzero(TABLE.legal[TABLE.index[s]])
            explore = policy is None or rng.random() < epsilon
            a = ACTIONS[rng.choice(legal)] if explore else policy[s]
            traj.append((s, a))
            s = sample_next(env.outcomes(s, a), rng)
        traj.append((s, None))
        matches.append(traj)
    return matches


@dataclass
class ModelBasedConfig:
    rounds: int = 8
    matches_per_round: int = 500
    epsilon: float = 0.2
    explore_starts: float = 0.5
    hidden: tuple[int, ...] = (64,)
    fit_steps: int = 6000
    sub_cost: float = 0.02
    seed: int = 0


@dataclass
class ModelBasedResult:
    model: NeuralTransitionModel
    policy: Policy
    curve: list[CurvePoint]
    matches: list[Trajectory]  # the matches played in this run (to record as history)


def train_model_based(
    env: TransitionModel,
    scheme: RewardScheme,
    cfg: ModelBasedConfig | None = None,
    *,
    history: Iterable[Transition] = (),
    net: MLP | None = None,
    optimal: Policy | None = None,
    on_eval: Callable[[CurvePoint], None] | None = None,
) -> ModelBasedResult:
    """Each round: play matches with the current coach, refit the model on every match
    so far (plus `history`), re-plan with value iteration. `env` is only the opponent we
    play against; the coach sees nothing but the match outcomes. With `net` (an earlier
    run) the first round is already played by that coach."""
    cfg = cfg or ModelBasedConfig()
    rng = random.Random(cfg.seed)
    data = list(history)
    policy: Policy | None = None
    if net is not None:
        policy = plan_policy(NeuralTransitionModel(net), scheme, cfg.sub_cost)
    curve: list[CurvePoint] = []
    played: list[Trajectory] = []
    model = None
    for r in range(cfg.rounds):
        new = play_matches(
            env,
            policy,
            cfg.matches_per_round,
            rng,
            epsilon=cfg.epsilon,
            explore_starts=cfg.explore_starts,
        )
        played += new
        data += to_transitions(new, scheme, cfg.sub_cost)
        model, loss = fit_model(
            data, hidden=cfg.hidden, steps=cfg.fit_steps, seed=cfg.seed + r, net=net
        )
        net = model.net
        policy = plan_policy(model, scheme, cfg.sub_cost)
        if isinstance(env, ToyTransitionModel):  # exact, vectorised
            p_idx = policy_index(policy)
            value = kickoff_value(plan_tensor(toy_probs(env), scheme, cfg.sub_cost, p_idx), p_idx)
        else:
            value = evaluate_policy(env, policy, scheme, cfg.sub_cost)[initial_state()]
        agree = float("nan")
        if optimal is not None:
            agree = sum(policy[s] == a for s, a in optimal.items()) / len(optimal)
        point = CurvePoint((r + 1) * cfg.matches_per_round, cfg.epsilon, value, agree, loss)
        curve.append(point)
        if on_eval:
            on_eval(point)
    assert model is not None and policy is not None
    return ModelBasedResult(model, policy, curve, played)


# --------------------------------------------------------------------------------------
# Fast planning on the learned model: the same backward induction as
# `value_iteration.solve`, vectorised over the state grid with numpy (~50x faster), so a
# coach can re-plan after every single match.

_DIFFS = np.arange(SCORE_DIFF_MIN, SCORE_DIFF_MAX + 1)
_GRID = (len(_DIFFS), MAX_SUBS + 1, 3, len(Fatigue))  # score diff, subs left, man adv, fatigue


def q_tensor(model: NeuralTransitionModel, scheme: RewardScheme, sub_cost: float) -> np.ndarray:
    """Q[t, diff, subs, man, fatigue, action] for t < N_STEPS (-inf for illegal actions)."""
    return plan_tensor(model._probs, scheme, sub_cost)


def plan_tensor(
    probs: np.ndarray,
    scheme: RewardScheme,
    sub_cost: float,
    policy: np.ndarray | None = None,
) -> np.ndarray:
    """Backward induction on head probabilities (n_states, N_ACTIONS, HEADS, 3).

    Without `policy`: optimal Q (value iteration). With `policy` (action index per grid
    cell, shape (N_STEPS, *grid)): Q of following that policy (policy evaluation).
    """
    nd, ns, nm, nf = _GRID
    idx = _grid_index()
    sub_used = np.array([a.sub is not SubType.NONE for a in ACTIONS])
    reward = np.where(sub_used, -sub_cost, 0.0)
    d2 = np.clip(np.arange(nd)[:, None] + np.array(DELTAS)[None, :], 0, nd - 1)  # (nd, 3)
    m2 = np.clip(np.arange(nm)[:, None] + np.array(DELTAS)[None, :], 0, nm - 1)  # (nm, 3)
    s2 = np.arange(ns)[:, None] - sub_used[None, :]  # (ns, A); -1 = illegal
    legal = s2 >= 0
    s2 = np.maximum(s2, 0)

    terminal = np.array([terminal_reward(int(d), scheme) for d in _DIFFS])
    v_next = np.broadcast_to(terminal[:, None, None, None], _GRID).copy()
    q = np.empty((N_STEPS, *_GRID, N_ACTIONS))
    for t in reversed(range(N_STEPS)):
        # g[d, sb, m, a, ds, dm, f'] = V_{t+1}(clip(d+ds), sb', clip(m+dm), f')
        g = v_next[
            d2[:, None, None, None, :, None, None],
            s2[None, :, None, :, None, None, None],
            m2[None, None, :, None, None, :, None],
            np.arange(nf)[None, None, None, None, None, None, :],
        ]
        p = probs[idx[t]]  # (nd, ns, nm, nf, A, HEADS, 3)
        exp = np.einsum(
            "dsmfai,dsmfaj,dsmfak,dsmaijk->dsmfa",
            p[..., 0, :],
            p[..., 1, :],
            p[..., 2, :],
            g,
            optimize=True,
        )
        q[t] = np.where(legal[None, :, None, None, :], exp + reward, -np.inf)
        if policy is None:
            v_next = q[t].max(axis=-1)
        else:
            v_next = np.take_along_axis(q[t], policy[t][..., None], axis=-1)[..., 0]
    return q


_TIE_EPS = 1e-12  # same tolerance as value_iteration
# action indices in value_iteration's tie-break order (BALANCED / no substitution first)
_PREFERRED = np.array(sorted(range(N_ACTIONS), key=lambda k: action_preference(ACTIONS[k])))


def greedy_index(q: np.ndarray) -> np.ndarray:
    """Best action index per grid cell (the policy of a Q tensor).

    Actions within 1e-12 of the best are ties, broken like `value_iteration.solve`:
    towards BALANCED stance and no substitution. A raw argmax would pick ACTIONS[0]
    (DEFENSIVE / no sub) whenever Q values are equal, e.g. for an untrained coach.
    """
    ordered = q[..., _PREFERRED]
    best = ordered.max(axis=-1, keepdims=True)
    return _PREFERRED[np.argmax(ordered >= best - _TIE_EPS, axis=-1)]


def kickoff_value(q: np.ndarray, policy: np.ndarray | None = None) -> float:
    row = q_of(q, initial_state())
    return float(row.max() if policy is None else row[policy[0, 2, MAX_SUBS, 1, 0]])


def toy_probs(model: ToyTransitionModel) -> np.ndarray:
    """Exact head probabilities of a toy model, (n_states, N_ACTIONS, HEADS, 3), vectorised.

    The toy model's goals, red cards and fatigue are independent within a step, so its
    transitions factor into the same three heads the network predicts. Raw (unclipped)
    changes; clipping happens in `plan_tensor`, exactly as in `ToyTransitionModel`.
    """
    p = model.params
    states = TABLE.states
    t = np.array([s.t for s in states])
    d = np.array([s.score_diff for s in states])
    m = np.array([s.man_adv for s in states])
    f = np.array([int(s.fatigue) for s in states])
    out = np.zeros((len(states), N_ACTIONS, HEADS, 3))
    rise = np.where(t < N_STEPS // 2, p.fatigue_rise_prob[0], p.fatigue_rise_prob[1])
    red_us, red_them = p.red_card_prob_us, p.red_card_prob_them
    out[:, :, 1] = (red_us, 1 - red_us - red_them, red_them)
    fat_us = np.array([p.fatigue_us[x] for x in Fatigue])
    fat_them = np.array([p.fatigue_them[x] for x in Fatigue])
    for k, a in enumerate(ACTIONS):
        sub = a.sub is not SubType.NONE
        f_after = np.where(sub & (f > 0), f - 1, f)
        lam_us = (
            p.base_rate
            * p.stance_us[a.stance]
            * (1 + p.man_adv_us * m)
            * fat_us[f_after]
            * p.sub_us[a.sub]
        )
        lam_them = (
            p.base_rate
            * p.stance_them[a.stance]
            * np.maximum(0.2, 1 + p.score_effect_them * d)
            * np.maximum(0.2, 1 - p.man_adv_them * m)
            * fat_them[f_after]
            * p.sub_them[a.sub]
        )
        pu, pt = 1 - np.exp(-lam_us), 1 - np.exp(-lam_them)
        out[:, k, 0] = np.stack([(1 - pu) * pt, (1 - pu) * (1 - pt) + pu * pt, pu * (1 - pt)], 1)
        top = f_after == 2
        r = np.where(top, 0.0, rise)
        fat = np.zeros((len(states), 3))
        fat[np.arange(len(states)), f_after] = 1 - r
        fat[np.arange(len(states)), np.minimum(f_after + 1, 2)] += r
        out[:, k, 2] = fat
    return out


@functools.cache
def _grid_index() -> np.ndarray:
    """TABLE index of every grid cell (built once, read-only)."""
    idx = np.empty((N_STEPS + 1, *_GRID), dtype=np.int64)
    for s, i in TABLE.index.items():
        idx[s.t, s.score_diff - SCORE_DIFF_MIN, s.subs_left, s.man_adv + 1, s.fatigue] = i
    idx.setflags(write=False)
    return idx


def policy_index(policy: Policy) -> np.ndarray:
    """A Policy dict as an action-index tensor (N_STEPS, *grid), the inverse of the below."""
    out = np.zeros((N_STEPS, *_GRID), dtype=np.int64)
    for s, a in policy.items():
        out[s.t, s.score_diff - SCORE_DIFF_MIN, s.subs_left, s.man_adv + 1, s.fatigue] = (
            ACTION_INDEX[a]
        )
    return out


def policy_from_index(policy: np.ndarray) -> Policy:
    """An action-index tensor (N_STEPS, *grid) as a Policy dict over non-terminal states."""
    return {
        s: ACTIONS[
            int(policy[s.t, s.score_diff - SCORE_DIFF_MIN, s.subs_left, s.man_adv + 1, s.fatigue])
        ]
        for s in TABLE.states
        if not s.is_terminal
    }


def plan_policy(model: NeuralTransitionModel, scheme: RewardScheme, sub_cost: float) -> Policy:
    """pi* of a learned model via vectorised planning (same as solve(), ~50x faster)."""
    return policy_from_index(greedy_index(q_tensor(model, scheme, sub_cost)))


def q_of(q: np.ndarray, s: State) -> np.ndarray:
    return q[s.t, s.score_diff - SCORE_DIFF_MIN, s.subs_left, s.man_adv + 1, s.fatigue]
