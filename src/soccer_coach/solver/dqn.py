"""Deep Q-learning coach: learns tactics and substitutions from played matches.

Unlike `value_iteration.solve`, the learner never sees the transition probabilities. It
only plays matches against an environment (any TransitionModel used as a black-box
simulator) and keeps every 5-minute decision in a replay buffer: (s, a, r, s', done).
A small neural network Q(s, .) -> one value per action is fitted to the Q-learning target

    y = r + max_a' Q_target(s', a')      (0 after full time; gamma = 1, t is in the state)

with experience replay, a periodically synced target network and epsilon-greedy
exploration (lecture: Q-learning, then approximate Q-learning with a learned function
instead of hand-made features). Written in numpy so no new dependency is needed.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from soccer_coach.mdp.reward import RewardScheme, step_reward, terminal_reward
from soccer_coach.mdp.spaces import (
    MAX_SUBS,
    N_STEPS,
    SCORE_DIFF_MIN,
    Action,
    Fatigue,
    Policy,
    Stance,
    State,
    SubType,
    all_states,
    initial_state,
    legal_actions,
)
from soccer_coach.mdp.transition import TransitionModel
from soccer_coach.sim.simulate import sample_next
from soccer_coach.solver.nn import MLP, Adam, blend
from soccer_coach.solver.value_iteration import evaluate_policy

ACTIONS: tuple[Action, ...] = tuple(Action(st, sb) for st in Stance for sb in SubType)
ACTION_INDEX = {a: i for i, a in enumerate(ACTIONS)}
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


class QNetwork(MLP):
    """Q(s, .): N_FEATURES inputs, one output per action."""

    def __init__(self, hidden: Sequence[int] = (64, 64), seed: int = 0) -> None:
        super().__init__(N_FEATURES, hidden, N_ACTIONS, seed)

    def loss_and_grads(
        self, x: np.ndarray, actions: np.ndarray, targets: np.ndarray
    ) -> tuple[float, list[np.ndarray], list[np.ndarray]]:
        """Mean 0.5 * (Q(x, a) - y)^2 over the batch, and its gradients."""
        q, acts = self.forward(x)
        rows = np.arange(len(x))
        err = q[rows, actions] - targets
        d_out = np.zeros_like(q)
        d_out[rows, actions] = err / len(x)
        gW, gb = self.backward(acts, d_out)
        return float(0.5 * np.mean(err**2)), gW, gb


class ReplayBuffer:
    """Ring buffer of transitions, stored as state / action indices."""

    def __init__(self, capacity: int) -> None:
        self.s = np.zeros(capacity, dtype=np.int32)
        self.a = np.zeros(capacity, dtype=np.int32)
        self.r = np.zeros(capacity)
        self.s2 = np.zeros(capacity, dtype=np.int32)
        self.capacity, self.size, self._next = capacity, 0, 0

    def add(self, s: State, a: Action, r: float, s2: State) -> None:
        k = self._next
        self.s[k], self.a[k], self.r[k] = TABLE.index[s], ACTION_INDEX[a], r
        self.s2[k] = TABLE.index[s2]
        self._next = (k + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, ...]:
        k = rng.integers(0, self.size, n)
        return self.s[k], self.a[k], self.r[k], self.s2[k]


@dataclass
class TrainConfig:
    episodes: int = 40_000
    hidden: tuple[int, ...] = (64, 64)
    lr: float = 1e-3
    batch: int = 256
    buffer: int = 200_000
    warmup: int = 2_000  # transitions before the first update
    train_every: int = 2  # env steps per gradient update
    target_sync: int = 500  # updates between target-network syncs
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay: float = 0.6  # fraction of episodes over which epsilon decays
    explore_starts: float = 0.5  # share of matches started from a random situation
    sub_cost: float = 0.02
    eval_every: int = 4_000
    double: bool = True
    lr_end: float | None = 3e-5  # learning rate at the last match (linear decay)
    ema: float = 0.9995  # >0: the returned coach is a running average of the weights
    seed: int = 0


@dataclass
class CurvePoint:
    episodes: int
    epsilon: float
    value: float  # exact V^pi(kickoff) of the greedy policy under the true model
    agreement: float  # share of states where the greedy action equals pi*
    loss: float


@dataclass
class TrainResult:
    net: QNetwork
    curve: list[CurvePoint] = field(default_factory=list)
    transitions: int = 0


def transition_reward(a: Action, s2: State, scheme: RewardScheme, sub_cost: float) -> float:
    reward = step_reward(a, sub_cost)
    if s2.is_terminal:
        reward += terminal_reward(s2.score_diff, scheme)
    return reward


def q_table(net: QNetwork) -> np.ndarray:
    """Q for every state, illegal actions set to -inf."""
    return np.where(TABLE.legal, net.predict(TABLE.x), -np.inf)


def greedy_policy(net: QNetwork) -> Policy:
    best = q_table(net).argmax(axis=1)
    return {s: ACTIONS[best[i]] for i, s in enumerate(TABLE.states) if not s.is_terminal}


def advisor(net: QNetwork) -> Callable[[State], tuple[tuple[Action, float], ...]]:
    """State -> (action, Q) for the legal actions, best first (for the live panel)."""
    table = q_table(net)

    def options(s: State) -> tuple[tuple[Action, float], ...]:
        row = table[TABLE.index[s]]
        order = np.argsort(-row)
        return tuple((ACTIONS[k], float(row[k])) for k in order if np.isfinite(row[k]))

    return options


def random_start(rng: random.Random) -> State:
    t = rng.randrange(N_STEPS)
    return State(
        t=t,
        score_diff=rng.choice((-2, -1, -1, 0, 0, 0, 1, 1, 2)),
        subs_left=rng.randint(0, MAX_SUBS),
        man_adv=rng.choice((-1, 0, 0, 0, 0, 0, 0, 0, 1)),
        fatigue=Fatigue(min(2, rng.randint(0, 1) + t * 2 // N_STEPS)),
    )


def train_dqn(
    env: TransitionModel,
    scheme: RewardScheme,
    cfg: TrainConfig | None = None,
    *,
    net: QNetwork | None = None,
    history: Iterable[Transition] = (),
    optimal: Policy | None = None,
    on_eval: Callable[[CurvePoint], None] | None = None,
    played: list[list[tuple[State, Action | None]]] | None = None,
) -> TrainResult:
    """Play `cfg.episodes` matches against `env`, learning from all of them.

    `net` continues an earlier training run; `history` are transitions from recorded
    matches, put in the replay buffer before the first match. `optimal` (pi* from value
    iteration) is only used to report agreement on the learning curve. Matches played
    are appended to `played` when it is given (to record them as history).
    """
    cfg = cfg or TrainConfig()
    rng = random.Random(cfg.seed)
    np_rng = np.random.default_rng(cfg.seed)
    net = net or QNetwork(cfg.hidden, seed=cfg.seed)
    target = net.copy()
    behaviour = q_table(net).argmax(axis=1)
    terminal = np.array([st.is_terminal for st in TABLE.states])
    opt = Adam(net, cfg.lr)
    buffer = ReplayBuffer(cfg.buffer)
    for s, a, r, s2 in history:
        buffer.add(s, a, r, s2)
    avg = net.copy()
    result = TrainResult(avg if cfg.ema else net)
    lr_end = cfg.lr if cfg.lr_end is None else cfg.lr_end
    steps = updates = 0
    losses: list[float] = []
    legal_idx = [np.flatnonzero(row) for row in TABLE.legal]
    decay_episodes = max(1, int(cfg.eps_decay * cfg.episodes))
    outcomes_of: dict[tuple[State, Action], list[tuple[State, float]]] = {}  # env is fixed

    for ep in range(cfg.episodes):
        frac = min(1.0, ep / decay_episodes)
        eps = cfg.eps_start + (cfg.eps_end - cfg.eps_start) * frac
        opt.lr = cfg.lr + (lr_end - cfg.lr) * ep / max(1, cfg.episodes - 1)
        s = random_start(rng) if rng.random() < cfg.explore_starts else initial_state()
        traj: list[tuple[State, Action | None]] = []
        while not s.is_terminal:
            i = TABLE.index[s]
            k = rng.choice(legal_idx[i]) if rng.random() < eps else behaviour[i]
            a = ACTIONS[k]
            traj.append((s, a))
            outs = outcomes_of.get((s, a))
            if outs is None:
                outs = outcomes_of[(s, a)] = env.outcomes(s, a)
            s2 = sample_next(outs, rng)
            buffer.add(s, a, transition_reward(a, s2, scheme, cfg.sub_cost), s2)
            steps += 1
            s = s2
            if buffer.size < cfg.warmup or steps % cfg.train_every:
                continue
            bs, ba, br, bs2 = buffer.sample(cfg.batch, np_rng)
            y = br + _bootstrap(net, target, bs2, terminal, cfg.double)
            loss, gW, gb = net.loss_and_grads(TABLE.x[bs], ba, y)
            opt.step(net, gW, gb)
            if cfg.ema:
                blend(avg, net, cfg.ema)
            losses.append(loss)
            updates += 1
            if updates % cfg.target_sync == 0:
                target = net.copy()
                behaviour = q_table(net).argmax(axis=1)
        if played is not None:
            played.append([*traj, (s, None)])
        if (ep + 1) % cfg.eval_every == 0 or ep + 1 == cfg.episodes:
            point = evaluate_net(env, result.net, scheme, cfg.sub_cost, optimal)
            point.episodes, point.epsilon = ep + 1, eps
            point.loss = float(np.mean(losses[-1000:])) if losses else float("nan")
            result.curve.append(point)
            if on_eval:
                on_eval(point)
    result.transitions = steps
    return result


def evaluate_net(
    env: TransitionModel,
    net: QNetwork,
    scheme: RewardScheme,
    sub_cost: float,
    optimal: Policy | None = None,
) -> CurvePoint:
    """Exact value of the greedy policy under `env` (for reporting only)."""
    policy = greedy_policy(net)
    value = evaluate_policy(env, policy, scheme, sub_cost)[initial_state()]
    agree = float("nan")
    if optimal is not None:
        agree = sum(policy[s] == a for s, a in optimal.items()) / len(optimal)
    return CurvePoint(0, 0.0, value, agree, float("nan"))


def _bootstrap(
    net: QNetwork, target: QNetwork, s2: np.ndarray, terminal: np.ndarray, double: bool
) -> np.ndarray:
    """Value of the next state for the Q-learning target (0 at full time).

    Double DQN: the online network picks a', the target network scores it, which removes
    most of the over-estimation that max over noisy estimates causes.
    """
    legal = TABLE.legal[s2]
    q_target = np.where(legal, target.predict(TABLE.x[s2]), -np.inf)
    if double:
        pick = np.where(legal, net.predict(TABLE.x[s2]), -np.inf).argmax(axis=1)
        v = q_target[np.arange(len(s2)), pick]
    else:
        v = q_target.max(axis=1)
    return np.where(terminal[s2], 0.0, v)
