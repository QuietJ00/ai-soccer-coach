"""Online learning coach: learns from each match as soon as it ends.

What the coach believes is a neural transition model (see `learned_model.py`): for every
situation and decision, the probabilities of scoring, conceding, a red card and fatigue in
the next 5 minutes. Planning on it with value iteration gives Q(s, a), the expected points
of each decision. Every 5 minutes the coach takes the decision with the highest Q; with a
small probability `explore` it tries another one instead, otherwise it could never find
out that something else works better.

It starts untrained: the network believes every decision leads to the same next 5
minutes. After every match, that match's decisions and what followed them are added to its
experience, the network is fine-tuned (its outcome probabilities change), and the coach
re-plans, so the next match is played with different best choices. The opponent of each
match can be different and is never shown to the coach.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import Action, Fatigue, State
from soccer_coach.mdp.transition import TransitionModel
from soccer_coach.sim.history import (
    Trajectory,
    load_matches,
    record_matches,
    to_transitions,
)
from soccer_coach.solver.dqn import ACTIONS, TABLE
from soccer_coach.solver.learned_model import (
    HEADS,
    N_IN,
    STATE_FEATURES,
    NeuralTransitionModel,
    correction_net,
    fit_model,
    greedy_index,
    prior_logits,
    q_of,
    q_tensor,
)
from soccer_coach.solver.nn import MLP
from soccer_coach.solver.value_iteration import action_preference

DEFAULT_DIR = Path("runs/online")
DEFAULT_PRIOR_STRENGTH = 20.0  # tuned in #61, see with_prior()

# Fixed situations whose choice probabilities are compared from match to match.
REFERENCE_STATES: tuple[tuple[str, State], ...] = (
    ("0' 0:0", State(0, 0, 5, 0, Fatigue.LOW)),
    ("45' 0:0", State(9, 0, 5, 0, Fatigue.MID)),
    ("60' 0:1 교체3", State(12, -1, 3, 0, Fatigue.MID)),
    ("75' 1:0 교체2", State(15, 1, 2, 0, Fatigue.HIGH)),
    ("85' 0:0 교체1", State(17, 0, 1, 0, Fatigue.HIGH)),
)


def untrained_net(hidden: Sequence[int] = (16,), seed: int = 0) -> MLP:
    """A network that knows nothing: same uniform prediction for every state and action."""
    net = MLP(N_IN, hidden, HEADS * 3, seed)
    net.W[0][len(STATE_FEATURES) :] = 0.0  # decisions have no effect yet
    net.W[-1][:] = 0.0
    net.b[-1][:] = 0.0
    return net


@dataclass(frozen=True)
class Choice:
    action: Action
    probability: float
    q: float


@dataclass
class OnlineCoach:
    scheme: RewardScheme
    sub_cost: float = 0.02
    explore: float = 0.1  # exploration rate once experienced
    explore_start: float = 0.5  # exploration rate of an untrained coach
    explore_halflife: float = 50.0  # matches until the extra exploration halves
    fit_steps: int = 150
    lr: float = 3e-3
    net: MLP | None = None  # default: untrained_net(), or correction_net() with a prior
    matches: list[Trajectory] = field(default_factory=list)
    choice_seed: int = 0  # seeds exploration until start_match() reseeds it per match
    # prior knowledge (`learned_model.prior_logits`): the network learns only a correction
    # to it, pulled towards zero with a weight worth `prior_strength` examples
    prior: np.ndarray | None = None
    prior_strength: float = 0.0

    @classmethod
    def with_prior(cls, scheme: RewardScheme, model: TransitionModel, **kwargs) -> OnlineCoach:
        """A coach that starts from what `model` predicts and corrects it from experience."""
        kwargs.setdefault("prior_strength", DEFAULT_PRIOR_STRENGTH)
        return cls(scheme, prior=prior_logits(model), **kwargs)

    def __post_init__(self) -> None:
        if self.net is None:
            self.net = untrained_net() if self.prior is None else correction_net()
        self._rng = random.Random(self.choice_seed)
        # experience as model-learning examples, extended match by match in learn()
        self._data = to_transitions(self.matches, self.scheme, self.sub_cost)
        self.replan()

    # ---------------------------------------------------------------- decide
    def replan(self) -> None:
        self.model = NeuralTransitionModel(self.net, self.prior)
        self.q = q_tensor(self.model, self.scheme, self.sub_cost)

    @property
    def epsilon(self) -> float:
        """Current exploration rate: high while the coach knows little, then `explore`."""
        decay = 0.5 ** (len(self.matches) / self.explore_halflife)
        return self.explore + (self.explore_start - self.explore) * decay

    def choices(self, s: State) -> tuple[Choice, ...]:
        """Every legal decision with Q and how likely the coach is to take it, best first.

        The best decision (ties share it) gets 1 - epsilon; exploration spreads epsilon
        evenly over all legal decisions. Tied best decisions are listed in
        value_iteration's tie-break order, so `choices(s)[0]` matches `policy_index()`.
        """
        if s.is_terminal:
            raise ValueError("no decisions in a terminal state")
        row = q_of(self.q, s)
        qs = [(a, float(row[k])) for k, a in enumerate(ACTIONS) if np.isfinite(row[k])]
        best = max(q for _, q in qs)
        top = [a for a, q in qs if q >= best - 1e-12]
        eps = self.epsilon
        out = [Choice(a, eps / len(qs) + (1 - eps) * (a in top) / len(top), q) for a, q in qs]

        def order(c: Choice) -> tuple:
            if c.action in top:
                return (0, action_preference(c.action))
            return (1, -c.q)

        return tuple(sorted(out, key=order))

    def outcome_probs(self, s: State, a: Action) -> tuple[float, float]:
        """The coach's belief: P(score_diff goes up), P(score_diff goes down) in 5 minutes.

        These are the network's score-change head, i.e. changes of the *clipped* score
        difference. Away from the clip they are P(we score), P(they score); at +2 a goal of
        ours does not change score_diff, so the first value is ~0 there (and the second ~0
        at -2).
        """
        score = self.model.head_probabilities(s, a)[0]
        return float(score[2]), float(score[0])

    def policy_index(self) -> np.ndarray:
        """Best decision per situation as an index tensor (for fast exact evaluation)."""
        return greedy_index(self.q)

    def greedy_policy(self) -> dict[State, Action]:
        """Best decision in every state."""
        return {s: self.choices(s)[0].action for s in TABLE.states if not s.is_terminal}

    def start_match(self, seed: int) -> None:
        """Same seed -> same exploration draws, so changes in decisions come from learning."""
        self._rng = random.Random(f"coach-{seed}")

    def act(self, s: State) -> Action:
        return self.decide(s)[0]

    def decide(self, s: State) -> tuple[Action, bool]:
        """(decision, whether it was an exploration draw rather than a best decision)."""
        options = self.choices(s)
        if self._rng.random() < self.epsilon:
            return self._rng.choice(options).action, True
        best = max(c.q for c in options)
        return self._rng.choice([c.action for c in options if c.q >= best - 1e-12]), False

    def advisor(self, s: State) -> tuple[tuple[Action, float, float], ...]:
        return tuple((c.action, c.q, c.probability) for c in self.choices(s))

    # ----------------------------------------------------------------- learn
    def learn(self, trajectory: Trajectory) -> float:
        """Add one finished match to the experience, fine-tune, re-plan. Returns the loss."""
        self.matches.append(trajectory)
        self._data += to_transitions([trajectory], self.scheme, self.sub_cost)
        data = self._data
        model, loss = fit_model(
            data,
            steps=self.fit_steps,
            batch=min(256, 8 * len(data)),
            lr=self.lr,
            lr_end=self.lr / 10,
            seed=len(self.matches),
            net=self.net,
            prior=self.prior,
            prior_strength=self.prior_strength,
        )
        self.net = model.net
        self.replan()
        return loss

    # ---------------------------------------------------------- persistence
    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.net.save(directory / "coach.npz", scheme=self.scheme.value)
        path = directory / "matches.jsonl"
        path.unlink(missing_ok=True)
        record_matches(path, self.matches, coach="online")
        meta = {
            "explore": self.explore,
            "sub_cost": self.sub_cost,
            "prior_strength": self.prior_strength,
        }
        (directory / "settings.json").write_text(json.dumps(meta), encoding="utf-8")
        prior_path = directory / "prior.npy"
        if self.prior is None:
            prior_path.unlink(missing_ok=True)
        else:
            np.save(prior_path, self.prior)

    @classmethod
    def load(cls, directory: str | Path, scheme: RewardScheme, **kwargs) -> OnlineCoach:
        """Restore a saved coach. Saved settings (explore, sub_cost) are used unless given."""
        directory = Path(directory)
        net, meta = MLP.load(directory / "coach.npz")
        if meta.get("scheme") != scheme.value:
            raise ValueError(f"{directory} holds a {meta.get('scheme')} coach, not {scheme.value}")
        history = directory / "matches.jsonl"
        matches = load_matches(history) if history.exists() else []
        settings_path = directory / "settings.json"
        if settings_path.exists():
            saved = json.loads(settings_path.read_text(encoding="utf-8"))
            keys = ("explore", "sub_cost", "prior_strength")
            kwargs = {k: saved[k] for k in keys if k in saved} | kwargs
        prior_path = directory / "prior.npy"
        if prior_path.exists() and "prior" not in kwargs:
            kwargs["prior"] = np.load(prior_path)
        return cls(scheme, net=net, matches=matches, **kwargs)


def probability_table(
    coach: OnlineCoach, states: Sequence[tuple[str, State]] = REFERENCE_STATES
) -> dict[str, tuple[Choice, ...]]:
    return {label: coach.choices(s) for label, s in states}


def entropy(choices: Sequence[Choice]) -> float:
    """How undecided the coach is: log(n) when all choices are equally likely, 0 when sure."""
    p = np.array([c.probability for c in choices])
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())
