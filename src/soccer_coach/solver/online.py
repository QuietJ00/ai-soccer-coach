"""Online learning coach: learns from each match as soon as it ends.

The coach chooses with probabilities, not a fixed rule. From the coach's own expected
points Q(s, a) it builds the choice probabilities

    P(a | s) = exp(Q(s, a) / temperature) / sum_b exp(Q(s, b) / temperature)

and draws its decision from them (Boltzmann / softmax policy). Q comes from planning with
value iteration on a neural transition model (see `learned_model.py`).

It starts untrained: the network believes every decision leads to the same next 5
minutes, so all choices are equally likely (a substitution only costs `sub_cost`). After
every match, that match's decisions and what followed them are added to its experience,
the network is fine-tuned on that experience, and the coach re-plans. The next match,
even with the same seed and so the same dice, is played with different probabilities.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import Action, Fatigue, State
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
    fit_model,
    q_of,
    q_tensor,
)
from soccer_coach.solver.nn import MLP

DEFAULT_DIR = Path("runs/online")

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
    temperature: float = 0.02
    fit_steps: int = 150
    lr: float = 3e-3
    net: MLP = field(default_factory=untrained_net)
    matches: list[Trajectory] = field(default_factory=list)
    choice_seed: int = 0

    def __post_init__(self) -> None:
        self._rng = random.Random()
        self.replan()

    # ---------------------------------------------------------------- decide
    def replan(self) -> None:
        self.model = NeuralTransitionModel(self.net)
        self.q = q_tensor(self.model, self.scheme, self.sub_cost)

    def choices(self, s: State) -> tuple[Choice, ...]:
        """Every legal decision with its choice probability and Q, most likely first."""
        row = q_of(self.q, s)
        qs = [(a, float(row[k])) for k, a in enumerate(ACTIONS) if np.isfinite(row[k])]
        best = max(q for _, q in qs)
        weights = [math.exp((q - best) / self.temperature) for _, q in qs]
        total = sum(weights)
        out = [Choice(a, w / total, q) for (a, q), w in zip(qs, weights, strict=True)]
        return tuple(sorted(out, key=lambda c: -c.probability))

    def greedy_policy(self) -> dict[State, Action]:
        """Most likely decision in every state (to measure how good the coach has become)."""
        return {s: self.choices(s)[0].action for s in TABLE.states if not s.is_terminal}

    def start_match(self, seed: int) -> None:
        """Same seed -> same random draws, so any change in decisions comes from learning."""
        self._rng = random.Random(f"coach-{seed}")

    def act(self, s: State) -> Action:
        options = self.choices(s)
        return self._rng.choices([c.action for c in options], [c.probability for c in options])[0]

    def advisor(self, s: State) -> tuple[tuple[Action, float, float], ...]:
        return tuple((c.action, c.q, c.probability) for c in self.choices(s))

    # ----------------------------------------------------------------- learn
    def learn(self, trajectory: Trajectory) -> float:
        """Add one finished match to the experience, fine-tune, re-plan. Returns the loss."""
        self.matches.append(trajectory)
        data = to_transitions(self.matches, self.scheme, self.sub_cost)
        model, loss = fit_model(
            data,
            steps=self.fit_steps,
            batch=min(256, 8 * len(data)),
            lr=self.lr,
            lr_end=self.lr / 10,
            seed=len(self.matches),
            net=self.net,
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
        meta = {"temperature": self.temperature, "sub_cost": self.sub_cost}
        (directory / "settings.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path, scheme: RewardScheme, **kwargs) -> OnlineCoach:
        directory = Path(directory)
        net, meta = MLP.load(directory / "coach.npz")
        if meta.get("scheme") != scheme.value:
            raise ValueError(f"{directory} holds a {meta.get('scheme')} coach, not {scheme.value}")
        history = directory / "matches.jsonl"
        matches = load_matches(history) if history.exists() else []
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
