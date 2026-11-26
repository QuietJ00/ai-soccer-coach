"""Monte Carlo match simulation under a policy and a transition model."""

from __future__ import annotations

import random
from dataclasses import dataclass

from soccer_coach.mdp.policy import PolicyLike, policy_fn
from soccer_coach.mdp.reward import RewardScheme, step_reward, terminal_reward
from soccer_coach.mdp.spaces import Action, State, SubType, initial_state
from soccer_coach.mdp.transition import TransitionModel

__all__ = ["MatchStats", "PolicyLike", "evaluate_mc", "sample_next", "simulate_match"]


@dataclass(frozen=True)
class MatchStats:
    n_matches: int
    expected_reward: float
    win_rate: float
    draw_rate: float
    loss_rate: float
    avg_subs: float


def sample_next(outcomes: list[tuple[State, float]], rng: random.Random) -> State:
    r = rng.random()
    acc = 0.0
    for nxt, p in outcomes:
        acc += p
        if r < acc:
            return nxt
    return outcomes[-1][0]  # guard against float rounding


def simulate_match(
    model: TransitionModel,
    policy: PolicyLike,
    rng: random.Random,
    start: State | None = None,
) -> list[tuple[State, Action | None]]:
    """Trajectory [(state, action), ..., (final_state, None)]."""
    act = policy_fn(policy)
    s = start or initial_state()
    trajectory: list[tuple[State, Action | None]] = []
    while not s.is_terminal:
        a = act(s)
        trajectory.append((s, a))
        s = sample_next(model.outcomes(s, a), rng)
    trajectory.append((s, None))
    return trajectory


def evaluate_mc(
    model: TransitionModel,
    policy: PolicyLike,
    scheme: RewardScheme,
    n_matches: int = 10_000,
    seed: int = 0,
    sub_cost: float = 0.0,
    start: State | None = None,
) -> MatchStats:
    rng = random.Random(seed)
    total = wins = draws = losses = subs = 0.0
    for _ in range(n_matches):
        traj = simulate_match(model, policy, rng, start)
        final = traj[-1][0]
        actions = [a for _, a in traj[:-1]]
        total += terminal_reward(final.score_diff, scheme)
        total += sum(step_reward(a, sub_cost) for a in actions)
        subs += sum(a.sub is not SubType.NONE for a in actions)
        wins += final.score_diff > 0
        draws += final.score_diff == 0
        losses += final.score_diff < 0
    n = n_matches
    return MatchStats(n, total / n, wins / n, draws / n, losses / n, subs / n)
