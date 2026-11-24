"""Match history: played matches as JSON lines, read back as learning experience.

One line per match: {"coach", "seed", "states": [[t, diff, subs, man, fatigue], ...],
"actions": [[stance, sub], ...]}. States include the final state, so a match with n
decisions has n + 1 states. Rewards are not stored: they follow from the reward scheme
the learner optimises.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from soccer_coach.mdp.reward import RewardScheme, step_reward, terminal_reward
from soccer_coach.mdp.spaces import Action, Fatigue, Stance, State, SubType

DEFAULT_PATH = Path("runs/matches.jsonl")

Trajectory = list[tuple[State, Action | None]]
Transition = tuple[State, Action, float, State]


def record_match(path: str | Path, trajectory: Trajectory, **meta: str | int) -> None:
    """Append one match (from `simulate_match` or `MatchEngine.trajectory`)."""
    record_matches(path, [trajectory], **meta)


def record_matches(path: str | Path, matches: Sequence[Trajectory], **meta: str | int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for traj in matches:
            states = [[s.t, s.score_diff, s.subs_left, s.man_adv, int(s.fatigue)] for s, _ in traj]
            actions = [[int(a.stance), int(a.sub)] for _, a in traj if a is not None]
            f.write(json.dumps({**meta, "states": states, "actions": actions}) + "\n")


def load_matches(path: str | Path) -> list[list[tuple[State, Action | None]]]:
    matches = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        states = [State(t, d, sb, m, Fatigue(f)) for t, d, sb, m, f in rec["states"]]
        actions: list[Action | None] = [Action(Stance(a), SubType(b)) for a, b in rec["actions"]]
        if len(states) != len(actions) + 1:
            raise ValueError(f"{path}: a match needs one more state than actions")
        matches.append(list(zip(states, [*actions, None], strict=True)))
    return matches


def load_transitions(
    path: str | Path, scheme: RewardScheme, sub_cost: float = 0.0
) -> list[Transition]:
    """(s, a, r, s') for every 5-minute decision in the recorded matches."""
    return to_transitions(load_matches(path), scheme, sub_cost)


def to_transitions(
    matches: Sequence[Trajectory], scheme: RewardScheme, sub_cost: float = 0.0
) -> list[Transition]:
    out: list[Transition] = []
    for match in matches:
        for (s, a), (s2, _) in zip(match, match[1:], strict=False):
            assert a is not None
            r = step_reward(a, sub_cost)
            if s2.is_terminal:
                r += terminal_reward(s2.score_diff, scheme)
            out.append((s, a, r, s2))
    return out
