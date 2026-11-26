"""Observational action labels for StatsBomb intervals (issue #5).

Substitutions compare coarse lines: GK=0, DF=1 (including wing backs), MF=2
(including attacking midfield), FW=3 (including wingers/secondary strikers).
Incoming roles come from the earliest subsequent regulation-time player event
or Tactical Shift lineup; outgoing roles use the event or latest known role.
This retrospective inference is not available to a live coach. Unknown roles
produce a neutral change and are explicitly counted as missing evidence.
For multiple replacements in one interval, sum the signed line changes:
positive -> ATTACKING, negative -> DEFENSIVE, zero -> LIKE_FOR_LIKE.
An empty interval is NONE. Opposite equal changes cancel by this convention.

Stance compares the formation at each interval start with that team's own
Starting XI baseline (MDP lecture 5 p.29/36). Count forwards, wingers, and
attacking midfielders in the formation event's lineup roles. If roles are
absent, a coarse digit fallback counts the last tier for three-tier shapes,
or the last two tiers for deeper shapes. The fallback cannot distinguish all
midfield roles; it is exposed in the formation snapshot's count_source.
More attackers -> ATTACKING, fewer -> DEFENSIVE, equal -> BALANCED. Missing
baseline/current formation -> BALANCED with a missing-data flag. Only periods
1/2 supply formations; shifts at an interval boundary apply to that interval.

Field tilt and final-third passes remain diagnostics ONLY. No stance cutoffs
are fitted, and neither pass dominance nor outcome-window events label stance.
Formation changes still respond to score, time, opponents, and team strength.
Issue #6 must control for score_diff and t; this remains observational and the
controls do not establish causality. Fatigue calibration separately preserves
training-only preprocessing (ML lecture 6 p.33).
Small conditional action tables prepare the Bayes-net factorization in lecture
3 (1) p.34-43 / (2) p.13,17,23; no independence or causal claim is fitted here.

Schema: https://github.com/statsbomb/open-data/tree/master/doc
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from soccer_coach.mdp.spaces import N_STEPS, STEP_MINUTES, Stance, SubType

_POSITION_LINES = {
    "Goalkeeper": 0,
    "Right Back": 1,
    "Right Center Back": 1,
    "Center Back": 1,
    "Left Center Back": 1,
    "Left Back": 1,
    "Right Wing Back": 1,
    "Left Wing Back": 1,
    "Right Defensive Midfield": 2,
    "Center Defensive Midfield": 2,
    "Left Defensive Midfield": 2,
    "Right Midfield": 2,
    "Right Center Midfield": 2,
    "Center Midfield": 2,
    "Left Center Midfield": 2,
    "Left Midfield": 2,
    "Right Attacking Midfield": 2,
    "Center Attacking Midfield": 2,
    "Left Attacking Midfield": 2,
    "Right Wing": 3,
    "Left Wing": 3,
    "Right Center Forward": 3,
    "Center Forward": 3,
    "Left Center Forward": 3,
    "Secondary Striker": 3,
}
# StatsBomb position IDs 1..25, including wings (17,21) and attacking midfield (18..20).
_POSITION_IDS = {
    i: _POSITION_LINES[name]
    for i, name in enumerate(
        (
            "Goalkeeper",
            "Right Back",
            "Right Center Back",
            "Center Back",
            "Left Center Back",
            "Left Back",
            "Right Wing Back",
            "Left Wing Back",
            "Right Defensive Midfield",
            "Center Defensive Midfield",
            "Left Defensive Midfield",
            "Right Midfield",
            "Right Center Midfield",
            "Center Midfield",
            "Left Center Midfield",
            "Left Midfield",
            "Right Wing",
            "Right Attacking Midfield",
            "Center Attacking Midfield",
            "Left Attacking Midfield",
            "Left Wing",
            "Right Center Forward",
            "Center Forward",
            "Left Center Forward",
            "Secondary Striker",
        ),
        start=1,
    )
}


def _name(value: Any) -> str:
    return value.get("name", "") if isinstance(value, Mapping) else str(value or "")


def position_line(position: Any) -> int | None:
    """Map a raw position object/name/ID to a line; Substitute/unknown is missing."""
    if isinstance(position, Mapping):
        name = position.get("name")
        return (
            _POSITION_LINES[name] if name in _POSITION_LINES else position_line(position.get("id"))
        )
    if isinstance(position, bool):
        return None
    if isinstance(position, int):
        return _POSITION_IDS.get(position)
    return _POSITION_LINES.get(position)


def aggregate_substitutions(line_changes: Sequence[int]) -> SubType:
    """Aggregate signed line changes, with an empty interval explicitly NONE."""
    if not line_changes:
        return SubType.NONE
    change = sum(line_changes)
    if change > 0:
        return SubType.ATTACKING
    if change < 0:
        return SubType.DEFENSIVE
    return SubType.LIKE_FOR_LIKE


def classify_substitution(outgoing: Any, incoming: Any) -> SubType:
    """Classify a known position pair; callers must expose missing-role fallbacks."""
    before, after = position_line(outgoing), position_line(incoming)
    if before is None or after is None:
        raise ValueError("both substitution positions must be known")
    return aggregate_substitutions([after - before])


def _roles(event: Mapping[str, Any]) -> list[tuple[int, int]]:
    roles = []
    for item in [event, *event.get("tactics", {}).get("lineup", [])]:
        player, line = item.get("player", {}).get("id"), position_line(item.get("position"))
        if player is not None and line is not None:
            roles.append((player, line))
    return roles


def substitution_changes(events: Sequence[dict[str, Any]]) -> dict[int, tuple[int, bool]]:
    """Return event-index -> (signed change, missing evidence) for ordered events.

    Extra time/shootouts never supply replacement evidence. The caller supplies
    period/time/index order; player IDs are also keyed by team to isolate roles.
    """
    future: dict[tuple[str, int], int] = {}
    incoming: dict[int, int | None] = {}
    for i in reversed(range(len(events))):
        event = events[i]
        if event.get("period") not in (1, 2):
            continue
        team = _name(event.get("team"))
        if _name(event.get("type")) == "Substitution":
            replacement = event["substitution"]["replacement"]["id"]
            incoming[i] = future.get((team, replacement))
        for player, line in _roles(event):
            future[team, player] = line

    current: dict[tuple[str, int], int] = {}
    changes = {}
    for i, event in enumerate(events):
        if event.get("period") not in (1, 2):
            continue
        team = _name(event.get("team"))
        for player, line in _roles(event):
            current[team, player] = line
        if i in incoming:
            player = event["player"]["id"]
            before, after = current.pop((team, player), None), incoming[i]
            missing = before is None or after is None
            changes[i] = (0 if missing else after - before, missing)
            if after is not None:
                current[team, event["substitution"]["replacement"]["id"]] = after
    return changes


def completed_final_third_pass(event: Mapping[str, Any]) -> bool:
    """Count completed passes starting in the attacking third, including set pieces."""
    if _name(event.get("type")) != "Pass" or event.get("pass", {}).get("outcome"):
        return False
    location = event.get("location")
    return (
        isinstance(location, (list, tuple))
        and len(location) >= 2
        and isinstance(location[0], (int, float))
        and math.isfinite(location[0])
        and 80 < location[0] <= 120
    )


@dataclass(frozen=True)
class Formation:
    """Observed shape and attacking-role count; neither is a new MDP variable."""

    code: int
    attackers: int
    count_source: str


def parse_formation(formation: int | str) -> tuple[int, ...]:
    """Parse StatsBomb codes (4231) or readable shapes (4-2-3-1), excluding GK."""
    if isinstance(formation, bool) or not isinstance(formation, (int, str)):
        raise ValueError("formation must be an integer code or digit string")
    code = str(formation).replace("-", "")
    if not code.isascii() or not code.isdigit():
        raise ValueError("formation must contain positive ASCII digits")
    tiers = tuple(int(digit) for digit in code)
    if not 3 <= len(tiers) <= 5 or 0 in tiers or not 3 <= sum(tiers) <= 10:
        raise ValueError("formation must have 3..5 positive tiers and at most 10 outfield players")
    return tiers


def formation_from_tactics(tactics: Mapping[str, Any]) -> Formation | None:
    """Read a formation event, counting FW/wing/AM roles when supplied.

    Role counts distinguish, for example, the ordinary midfield in 4-1-4-1
    from the advanced line in 4-2-3-1. Invalid/missing shapes remain unknown;
    later events must not fill a missing kickoff baseline retroactively.
    """
    try:
        tiers = parse_formation(tactics.get("formation"))
    except ValueError:
        return None
    code = int("".join(str(tier) for tier in tiers))
    lineup = tactics.get("lineup", [])
    positions = [item.get("position") for item in lineup]
    if positions and all(position_line(position) is not None for position in positions):
        attackers = sum(
            position_line(position) == 3
            or _name(position)
            in {"Right Attacking Midfield", "Center Attacking Midfield", "Left Attacking Midfield"}
            or (position.get("id") if isinstance(position, Mapping) else position) in (18, 19, 20)
            for position in positions
        )
        return Formation(code, attackers, "lineup_roles")
    attackers = tiers[-1] if len(tiers) == 3 else sum(tiers[-2:])
    return Formation(code, attackers, "formation_digits")


def stance_from_formation(current: Formation | None, starting: Formation | None) -> Stance:
    """Compare attacking counts to our own kickoff baseline, never the opponent's."""
    if current is None or starting is None or current.attackers == starting.attackers:
        return Stance.BALANCED
    return Stance.ATTACKING if current.attackers > starting.attackers else Stance.DEFENSIVE


def interval_formations(
    events: Sequence[dict[str, Any]], teams: Sequence[str]
) -> tuple[dict[str, Formation | None], dict[str, list[Formation | None]]]:
    """Snapshot known formations at t*5 minutes, including boundary-time shifts.

    Starting XI at kickoff initializes the baseline. A period-1 stoppage shift
    precedes period 2 even when its nominal minute is later than 45. Extra time
    and shootouts cannot initialize or update either formation. Within each
    interval, future shifts cannot affect the label (MDP p.29/36).
    """

    def clock(event: Mapping[str, Any]) -> tuple[int, float, int]:
        return (
            int(event["period"]),
            float(event.get("minute", 0)) + float(event.get("second", 0)) / 60,
            int(event.get("index", 0)),
        )

    ordered = sorted((event for event in events if event.get("period") in (1, 2)), key=clock)
    starting: dict[str, Formation | None] = dict.fromkeys(teams)
    initialized: set[str] = set()
    shifts = []
    for event in ordered:
        team, kind = _name(event.get("team")), _name(event.get("type"))
        if team not in starting:
            continue
        if kind == "Starting XI" and clock(event)[:2] == (1, 0.0) and team not in initialized:
            starting[team] = formation_from_tactics(event.get("tactics", {}))
            initialized.add(team)
        elif kind == "Tactical Shift":
            shifts.append(event)
    current = starting.copy()
    snapshots: dict[str, list[Formation | None]] = {team: [] for team in teams}
    cursor = 0
    for t in range(N_STEPS):
        boundary = (1 if t < N_STEPS // 2 else 2, float(t * STEP_MINUTES))
        while cursor < len(shifts) and clock(shifts[cursor])[:2] <= boundary:
            event = shifts[cursor]
            current[_name(event["team"])] = formation_from_tactics(event.get("tactics", {}))
            cursor += 1
        for team in teams:
            snapshots[team].append(current[team])
    return starting, snapshots
