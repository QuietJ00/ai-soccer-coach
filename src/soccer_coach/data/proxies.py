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

Stance uses field tilt: our completed passes starting at x>80 divided by both
teams' completed passes starting at x>80, in StatsBomb's 120x80 coordinates.
Set-piece passes are included. Missing pass outcome means completed. No such
passes -> missing tilt -> BALANCED. Training-match terciles alone determine
cutoffs (COSE361 ML lecture 6 p.33); ties at either cutoff are BALANCED, so
repeated values are never arbitrarily split. No training evidence -> neutral
labels rather than cutoffs inferred from held-out/test observations.

These labels describe observed behavior, not a randomized tactical decision.
Field tilt shares the outcome window and responds to score, possession, team
strength, and opponents. A trailing team may attack more. Issue #6 must control
for score_diff and t; those controls still do not establish causal effects.
Small conditional action tables prepare the Bayes-net factorization in lecture
3 (1) p.34-43 / (2) p.13,17,23; no independence or causal claim is fitted here.

Schema: https://github.com/statsbomb/open-data/tree/master/doc
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from soccer_coach.mdp.spaces import Stance, SubType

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
        return _POSITION_LINES.get(position.get("name"), _POSITION_IDS.get(position.get("id")))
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


def calibrate_stance_thresholds(
    table: pd.DataFrame, training_match_ids: Sequence[int]
) -> tuple[float, float] | None:
    """Estimate empirical terciles using training matches only (ML p.33)."""
    tilt = table.loc[table.match_id.isin(training_match_ids), "field_tilt"].dropna()
    if tilt.empty:
        return None
    if not tilt.map(lambda value: math.isfinite(value) and 0 <= value <= 1).all():
        raise ValueError("training field tilt must be finite and in [0, 1]")
    low, high = tilt.quantile([1 / 3, 2 / 3])
    return float(low), float(high)


def stance_from_field_tilt(tilt: float, thresholds: tuple[float, float] | None) -> Stance:
    """Classify tilt; missing observations/cutoffs and cutoff ties are BALANCED."""
    if thresholds is None:
        return Stance.BALANCED
    low, high = thresholds
    if not 0 <= low <= high <= 1:
        raise ValueError("stance thresholds must satisfy 0 <= low <= high <= 1")
    if math.isnan(tilt):
        return Stance.BALANCED
    if not math.isfinite(tilt) or not 0 <= tilt <= 1:
        raise ValueError("field tilt must be finite and in [0, 1], or missing")
    if tilt < low:
        return Stance.DEFENSIVE
    if tilt > high:
        return Stance.ATTACKING
    return Stance.BALANCED
