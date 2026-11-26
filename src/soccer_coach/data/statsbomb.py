"""StatsBomb Open Data -> 5-minute observations (COSE361 ML p.34-35).

One row per (match_id, team, t), 18 rows per team, with columns:
    match_id, team, t, score_diff, subs_left, man_adv,
    xg_for, xg_against, goals_for, goals_against,
    sub_type, stance_proxy, fatigue, fatigue_minutes, sub_position_missing,
    final_third_passes_for, final_third_passes_against, field_tilt,
    formation, starting_formation, attacking_players, starting_attacking_players,
    formation_missing, formation_count_source, red_cards_for, red_cards_against

The state counts and fatigue describe the instant BEFORE the interval.
Goals/xG describe its events. Periods 3+ (extra time/shootouts) are excluded;
first-half stoppage events belong to t=8 and second-half stoppage to t=17.
Period order distinguishes first-half stoppage from second-half events at the
same nominal minute, keeping outcomes aligned with the next state snapshot.

Fatigue is the mean regulation minutes played by the active outfield players
(normally ten; fewer after dismissals), retained as diagnostic fatigue_minutes.
The dataset builder uses its training-match terciles as LOW/MID/HIGH cutoffs;
held-out/test observations do not enter that calculation (ML p.33). These are
relative workload labels, NOT measured physiological fatigue. Standalone event
conversion defaults to 40/70 minutes; explicit cutoffs bypass calibration.
Goalkeepers are excluded. Any later predictive tuning belongs on held-out data.
Missing Starting XI is an error rather than silently inventing fatigue.

Substitution labels compare outgoing/incoming position lines. Stance compares
the formation known at the interval start with the team's own kickoff shape:
more attacking players -> ATTACKING, fewer -> DEFENSIVE, equal -> BALANCED.
Starting XI/Tactical Shift supply formation codes and attacking-role counts;
only periods 1/2 are used. Boundary-time shifts apply to the new interval.
Field tilt and pass counts are diagnostic only, never stance labels. Formation
changes respond to score/time, so #6 must still control for score_diff and t;
these observations do not establish causal tactical effects. See data/proxies.py
for parsing, role counts, missing-data flags, and digit fallback limitations. Multiple
substitutions reduce subs_left by their actual player count; a later model's
single-substitution action is an approximation. Raw events remain cached for #5.
Exceptional counts beyond the competition limit (e.g. concussion replacements)
are retained in metadata; subs_left is floored at zero, since the shared State
cannot represent an extra concussion allowance. No medical reason is inferred.

Local JSON caches are read before importing statsbombpy, so repeat runs need
neither network nor credentials. CSV plus a metadata JSON require no new extras.
Source/attribution: https://github.com/statsbomb/open-data (StatsBomb Open Data).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from soccer_coach.data.proxies import (
    aggregate_substitutions,
    completed_final_third_pass,
    interval_formations,
    stance_from_formation,
    substitution_changes,
)
from soccer_coach.mdp.spaces import MAX_SUBS, N_STEPS, Fatigue, clip_score_diff

FATIGUE_THRESHOLDS = (40.0, 70.0)
FATIGUE_SPLIT_SEED = 42
TRAIN_FRACTION = 0.7
COLUMNS = [
    "match_id",
    "team",
    "t",
    "score_diff",
    "subs_left",
    "man_adv",
    "xg_for",
    "xg_against",
    "goals_for",
    "goals_against",
    "sub_type",
    "stance_proxy",
    "fatigue",
    "fatigue_minutes",
    "sub_position_missing",
    "final_third_passes_for",
    "final_third_passes_against",
    "field_tilt",
    "formation",
    "starting_formation",
    "attacking_players",
    "starting_attacking_players",
    "formation_missing",
    "formation_count_source",
    "red_cards_for",
    "red_cards_against",
]


@dataclass(frozen=True)
class Competition:
    """Explicit regulation-time player substitution limit, excluding extra time."""

    competition_id: int
    season_id: int
    substitution_limit: int

    def __post_init__(self) -> None:
        if not 0 <= self.substitution_limit <= MAX_SUBS:
            raise ValueError(f"substitution_limit must be in 0..{MAX_SUBS}")


DEFAULT_COMPETITIONS = (
    Competition(43, 3, 3),  # FIFA World Cup 2018
    Competition(43, 106, 5),  # FIFA World Cup 2022
    Competition(55, 43, 5),  # UEFA Euro 2020 (played in 2021)
    Competition(55, 282, 5),  # UEFA Euro 2024
)


def _records(value: Any) -> list[dict[str, Any]]:
    """statsbombpy's JSON endpoints return ID-keyed dicts, not DataFrames."""
    return list(value.values()) if isinstance(value, Mapping) else list(value)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


class StatsBombCache:
    """Cache unflattened open-data JSON; ``client`` permits network-free fixtures."""

    def __init__(self, root: str | Path = "data/raw", client: Any = None) -> None:
        self.root = Path(root)
        self._client = client

    def _get(self, relative: str, fetch: Callable[[Any], Any]) -> list[dict[str, Any]]:
        path = self.root / relative
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        if self._client is None:
            from statsbombpy import sb

            self._client = sb
        records = _records(fetch(self._client))
        _write_json(path, records)
        return records

    def competitions(self) -> list[dict[str, Any]]:
        return self._get("competitions.json", lambda sb: sb.competitions(fmt="json", creds={}))

    def matches(self, competition: Competition) -> list[dict[str, Any]]:
        return self._get(
            f"matches/{competition.competition_id}/{competition.season_id}.json",
            lambda sb: sb.matches(
                competition.competition_id, competition.season_id, fmt="json", creds={}
            ),
        )

    def events(self, match_id: int) -> list[dict[str, Any]]:
        return self._get(
            f"events/{match_id}.json", lambda sb: sb.events(match_id, fmt="json", creds={})
        )


def _name(value: Any) -> str:
    return value.get("name", "") if isinstance(value, Mapping) else str(value or "")


def _minute(event: Mapping[str, Any]) -> float:
    return float(event.get("minute", 0)) + float(event.get("second", 0)) / 60


def _clock(event: Mapping[str, Any]) -> tuple[int, float, int]:
    return int(event["period"]), _minute(event), int(event.get("index", 0))


def _bin(event: Mapping[str, Any]) -> int:
    minute = _minute(event)
    first = 0 if event["period"] == 1 else N_STEPS // 2
    last = N_STEPS // 2 - 1 if event["period"] == 1 else N_STEPS - 1
    return max(first, min(last, int(minute // 5)))


def _red(event: Mapping[str, Any]) -> bool:
    return any(
        _name(event.get(key, {}).get("card")) in {"Red Card", "Second Yellow"}
        for key in ("foul_committed", "bad_behaviour")
    )


def fatigue_level(
    mean_minutes: float, thresholds: tuple[float, float] = FATIGUE_THRESHOLDS
) -> Fatigue:
    """Discretize the proxy; boundaries enter the higher bin."""
    low, high = thresholds
    if not 0 < low < high:
        raise ValueError("fatigue thresholds must satisfy 0 < low < high")
    return (
        Fatigue.LOW
        if mean_minutes < low
        else (Fatigue.MID if mean_minutes < high else Fatigue.HIGH)
    )


def fatigue_training_matches(match_ids: Sequence[int]) -> list[int]:
    """Choose whole training matches, independent of observations (ML p.33).

    Later train/held-out/test splitting must preserve this training membership.
    The remaining matches are reserved for held-out/test; no labels are inspected.
    """
    ids = sorted(set(match_ids))
    if not ids:
        return []
    shuffled = np.random.default_rng(FATIGUE_SPLIT_SEED).permutation(ids)
    return sorted(int(match) for match in shuffled[: max(1, int(TRAIN_FRACTION * len(ids)))])


def calibrate_fatigue_thresholds(
    table: pd.DataFrame, training_match_ids: Sequence[int]
) -> tuple[float, float]:
    """Fit workload terciles using ONLY training matches (ML p.33)."""
    minutes = table.loc[table.match_id.isin(training_match_ids), "fatigue_minutes"]
    if minutes.empty:
        raise ValueError("fatigue calibration requires training observations")
    low, high = (float(value) for value in minutes.quantile([1 / 3, 2 / 3]))
    if not np.isfinite([low, high]).all() or not 0 < low < high:
        raise ValueError("training fatigue terciles must be finite and satisfy 0 < low < high")
    return low, high


def _lineup(events: Sequence[dict[str, Any]], team: str) -> dict[int, tuple[float, bool]]:
    for event in events:
        if _name(event.get("type")) == "Starting XI" and _name(event.get("team")) == team:
            lineup = event.get("tactics", {}).get("lineup", [])
            if not lineup:
                break
            return {
                player["player"]["id"]: (0.0, _name(player["position"]) == "Goalkeeper")
                for player in lineup
            }
    raise ValueError(f"missing Starting XI for {team}")


def events_to_intervals(
    events: Sequence[dict[str, Any]],
    *,
    match_id: int,
    teams: tuple[str, str],
    substitution_limit: int = MAX_SUBS,
    fatigue_thresholds: tuple[float, float] = FATIGUE_THRESHOLDS,
) -> pd.DataFrame:
    """Pure event aggregation with pre-interval State semantics (MDP p.29, 36).

    Own Goal Against is authoritative when both own-goal perspectives exist;
    an unpaired Own Goal For is also counted. Neither invents an xG value.
    Dismissals are deduplicated by player; yellow cards do not change manpower.
    Red-card counts retain actual on-field dismissals, including t=17, even
    when the state man_adv is clipped. Bench cards do not enter these counts.
    """
    Competition(0, 0, substitution_limit)
    fatigue_level(0, fatigue_thresholds)
    if len(set(teams)) != 2:
        raise ValueError("exactly two distinct team names are required")
    ordered = sorted((e for e in events if e.get("period") in (1, 2)), key=_clock)
    active = {team: _lineup(ordered, team) for team in teams}
    card_active = {team: set(players) for team, players in active.items()}
    red_cards = {team: [0] * N_STEPS for team in teams}
    starting_formations, formations = interval_formations(ordered, teams)
    goals = {team: [0] * N_STEPS for team in teams}
    xg = {team: [0.0] * N_STEPS for team in teams}
    substitutions = {team: [0] * N_STEPS for team in teams}
    line_changes: dict[str, list[list[int]]] = {
        team: [[] for _ in range(N_STEPS)] for team in teams
    }
    missing_positions = {team: [0] * N_STEPS for team in teams}
    final_third_passes = {team: [0] * N_STEPS for team in teams}
    changes = substitution_changes(ordered)
    goal_events: dict[int, str] = {}
    own_against = {
        (e["period"], _minute(e), _name(e.get("team")))
        for e in ordered
        if _name(e.get("type")) == "Own Goal Against"
    }
    for i, event in enumerate(ordered):
        team = _name(event.get("team"))
        if team not in teams:
            continue
        other = teams[1] if team == teams[0] else teams[0]
        kind, t = _name(event.get("type")), _bin(event)
        scorer = None
        if kind == "Shot":
            xg[team][t] += float(event.get("shot", {}).get("statsbomb_xg", 0))
            if _name(event.get("shot", {}).get("outcome")) == "Goal":
                scorer = team
        elif kind == "Own Goal Against":
            scorer = other
        elif kind == "Own Goal For" and (event["period"], _minute(event), other) not in own_against:
            scorer = team
        if scorer is not None:
            goals[scorer][t] += 1
            goal_events[i] = scorer
        if kind == "Substitution":
            substitutions[team][t] += 1
            change, missing = changes[i]
            line_changes[team][t].append(change)
            missing_positions[team][t] += int(missing)
            card_active[team].discard(event["player"]["id"])
            card_active[team].add(event["substitution"]["replacement"]["id"])
        player = event.get("player", {}).get("id")
        if _red(event) and player in card_active[team]:
            red_cards[team][t] += 1
            card_active[team].remove(player)
        if completed_final_third_pass(event):
            final_third_passes[team][t] += 1

    score = dict.fromkeys(teams, 0)
    used = dict.fromkeys(teams, 0)
    dismissed: dict[str, set[int]] = {team: set() for team in teams}
    rows = []
    cursor = 0
    for t in range(N_STEPS):
        # Use the same clamped bins as observation counts so anomalous clocks
        # cannot update the state before their goals/substitutions are observed.
        while cursor < len(ordered) and _bin(ordered[cursor]) < t:
            event = ordered[cursor]
            team = _name(event.get("team"))
            if team in teams:
                if cursor in goal_events:
                    score[goal_events[cursor]] += 1
                player = event.get("player", {}).get("id")
                if _name(event.get("type")) == "Substitution":
                    used[team] += 1
                    if player not in active[team]:
                        raise ValueError(f"match {match_id}: substituted player is not active")
                    _, keeper = active[team].pop(player)
                    replacement = event["substitution"]["replacement"]["id"]
                    elapsed = min(_minute(event), 45 if event["period"] == 1 else 90)
                    active[team][replacement] = (elapsed, keeper)
                if _name(event.get("type")) == "Tactical Shift":
                    for item in event.get("tactics", {}).get("lineup", []):
                        identity = item["player"]["id"]
                        if identity in active[team]:
                            entry, _ = active[team][identity]
                            active[team][identity] = (
                                entry,
                                _name(item["position"]) == "Goalkeeper",
                            )
                if _red(event) and player in active[team]:
                    dismissed[team].add(player)
                    active[team].pop(player)
            cursor += 1
        for team, other in (teams, teams[::-1]):
            current, starting = formations[team][t], starting_formations[team]
            minutes = [max(0.0, t * 5 - entry) for entry, gk in active[team].values() if not gk]
            if not minutes:
                raise ValueError(f"no active outfield players for {team}")
            passes_for, passes_against = final_third_passes[team][t], final_third_passes[other][t]
            tilt = (
                passes_for / (passes_for + passes_against)
                if passes_for + passes_against
                else np.nan
            )
            rows.append(
                {
                    "match_id": match_id,
                    "team": team,
                    "t": t,
                    "score_diff": clip_score_diff(score[team] - score[other]),
                    "subs_left": max(0, substitution_limit - used[team]),
                    "man_adv": max(-1, min(1, len(dismissed[other]) - len(dismissed[team]))),
                    "xg_for": xg[team][t],
                    "xg_against": xg[other][t],
                    "goals_for": goals[team][t],
                    "goals_against": goals[other][t],
                    "sub_type": aggregate_substitutions(line_changes[team][t]).name,
                    "stance_proxy": stance_from_formation(current, starting).name,
                    "fatigue": fatigue_level(sum(minutes) / len(minutes), fatigue_thresholds).name,
                    "fatigue_minutes": sum(minutes) / len(minutes),
                    "sub_position_missing": missing_positions[team][t],
                    "final_third_passes_for": passes_for,
                    "final_third_passes_against": passes_against,
                    "field_tilt": tilt,
                    "formation": current.code if current else None,
                    "starting_formation": starting.code if starting else None,
                    "attacking_players": current.attackers if current else None,
                    "starting_attacking_players": starting.attackers if starting else None,
                    "formation_missing": int(current is None or starting is None),
                    "formation_count_source": current.count_source if current else "missing",
                    "red_cards_for": red_cards[team][t],
                    "red_cards_against": red_cards[other][t],
                }
            )
    table = pd.DataFrame(rows, columns=COLUMNS)
    table.attrs.update(
        substitution_limit=substitution_limit,
        fatigue_thresholds=fatigue_thresholds,
        observed_substitutions={team: sum(counts) for team, counts in substitutions.items()},
    )
    return table


def build_intervals(
    cache: StatsBombCache,
    competitions: Sequence[Competition] = DEFAULT_COMPETITIONS,
    *,
    fatigue_thresholds: tuple[float, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Retain per-match competition and rule metadata for later estimation."""
    available = {(c["competition_id"], c["season_id"]): c for c in cache.competitions()}
    frames, matches = [], []
    seen: set[int] = set()
    for competition in competitions:
        key = (competition.competition_id, competition.season_id)
        if key not in available:
            raise ValueError(f"competition/season {key} is not available in open data")
        for match in sorted(cache.matches(competition), key=lambda m: m["match_id"]):
            match_id = match["match_id"]
            if match_id in seen:
                continue
            teams = (match["home_team"]["home_team_name"], match["away_team"]["away_team_name"])
            frames.append(
                events_to_intervals(
                    cache.events(match_id),
                    match_id=match_id,
                    teams=teams,
                    substitution_limit=competition.substitution_limit,
                    fatigue_thresholds=fatigue_thresholds or FATIGUE_THRESHOLDS,
                )
            )
            seen.add(match_id)
            matches.append(
                {
                    "match_id": match_id,
                    **asdict(competition),
                    "teams": teams,
                    "observed_substitutions": frames[-1].attrs["observed_substitutions"],
                }
            )
    table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
    training = fatigue_training_matches(list(seen))
    fatigue_training = training if fatigue_thresholds is None else []
    if fatigue_thresholds is None:
        fatigue_thresholds = calibrate_fatigue_thresholds(table, training)
    table["fatigue"] = [
        fatigue_level(minutes, fatigue_thresholds).name for minutes in table.fatigue_minutes
    ]
    table.attrs["fatigue_thresholds"] = fatigue_thresholds
    metadata = {
        "source": "StatsBomb Open Data: https://github.com/statsbomb/open-data",
        "matches": matches,
        "match_count": len(matches),
        "interval_count": len(table),
        "fatigue_thresholds_minutes": fatigue_thresholds,
        "fatigue_calibration": {
            "method": "training_match_terciles" if fatigue_training else "explicit_thresholds",
            "training_match_ids": fatigue_training,
            "split_seed": FATIGUE_SPLIT_SEED,
            "train_fraction": TRAIN_FRACTION,
        },
        "stoppage_intervals": {"first_half": 8, "second_half": 17},
        "excluded_periods": [3, 4, 5],
        "action_labels": "position-line changes and formation changes from own kickoff baseline",
        "substitution_proxy": {
            "multiple_substitutions": "sign of summed signed line changes; zero -> LIKE_FOR_LIKE",
            "missing_position_count": int(table.sub_position_missing.sum()),
            "missing_position_fallback": "neutral line change, counted in sub_position_missing",
        },
        "stance_proxy": {
            "method": "formation_attacking_roles_relative_to_own_kickoff",
            "timing": "interval start, including boundary-time Tactical Shifts; periods 1/2 only",
            "attacking_roles": "forwards, wingers, attacking midfielders",
            "missing_formation_rows": int(table.formation_missing.sum()),
            "missing_formation_fallback": "BALANCED, flagged in formation_missing",
            "count_sources": table.formation_count_source.value_counts().to_dict(),
            "field_tilt": "diagnostic only; never used to label stance",
        },
    }
    return table, metadata


def _competition_argument(value: str) -> Competition:
    try:
        competition, season, limit = map(int, value.split(":"))
        return Competition(competition, season, limit)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "expected COMPETITION_ID:SEASON_ID:SUB_LIMIT (0..5)"
        ) from error


def main(argv: Sequence[str] | None = None) -> None:
    """Run with --competition ID:SEASON:LIMIT to add to the four defaults."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/intervals.csv"))
    parser.add_argument("--competition", type=_competition_argument, action="append", default=[])
    parser.add_argument(
        "--fatigue-thresholds",
        nargs=2,
        type=float,
        help="explicit LOW/MID boundaries in minutes (default: training-match terciles)",
    )
    args = parser.parse_args(argv)
    table, metadata = build_intervals(
        StatsBombCache(args.raw_dir),
        (*DEFAULT_COMPETITIONS, *args.competition),
        fatigue_thresholds=tuple(args.fatigue_thresholds) if args.fatigue_thresholds else None,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    _write_json(args.output.with_suffix(".metadata.json"), metadata)
    print(f"{metadata['match_count']} matches, {len(table)} team-intervals -> {args.output}")


if __name__ == "__main__":
    main()
