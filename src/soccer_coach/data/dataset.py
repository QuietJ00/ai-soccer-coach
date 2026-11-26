"""Whole-match splits and shared interval preprocessing (COSE361 ML 6 p.33).

Scoring and transition fits share these validation, feature and provenance rules.
Only training matches determine candidate workload cutoffs.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import numpy as np
import pandas as pd

from soccer_coach.data.statsbomb import (
    FATIGUE_SPLIT_SEED,
    FATIGUE_THRESHOLDS,
    calibrate_fatigue_thresholds,
    fatigue_training_matches,
)
from soccer_coach.mdp.spaces import N_STEPS, Action, Fatigue, Stance, State, SubType


def split_matches(table: pd.DataFrame) -> dict[str, list[int]]:
    """Reproduce #4's training membership, reserving ~15% each for validation/test."""
    ids = sorted(int(v) for v in table.match_id.unique())
    if len(ids) < 7:
        raise ValueError("at least seven whole matches are required for a 70/15/15 split")
    train = fatigue_training_matches(ids)
    shuffled = np.random.default_rng(FATIGUE_SPLIT_SEED).permutation(ids).tolist()
    remaining = [match for match in shuffled if match not in set(train)]
    boundary = len(remaining) // 2
    return {
        "train": train,
        "held_out": sorted(remaining[:boundary]),
        "test": sorted(remaining[boundary:]),
    }


def enum_value(enum: Any, value: Any) -> Any:
    return enum[value] if isinstance(value, str) else enum(int(value))


def enum_values(values: pd.Series, enum: type[IntEnum]) -> np.ndarray:
    """Normalize each distinct label once, accepting enum names and numeric codes."""
    codes = {value: int(enum_value(enum, value)) for value in values.unique()}
    return values.map(codes).to_numpy(dtype=int)


def state_action(row: Any) -> tuple[State, Action]:
    """Use shared State/Action types at the data/MDP boundary."""
    return (
        State(
            int(row.t),
            int(row.score_diff),
            int(row.subs_left),
            int(row.man_adv),
            enum_value(Fatigue, row.fatigue),
        ),
        Action(enum_value(Stance, row.stance_proxy), enum_value(SubType, row.sub_type)),
    )


def validate_intervals(
    table: pd.DataFrame,
    *,
    require_red_cards: bool = True,
    allow_exhausted_substitutions: bool = False,
) -> None:
    """Fail visibly on stale tables, missing states, or invalid event counts."""
    if not isinstance(table, pd.DataFrame):
        raise ValueError("intervals must be a pandas DataFrame")
    required = {
        "match_id",
        "team",
        "t",
        "score_diff",
        "subs_left",
        "man_adv",
        "fatigue",
        "stance_proxy",
        "sub_type",
        "xg_for",
        "xg_against",
        "goals_for",
        "goals_against",
        "red_cards_for",
        "red_cards_against",
    }
    if not require_red_cards:
        required -= {"red_cards_for", "red_cards_against"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"missing columns {sorted(missing)}; rebuild with data.statsbomb")
    if table.empty or table[list(required)].isna().any().any():
        raise ValueError("intervals must be nonempty without missing required values")
    if table.duplicated(["match_id", "team", "t"]).any():
        raise ValueError("duplicate (match_id, team, t)")
    for column in (
        "match_id",
        "t",
        "score_diff",
        "subs_left",
        "man_adv",
        "goals_for",
        "goals_against",
        "red_cards_for",
        "red_cards_against",
    ):
        if column not in required:
            continue
        values = table[column].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values != np.floor(values)).any():
            raise ValueError(f"{column} must contain finite integers")
    for column in (
        "xg_for",
        "xg_against",
        "goals_for",
        "goals_against",
        "red_cards_for",
        "red_cards_against",
    ):
        if column not in required:
            continue
        values = table[column].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{column} must be finite and nonnegative")
    fatigue = enum_values(table.fatigue, Fatigue)
    enum_values(table.stance_proxy, Stance)
    subs = enum_values(table.sub_type, SubType)
    valid = (
        table.t.between(0, N_STEPS - 1)
        & table.score_diff.between(-2, 2)
        & table.subs_left.between(0, 5)
        & table.man_adv.between(-1, 1)
        & (fatigue >= 0)
        & (fatigue <= 2)
    )
    if not valid.all():
        raise ValueError("state outside shared MDP space")
    if (
        not allow_exhausted_substitutions
        and ((table.subs_left == 0) & (subs != SubType.NONE)).any()
    ):
        raise ValueError("substitution label with no substitutions left")


def input_provenance(table: pd.DataFrame, *, include_frequencies: bool = False) -> dict[str, Any]:
    """Hash canonical scoring inputs before filtering, shared by all model families.

    Diagnostic/proxy-evidence columns do not affect fitting. Red counts are
    transition-only inputs, so Poisson records their separate fingerprint as
    well. This keeps the shared scoring hash comparable with red-free softmax
    tables without hiding changes to the fitted transition observations.
    """
    columns = [
        "match_id",
        "team",
        "t",
        "score_diff",
        "subs_left",
        "man_adv",
        "fatigue",
        "stance_proxy",
        "sub_type",
        "xg_for",
        "xg_against",
        "goals_for",
        "goals_against",
    ]
    if "fatigue_minutes" in table:
        columns.append("fatigue_minutes")

    def digest(names: list[str]) -> str:
        canonical = table[names].copy()
        for name, enum in (("fatigue", Fatigue), ("stance_proxy", Stance), ("sub_type", SubType)):
            canonical[name] = np.array([member.name for member in enum])[
                enum_values(canonical[name], enum)
            ]
        for name in set(names) - {"team", "fatigue", "stance_proxy", "sub_type"}:
            canonical[name] = canonical[name].astype(float)
        canonical = canonical.sort_values(["match_id", "team", "t"])
        return hashlib.sha256(
            canonical.to_csv(index=False, lineterminator="\n").encode()
        ).hexdigest()

    result = {"input_sha256": digest(columns), "input_sha256_columns": columns}
    if include_frequencies:
        frequency_columns = [*columns, "red_cards_for", "red_cards_against"]
        result.update(
            frequency_input_sha256=digest(frequency_columns),
            frequency_input_sha256_columns=frequency_columns,
        )
    return result


def design_matrix(table: pd.DataFrame, *, feature_set: str = "full") -> np.ndarray:
    """Vectorized reference coding, identical to transition_model.features(s,a)."""
    if feature_set not in ("full", "state_only"):
        raise ValueError("feature_set must be full or state_only")
    fatigue = enum_values(table.fatigue, Fatigue)
    stance = enum_values(table.stance_proxy, Stance)
    sub = enum_values(table.sub_type, SubType)
    if feature_set == "state_only":
        stance = np.full(len(table), Stance.BALANCED)
        sub = np.full(len(table), SubType.NONE)
    fatigue = np.maximum(0, fatigue - (sub != SubType.NONE))
    return np.column_stack(
        (
            np.ones(len(table)),
            stance == Stance.DEFENSIVE,
            stance == Stance.ATTACKING,
            sub == SubType.LIKE_FOR_LIKE,
            sub == SubType.ATTACKING,
            sub == SubType.DEFENSIVE,
            table.score_diff == -2,
            table.score_diff == -1,
            table.score_diff == 1,
            table.score_diff == 2,
            table.man_adv == -1,
            table.man_adv == 1,
            fatigue == Fatigue.MID,
            fatigue == Fatigue.HIGH,
            table.t >= N_STEPS // 2,
        )
    )


def fatigue_observations(table: pd.DataFrame) -> tuple[list[tuple[int, int, int, int]], int]:
    """Pair adjacent snapshots within teams; preserve first-seen group ordering."""
    groups = table.groupby(["match_id", "team"], sort=False).ngroup().to_numpy()
    order = np.lexsort((table.t.to_numpy(), groups))
    rows = table.iloc[order]
    times = rows.t.to_numpy()
    adjacent = (groups[order][1:] == groups[order][:-1]) & (times[1:] == times[:-1] + 1)
    fatigue = enum_values(rows.fatigue, Fatigue)
    subs = enum_values(rows.sub_type, SubType) != SubType.NONE
    current, observed = fatigue[:-1][adjacent], fatigue[1:][adjacent]
    sub = subs[:-1][adjacent].astype(int)
    base = np.maximum(0, current - sub)
    target = np.clip(observed, base, np.minimum(2, base + 1))
    observations = np.column_stack((current, times[:-1][adjacent] >= N_STEPS // 2, sub, target))
    return [tuple(row) for row in observations.tolist()], int(np.count_nonzero(target != observed))


def red_observations(table: pd.DataFrame) -> np.ndarray:
    """Categorical net dismissals: (none, us, them), independent of clipped man_adv."""
    delta = np.sign(table.red_cards_against.to_numpy() - table.red_cards_for.to_numpy())
    return np.where(delta == -1, 1, np.where(delta == 1, 2, 0)).astype(int)


def goal_counts(table: pd.DataFrame) -> np.ndarray:
    return table[["goals_for", "goals_against"]].to_numpy(dtype=float)


def with_fatigue(table: pd.DataFrame, thresholds: tuple[float, float] | None) -> pd.DataFrame:
    """Apply fixed, training-selected workload boundaries (boundary enters higher bin)."""
    result = table.copy()
    if thresholds is not None:
        low, high = thresholds
        if not 0 < low < high:
            raise ValueError("fatigue thresholds must satisfy 0 < low < high")
        codes = np.searchsorted(thresholds, result.fatigue_minutes.to_numpy(), side="right")
        result["fatigue"] = np.array([member.name for member in Fatigue])[codes]
    return result


@dataclass(frozen=True)
class PreparedIntervals:
    """Validated inputs and training-only preprocessing choices shared by both fits."""

    table: pd.DataFrame
    split: dict[str, list[int]]
    cutoffs: list[tuple[float, float] | None]
    provenance: dict[str, Any]
    excluded: int


def prepare_intervals(table: pd.DataFrame, *, require_red_cards: bool = True) -> PreparedIntervals:
    """Validate/hash before excluding unrepresentable exhausted-substitution rows."""
    validate_intervals(
        table, require_red_cards=require_red_cards, allow_exhausted_substitutions=True
    )
    provenance = input_provenance(table, include_frequencies=require_red_cards)
    invalid = (table.subs_left == 0) & (enum_values(table.sub_type, SubType) != SubType.NONE)
    table = table.loc[~invalid].copy()
    if table.empty:
        raise ValueError("intervals must be nonempty after excluding exhausted substitutions")
    split = split_matches(table)
    cutoffs = [None]
    if "fatigue_minutes" in table:
        if not np.isfinite(table.fatigue_minutes.to_numpy(dtype=float)).all():
            raise ValueError("fatigue_minutes must be finite")
        cutoffs = list(
            dict.fromkeys(
                [
                    calibrate_fatigue_thresholds(table, split["train"]),
                    FATIGUE_THRESHOLDS,
                ]
            )
        )
    return PreparedIntervals(table, split, cutoffs, provenance, int(invalid.sum()))


def toy_goal_rates(table: pd.DataFrame) -> np.ndarray:
    """Batch the public toy baseline's multiplicative rates without row objects."""
    from soccer_coach.mdp.toy_model import ToyTransitionModel

    p = ToyTransitionModel().params
    stance = enum_values(table.stance_proxy, Stance)
    sub = enum_values(table.sub_type, SubType)
    fatigue = np.maximum(0, enum_values(table.fatigue, Fatigue) - (sub != SubType.NONE))
    man, score = table.man_adv.to_numpy(), table.score_diff.to_numpy()
    us = (
        p.base_rate
        * np.array([p.stance_us[v] for v in Stance])[stance]
        * np.maximum(0.2, 1 + p.man_adv_us * man)
        * np.array([p.fatigue_us[v] for v in Fatigue])[fatigue]
        * np.array([p.sub_us[v] for v in SubType])[sub]
    )
    them = (
        p.base_rate
        * np.array([p.stance_them[v] for v in Stance])[stance]
        * np.maximum(0.2, 1 + p.score_effect_them * score)
        * np.maximum(0.2, 1 - p.man_adv_them * man)
        * np.array([p.fatigue_them[v] for v in Fatigue])[fatigue]
        * np.array([p.sub_them[v] for v in SubType])[sub]
    )
    return np.column_stack((us, them))
