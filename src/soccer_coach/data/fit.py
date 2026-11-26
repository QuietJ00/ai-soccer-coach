"""Train/tune/evaluate the data TransitionModel (COSE361 ML lecture 6 p.33).

Usage: python -m soccer_coach.data.fit --input data/processed/intervals.csv
Add --prior toy for Gaussian MAP anchored on toy stance/sub log multipliers;
this writes params_hybrid.json and REPORT_HYBRID.md without replacing params.json.
Requires the data extra only while fitting. The CSV must include direct red-card
counts from the current statsbomb builder; no network is used by this command.
Training membership exactly matches statsbomb.fatigue_training_matches (seed 42).
Remaining matches are split held-out/test. Whole matches keep both perspectives
and adjacent intervals together. Fit on train only; held-out selects settings;
test is scored once after selection, without refitting or preprocessing leakage.

Fatigue thresholds (train terciles versus fixed 40/70) are selected by HELD-OUT
GOAL likelihood, comparable across discretizations. For the selected goal model,
k is selected by held-out conditional fatigue+red likelihood. Unobserved final
fatigue transitions (t=17), or gaps in an input table, never invent labels. Large
observed fatigue jumps are projected to the nearest toy-compatible one-step
state; their count is reported. Net red counts use every interval, including
terminal ones; equal simultaneous reds cancel. Multiple substitutions in a row
remain one action, an explicit approximation to the shared MDP contract.
"""

from __future__ import annotations

import argparse
import hashlib
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from soccer_coach.data.estimation import (
    fit_poisson,
    laplace_probabilities,
    poisson_log_likelihood,
)
from soccer_coach.data.priors import toy_prior_means
from soccer_coach.data.statsbomb import (
    FATIGUE_SPLIT_SEED,
    FATIGUE_THRESHOLDS,
    calibrate_fatigue_thresholds,
    fatigue_level,
    fatigue_training_matches,
)
from soccer_coach.data.transition_model import (
    DEFAULT_PARAMS,
    FEATURE_NAMES,
    DataTransitionModel,
    fatigue_support,
    features,
)
from soccer_coach.mdp.spaces import (
    N_STEPS,
    Action,
    Fatigue,
    Stance,
    State,
    SubType,
    initial_state,
)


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


def _enum(enum: Any, value: Any) -> Any:
    return enum[value] if isinstance(value, str) else enum(int(value))


def state_action(row: Any) -> tuple[State, Action]:
    """Use shared State/Action types at the data/MDP boundary."""
    return (
        State(
            int(row.t),
            int(row.score_diff),
            int(row.subs_left),
            int(row.man_adv),
            _enum(Fatigue, row.fatigue),
        ),
        Action(_enum(Stance, row.stance_proxy), _enum(SubType, row.sub_type)),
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
    for row in table.itertuples():
        state, action = state_action(row)
        if not (
            0 <= state.t < N_STEPS
            and -2 <= state.score_diff <= 2
            and 0 <= state.subs_left <= 5
            and -1 <= state.man_adv <= 1
        ):
            raise ValueError("state outside shared MDP space")
        if (
            not allow_exhausted_substitutions
            and state.subs_left == 0
            and action.sub is not SubType.NONE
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
            canonical[name] = canonical[name].map(lambda value, enum=enum: _enum(enum, value).name)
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


def association_direction(value: float, reference: float) -> str:
    """Describe exact reference effects without assigning a spurious direction."""
    return "higher" if value > reference else "lower" if value < reference else "unchanged"


def design_matrix(table: pd.DataFrame, *, feature_set: str = "full") -> np.ndarray:
    if feature_set not in ("full", "state_only"):
        raise ValueError("feature_set must be full or state_only")
    return np.stack(
        [
            features(*state_action(row), include_actions=feature_set == "full")
            for row in table.itertuples()
        ]
    )


def _fit_coefficients(
    x: np.ndarray,
    targets: np.ndarray,
    goals: np.ndarray,
    *,
    target: str,
    l2: float,
    prior_means: np.ndarray | None = None,
) -> tuple[list[np.ndarray], list[float]]:
    """Poisson MLE/MAP (lectures 6/7), with training-only xG calibration.

    Unused columns retain their prior means when l2>0 (zero in the old path).
    """
    active = np.any(x != 0, axis=0)
    reduced = x if active.all() else x[:, active]
    coefficients, scales = [], []
    for side in range(2):
        y = targets[:, side]
        centre = np.zeros(x.shape[1]) if prior_means is None else prior_means[side]
        coef = centre.copy() if l2 > 0 else np.zeros(x.shape[1])
        coef[active] = fit_poisson(reduced, y, l2=l2, prior_mean=centre[active])
        scale = 1.0
        if target == "xg":
            if y.sum() <= 0:
                raise ValueError("xG calibration requires positive training xG totals")
            scale = max(1e-12, float(goals[:, side].sum() / y.sum()))
            coef[0] += math.log(scale)
        coefficients.append(coef)
        scales.append(scale)
    return coefficients, scales


def bootstrap_coefficients(
    training: pd.DataFrame,
    model: DataTransitionModel,
    *,
    bootstrap: int = 200,
    seed: int = FATIGUE_SPLIT_SEED,
) -> dict[str, Any]:
    """Match-cluster percentile CIs for exp(beta), conditional on selected settings.

    Sample N whole train matches N times with replacement in each replicate;
    retain both team perspectives and all intervals, including multiplicity.
    Only numpy is used for resampling, refitting and percentile calculations.
    Preprocessing cutoffs, target and L2 stay fixed (ML 6 p.33); xG calibration
    is re-estimated within each replicate. These are observational, regularized
    associations, not causal effects or post-selection coverage guarantees.
    """
    if not isinstance(bootstrap, (int, np.integer)) or bootstrap < 1:
        raise ValueError("bootstrap must be a positive integer")
    validate_intervals(training)
    training = training.sort_values(["match_id", "team", "t"])
    feature_set = model.metadata.get("feature_set", "full")
    x = design_matrix(training, feature_set=feature_set)
    target, l2 = model.metadata["target"], model.metadata["l2"]
    prior_options = (
        {"prior_means": np.asarray(model.metadata["prior_means"], dtype=float)}
        if model.metadata.get("prior") == "toy"
        else {}
    )
    targets = training[[f"{target}_for", f"{target}_against"]].to_numpy(dtype=float)
    goals = _goals(training)
    ids = training.match_id.to_numpy()
    clusters = [np.flatnonzero(ids == match) for match in np.unique(ids)]
    rng = np.random.default_rng(seed)
    draws = np.empty((bootstrap, 2, len(FEATURE_NAMES)))
    for b in range(bootstrap):
        sampled = rng.integers(len(clusters), size=len(clusters))
        indices = np.concatenate([clusters[index] for index in sampled])
        coefficients, _ = _fit_coefficients(
            x[indices], targets[indices], goals[indices], target=target, l2=l2, **prior_options
        )
        draws[b] = np.exp(coefficients)
    lower, upper = np.percentile(draws, [2.5, 97.5], axis=0)
    names = [name for name, column in zip(FEATURE_NAMES, x.T, strict=True) if column.any()]
    return {
        "replicates": bootstrap,
        "seed": seed,
        "unit": "match",
        "method": "percentile",
        "confidence_level": 0.95,
        "conditional_on_selected_settings": True,
        "coefficient_ci": {
            name: {
                side: [float(lower[j, i]), float(upper[j, i])]
                for j, side in enumerate(("for", "against"))
            }
            for i, name in enumerate(FEATURE_NAMES)
            if name in names
        },
        "unobserved_features": [
            name
            for name in FEATURE_NAMES
            if name not in names
            and (feature_set == "full" or not name.startswith(("stance:", "sub:")))
        ],
    }


def fatigue_observations(table: pd.DataFrame) -> tuple[list[tuple[int, int, int, int]], int]:
    """Pair only adjacent snapshots of the SAME match and team; project large jumps."""
    observations, projected = [], 0
    for _, group in table.groupby(["match_id", "team"], sort=False):
        rows = list(group.sort_values("t").itertuples())
        for row, nxt in zip(rows, rows[1:], strict=False):
            if nxt.t != row.t + 1:
                continue
            state, action = state_action(row)
            sub = action.sub is not SubType.NONE
            support = fatigue_support(int(state.fatigue), sub)
            observed = int(_enum(Fatigue, nxt.fatigue))
            target = min(support, key=lambda level: abs(level - observed))
            projected += target != observed
            observations.append((int(state.fatigue), int(state.t >= 9), int(sub), target))
    return observations, int(projected)


def red_observations(table: pd.DataFrame) -> np.ndarray:
    """Categorical net dismissals: (none, us, them), independent of clipped man_adv."""
    delta = np.sign(table.red_cards_against.to_numpy() - table.red_cards_for.to_numpy())
    return np.where(delta == -1, 1, np.where(delta == 1, 2, 0)).astype(int)


def fit_frequencies(table: pd.DataFrame, k: float) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Frequency MLE + Laplace smoothing (ML p.34-36), followed by support masking."""
    observations, projected = fatigue_observations(table)
    counts = np.zeros((3, 2, 2, 3))
    for f, half, sub, target in observations:
        counts[f, half, sub, target] += 1
    probabilities = np.zeros_like(counts)
    for f in range(3):
        for half in range(2):
            for sub in range(2):
                distribution = laplace_probabilities(counts[f, half, sub], k)
                support = list(fatigue_support(f, bool(sub)))
                distribution[[n for n in range(3) if n not in support]] = 0
                if distribution.sum() == 0:  # empty unsmoothed cell: stay at original fatigue
                    distribution[f] = 1
                probabilities[f, half, sub] = distribution / distribution.sum()
    reds = laplace_probabilities(np.bincount(red_observations(table), minlength=3), k)
    return (
        probabilities,
        reds,
        {"fatigue_pairs": len(observations), "projected_fatigue_pairs": projected},
    )


def frequency_log_likelihood(model: DataTransitionModel, table: pd.DataFrame) -> float:
    """Mean joint conditional fatigue+net-red LL on rows with adjacent fatigue labels."""
    observations, _ = fatigue_observations(table)
    # Score reds on ALL intervals; fatigue on observable pairs. Sum means gives
    # equal weight per factor without silently dropping terminal dismissals.
    fatigue_logs = [
        math.log(max(1e-300, model.fatigue_probabilities[index])) for index in observations
    ]
    red_logs = np.log(np.maximum(1e-300, model.red_probabilities[red_observations(table)]))
    return float(np.mean(fatigue_logs) if fatigue_logs else 0) + float(red_logs.mean())


def fit_model(
    table: pd.DataFrame,
    *,
    target: str = "xg",
    l2: float = 1.0,
    k: float = 1.0,
    feature_set: str = "full",
    prior: str = "zero",
) -> DataTransitionModel:
    """Fit on one training set; xG calibration uses ONLY its goal/xG totals."""
    validate_intervals(table)
    if target not in ("xg", "goals"):
        raise ValueError("target must be xg or goals")
    if prior not in ("zero", "toy") or (prior == "toy" and feature_set != "full"):
        raise ValueError("prior must be zero or toy; toy prior requires full action features")
    means = toy_prior_means() if prior == "toy" else None
    x = design_matrix(table, feature_set=feature_set)
    coefficients, scales = _fit_coefficients(
        x,
        table[[f"{target}_for", f"{target}_against"]].to_numpy(dtype=float),
        _goals(table),
        target=target,
        l2=l2,
        prior_means=means,
    )
    fatigue, reds, counts = fit_frequencies(table, k)
    return DataTransitionModel(
        *coefficients,
        fatigue,
        reds,
        metadata={
            "feature_set": feature_set,
            "target": target,
            "l2": l2,
            "smoothing_k": k,
            "xg_calibration": scales,
            **(
                {"prior": "toy", "alpha_prior": l2, "prior_means": means.tolist()}
                if prior == "toy"
                else {}
            ),
            **counts,
        },
    )


def predict_rates(model: DataTransitionModel, table: pd.DataFrame) -> np.ndarray:
    x = design_matrix(table, feature_set=model.metadata.get("feature_set", "full"))
    return np.exp(np.clip(x @ np.stack((model.coef_for, model.coef_against), axis=1), -30, 30))


def _goals(table: pd.DataFrame) -> np.ndarray:
    return table[["goals_for", "goals_against"]].to_numpy(dtype=float)


def _with_fatigue(table: pd.DataFrame, thresholds: tuple[float, float] | None) -> pd.DataFrame:
    result = table.copy()
    if thresholds is not None:
        result["fatigue"] = [
            fatigue_level(float(v), thresholds).name for v in result.fatigue_minutes
        ]
    return result


def train_pipeline(
    table: pd.DataFrame,
    *,
    l2_grid: Sequence[float] = (0.1, 1.0, 10.0, 100.0),
    k_grid: Sequence[float] = (0.1, 1.0, 10.0),
    bootstrap: int = 200,
    feature_set: str = "full",
    prior: str = "zero",
    alpha_prior_grid: Sequence[float] = (0.0, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0),
) -> tuple[DataTransitionModel, dict[str, Any]]:
    """Select by held-out scores, then evaluate once on actual test goal counts."""
    validate_intervals(table, allow_exhausted_substitutions=True)
    input_table = table
    # Concussion/exceptional replacements can be recorded after the ordinary
    # allowance is exhausted. The shared action space cannot represent them;
    # exclude those rows explicitly rather than relabeling the action as NONE.
    excluded = 0
    if {"subs_left", "sub_type"} <= set(table.columns):
        invalid = (table.subs_left == 0) & table.sub_type.map(
            lambda value: _enum(SubType, value) is not SubType.NONE
        )
        excluded = int(invalid.sum())
        table = table.loc[~invalid].copy()
    validate_intervals(table)
    if prior not in ("zero", "toy") or (prior == "toy" and feature_set != "full"):
        raise ValueError("prior must be zero or toy; toy prior requires full action features")
    strengths = alpha_prior_grid if prior == "toy" else l2_grid
    if not strengths or not k_grid:
        raise ValueError("hyperparameter grids must not be empty")
    split = split_matches(table)
    cutoffs: list[tuple[float, float] | None] = [None]
    if "fatigue_minutes" in table:
        if not np.isfinite(table.fatigue_minutes.to_numpy(dtype=float)).all():
            raise ValueError("fatigue_minutes must be finite")
        terciles = calibrate_fatigue_thresholds(table, split["train"])
        cutoffs = list(dict.fromkeys([terciles, FATIGUE_THRESHOLDS]))
    trials = []
    best_score, selected = -math.inf, None
    for thresholds in cutoffs:
        labeled = _with_fatigue(table, thresholds)
        training = labeled[labeled.match_id.isin(split["train"])]
        held_out = labeled[labeled.match_id.isin(split["held_out"])]
        for target in ("xg", "goals"):
            for l2 in strengths:
                model = fit_model(
                    training,
                    target=target,
                    l2=float(l2),
                    k=float(k_grid[0]),
                    feature_set=feature_set,
                    prior=prior,
                )
                score = poisson_log_likelihood(_goals(held_out), predict_rates(model, held_out))
                trials.append(
                    {
                        "thresholds": thresholds,
                        "target": target,
                        "l2": float(l2),
                        "held_out_goal_ll": score,
                    }
                )
                if score > best_score:
                    best_score, selected = score, (model, thresholds)
    model, thresholds = selected
    labeled = _with_fatigue(table, thresholds)
    sets = {name: labeled[labeled.match_id.isin(ids)] for name, ids in split.items()}
    frequency_trials = []
    best_frequency = -math.inf
    for k in k_grid:
        fatigue, reds, counts = fit_frequencies(sets["train"], float(k))
        candidate = DataTransitionModel(
            model.coef_for,
            model.coef_against,
            fatigue,
            reds,
            metadata={**model.metadata, "smoothing_k": float(k), **counts},
        )
        score = frequency_log_likelihood(candidate, sets["held_out"])
        frequency_trials.append({"k": float(k), "held_out_frequency_ll": score})
        if score > best_frequency:
            model, best_frequency = candidate, score

    from soccer_coach.mdp.toy_model import ToyTransitionModel

    test, training = sets["test"], sets["train"]
    constant = np.maximum(1e-12, _goals(training).mean(axis=0))
    toy = ToyTransitionModel()
    toy_rates = np.array([toy.goal_rates(*state_action(row)) for row in test.itertuples()])
    test_scores = {
        "constant": poisson_log_likelihood(_goals(test), np.broadcast_to(constant, (len(test), 2))),
        "toy": poisson_log_likelihood(_goals(test), toy_rates),
        "hybrid" if prior == "toy" else "data": poisson_log_likelihood(
            _goals(test), predict_rates(model, test)
        ),
    }
    held_out = sets["held_out"]
    held_out_scores = {
        "constant": poisson_log_likelihood(
            _goals(held_out), np.broadcast_to(constant, (len(held_out), 2))
        ),
        "toy": poisson_log_likelihood(
            _goals(held_out),
            np.array([toy.goal_rates(*state_action(row)) for row in held_out.itertuples()]),
        ),
        "hybrid" if prior == "toy" else "data": best_score,
    }
    report = {
        "source": "StatsBomb Open Data (input table; see input_sha256)",
        **input_provenance(input_table, include_frequencies=True),
        "excluded_exhausted_substitution_rows": excluded,
        "split_seed": FATIGUE_SPLIT_SEED,
        "split_match_ids": split,
        "sizes": {
            name: {"matches": len(ids), "team_intervals": len(sets[name])}
            for name, ids in split.items()
        },
        "selected": {**model.metadata, "fatigue_thresholds_minutes": thresholds},
        "held_out_goal_ll": best_score,
        "held_out_frequency_ll": best_frequency,
        "goal_trials": trials,
        "frequency_trials": frequency_trials,
        "test_goal_ll": test_scores,
        "held_out_goal_ll_by_model": held_out_scores,
        "bootstrap": bootstrap_coefficients(training, model, bootstrap=bootstrap),
        "constant_rates": constant.tolist(),
        "coefficient_multipliers": {
            name: {"for": math.exp(float(a)), "against": math.exp(float(b))}
            for name, a, b in zip(FEATURE_NAMES, model.coef_for, model.coef_against, strict=True)
            if feature_set == "full" or not name.startswith(("stance:", "sub:"))
        },
        "test_prediction_bound_hits": int(
            np.sum(
                np.abs(
                    design_matrix(test, feature_set=feature_set)
                    @ np.stack((model.coef_for, model.coef_against), axis=1)
                )
                >= 30
            )
        ),
    }
    if prior == "toy":
        # Refit the zero-centred baseline on the same train/held-out split.
        # Its independent target/cutoff/L2 selection never uses test scores.
        _, data_report = train_pipeline(
            input_table, l2_grid=l2_grid, k_grid=k_grid, bootstrap=bootstrap
        )
        report["data_reference"] = {
            key: data_report[key]
            for key in ("selected", "goal_trials", "frequency_trials", "coefficient_multipliers")
        }
        report["ablation"] = data_report["ablation"]
        report["test_goal_ll"] = {**data_report["test_goal_ll"], "hybrid": test_scores["hybrid"]}
        report["held_out_goal_ll_by_model"] = {
            **data_report["held_out_goal_ll_by_model"],
            "hybrid": best_score,
        }
        means = toy_prior_means()
        report["toy_action_multipliers"] = {
            name: {"for": math.exp(means[0, j]), "against": math.exp(means[1, j])}
            for j, name in enumerate(FEATURE_NAMES)
            if name.startswith(("stance:", "sub:"))
        }
        report["alpha_prior_grid"] = list(alpha_prior_grid)
    elif feature_set == "full":
        ablated, ablation_report = train_pipeline(
            input_table,
            l2_grid=l2_grid,
            k_grid=k_grid,
            bootstrap=bootstrap,
            feature_set="state_only",
        )
        report["ablation"] = {
            key: ablation_report[key]
            for key in (
                "selected",
                "goal_trials",
                "frequency_trials",
                "bootstrap",
                "coefficient_multipliers",
            )
        }
        report["ablation"].update(
            coef_for=ablated.coef_for.tolist(), coef_against=ablated.coef_against.tolist()
        )
        report["test_goal_ll"]["state_only"] = ablation_report["test_goal_ll"]["data"]
        report["held_out_goal_ll_by_model"]["state_only"] = ablation_report["held_out_goal_ll"]
    model.metadata.update(report)
    return model, report


def policy_values(model: DataTransitionModel) -> dict[str, float]:
    """Lecture 5 p.46-49: solve/evaluate through existing public contracts only."""
    from soccer_coach.mdp.reward import RewardScheme
    from soccer_coach.sim.baselines import BASELINES
    from soccer_coach.solver.value_iteration import evaluate_policy, solve

    scheme = RewardScheme.LEAGUE
    values, _ = solve(model, scheme, sub_cost=0.02)
    result = {"optimal": values[initial_state()]}
    for name, policy in BASELINES.items():
        result[name] = evaluate_policy(model, policy, scheme, sub_cost=0.02)[initial_state()]
    return result


def render_report(report: dict[str, Any]) -> str:
    """Portable Markdown report; every multiplier carries its reference category."""
    selected = report["selected"]
    hybrid = selected.get("prior") == "toy"
    lines = [
        "# Prior-anchored hybrid transition model fit" if hybrid else "# Data transition model fit",
        "",
        f"Source: {report['source']}",
        f"Input SHA256: `{report['input_sha256']}`",
        "Input SHA256 covers canonical shared scoring/state columns before row exclusion "
        "(including fatigue_minutes when supplied), not diagnostic columns. "
        "Poisson metadata separately fingerprints transition red-card inputs.",
        "",
        "| Split | Matches | Team intervals |",
        "|---|---:|---:|",
    ]
    for name, size in report["sizes"].items():
        lines.append(f"| {name} | {size['matches']} | {size['team_intervals']} |")
    lines += [
        "",
        f"Excluded {report['excluded_exhausted_substitution_rows']} rows with a substitution "
        "after the ordinary allowance was exhausted; the shared MDP cannot represent that action.",
        "",
        f"Selected target={selected['target']}, L2={selected['l2']}, "
        f"k={selected['smoothing_k']}, fatigue cutoffs={selected['fatigue_thresholds_minutes']}.",
        f"Held-out goal LL={report['held_out_goal_ll']:.6f}; "
        f"fatigue+red LL={report['held_out_frequency_ll']:.6f}.",
        "LL is per team-interval; goal LL sums for/against using actual goal counts.",
        "",
        "| Target | Best held-out goal LL |",
        "|---|---:|",
    ]
    for target in ("xg", "goals"):
        score = max(
            trial["held_out_goal_ll"]
            for trial in report["goal_trials"]
            if trial["target"] == target
        )
        lines.append(f"| {target} | {score:.6f} |")
    lines += [
        "",
        "## Ablation comparison",
        "",
        "Mean goal log-likelihood (higher is better); regressions independently select "
        "target, L2 and fatigue cutoffs on the same held-out matches. Constants use train means.",
        "",
        "| Model | Held-out | Test |",
        "|---|---:|---:|",
    ]
    for name, value in report["test_goal_ll"].items():
        lines.append(f"| {name} | {report['held_out_goal_ll_by_model'][name]:.6f} | {value:.6f} |")
    if "ablation" in report:
        ablated = report["ablation"]["selected"]
        lines += [
            "",
            f"State-only: target={ablated['target']}, L2={ablated['l2']}, "
            f"k={ablated['smoothing_k']}, fatigue cutoffs={ablated['fatigue_thresholds_minutes']}. "
            "Retains score, time, manpower and pre-action fatigue; removes stance/sub indicators "
            "and the substitution reset from goal features. Transition mechanics are unchanged.",
        ]
    if hybrid:
        lines += [
            "",
            "## Toy-centred Gaussian prior (MAP)",
            "",
            f"Selected alpha_prior={selected['alpha_prior']}; held-out candidate grid="
            f"{report['alpha_prior_grid']}. This precision multiplies the SUM training likelihood, "
            "not its mean. All models fit train only; target, fatigue cutoffs and prior precision "
            "are selected using held-out actual-goal LL. Test scores are final comparisons only.",
            "",
            "Objective: log likelihood - (alpha_prior/2) * sum_{j != intercept}(w_j - mu_j)^2. "
            "mu uses log toy stance/sub multipliers relative to BALANCED/NONE; all other means "
            "are zero. The intercept has a flat prior, as in the original data model. "
            "The sub prior covers only the direct multiplier; fatigue reset is already in x(s,a). "
            "Unused action columns keep their prior means when alpha_prior>0. "
            "At alpha_prior=0 this is MLE; mu=0 reproduces the old L2 path.",
            "",
            "COSE361 ML 6 p.35-36: MLE versus MAP and smoothing; Deep Learning 7: L2 is a "
            "Gaussian prior; ML 6 p.33: held-out hyperparameter selection. Sparse effects stay "
            "closer to the prior, while well-supported coefficients respond more to likelihood. "
            "The same precision also shrinks state coefficients toward zero, not toy values. "
            "Bayes Net 3: observational conditional probabilities are not causal effects. "
            "Anchoring encodes toy assumptions; it does not remove confounding.",
            "",
            "| Feature | Toy for | Toy against | Data for | Data against | "
            "Hybrid for | Hybrid against |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, toy in report["toy_action_multipliers"].items():
            data = report["data_reference"]["coefficient_multipliers"][name]
            value = report["coefficient_multipliers"][name]
            lines.append(
                f"| {name} | {toy['for']:.4f} | {toy['against']:.4f} | "
                f"{data['for']:.4f} | {data['against']:.4f} | "
                f"{value['for']:.4f} | {value['against']:.4f} |"
            )
        hybrid_ll = report["test_goal_ll"]["hybrid"]
        lines += [
            "",
            f"Hybrid minus data test LL: {hybrid_ll - report['test_goal_ll']['data']:+.6f}; "
            f"hybrid minus constant: {hybrid_ll - report['test_goal_ll']['constant']:+.6f}. "
            "These differences do not establish statistical significance or policy transfer.",
            "",
            "Jointly refitted coefficients need not lie between toy and data because features "
            "are correlated. A finite prior also does not force football-consistent signs: "
            "compare the defensive scoring multiplier to 1 in the table.",
            "",
            "Coefficient table, conditional bootstrap CIs and policy rewards below refer to "
            "hybrid. Baseline data/state_only select their own settings on the same split, "
            "stored under data_reference/ablation. Confidence intervals keep the toy prior fixed.",
        ]
    difference = report["test_goal_ll"]["data"] - report["test_goal_ll"]["constant"]
    lines += [
        "",
        f"Data minus constant test LL: {difference:+.6f}. "
        "A higher LL is better; this comparison does not establish statistical significance.",
        "",
        "Reference: BALANCED, NONE, score=0, man=0, post-sub LOW, first half.",
        "Intercept is a five-minute rate; other rows are exp(beta) multipliers.",
        "",
        f"Match bootstrap: B={report['bootstrap']['replicates']}, "
        f"seed={report['bootstrap']['seed']}; 95% percentile CIs for exp(beta). "
        "Both perspectives and adjacent intervals are resampled together, with replacement. "
        "Each refit fixes selected settings and recomputes train xG calibration. "
        "Small B gives unstable percentile endpoints; B=1 is only a pipeline smoke check.",
        "",
        "| Feature | For | 95% CI (for) | Against | 95% CI (against) | Conditional association |",
        "|---|---:|---|---:|---|---|",
    ]
    intervals = report["bootstrap"]["coefficient_ci"]
    for name, value in report["coefficient_multipliers"].items():
        interpretation = (
            "baseline rate"
            if name == "intercept"
            else f"attack {association_direction(value['for'], 1)}; "
            f"conceding {association_direction(value['against'], 1)}"
        )
        ci = intervals.get(name)
        bounds = {
            side: f"[{ci[side][0]:.4f}, {ci[side][1]:.4f}]" if ci else "unobserved"
            for side in ("for", "against")
        }
        lines.append(
            f"| {name} | {value['for']:.4f} | {bounds['for']} | {value['against']:.4f} | "
            f"{bounds['against']} | {interpretation} |"
        )
    lines += ["", "Coefficients whose 95% CI includes 1 (no resolved rate association):", ""]
    for side in ("for", "against"):
        names = [
            name
            for name, ci in intervals.items()
            if name != "intercept" and ci[side][0] <= 1 <= ci[side][1]
        ]
        lines.append(f"- {side}: {', '.join(names) or 'none'}.")
    if report["bootstrap"]["unobserved_features"]:
        lines += [
            "",
            "Unobserved features (CI not estimable): "
            + ", ".join(report["bootstrap"]["unobserved_features"])
            + ".",
        ]
    lines += [
        "",
        "Coefficients that cannot be presented as causal effects: "
        + ", ".join(name for name in FEATURE_NAMES if name != "intercept")
        + ". "
        "This includes coefficients whose CI excludes 1: bootstrap uncertainty does not remove "
        "observational confounding, proxy error, L2 bias or model misspecification. "
        "Intercept is a descriptive baseline rate, not an intervention effect.",
    ]
    lines += [
        "",
        "Football sanity checks: a man advantage should generally increase scoring and reduce "
        "conceding; a disadvantage should reverse those effects. Defensive stance would usually "
        "reduce both rates, attacking stance increase both; high fatigue would usually reduce "
        "attack and raise conceding. Coefficients that reverse these expectations, especially "
        "formation-change labels or post-sub workload, indicate confounding/sparse support. "
        "Score/time coefficients mix team quality, game response and exposure, so no unique "
        "causal sign is expected. Substitution labels likewise mix fresh legs and game context.",
    ]
    if "policy_values" in report:
        lines += [
            "",
            "League expected reward at initial_state(), substitution cost 0.02:",
            "",
            "| Policy | Expected reward |",
            "|---|---:|",
        ]
        lines.extend(f"| {name} | {value:.6f} |" for name, value in report["policy_values"].items())
    lines += [
        "",
        f"Training fatigue pairs={selected['fatigue_pairs']}; projected="
        f"{selected['projected_fatigue_pairs']}. Final fatigue snapshots are unobserved.",
        "Frequency tables apply (count+k)/(N+3k), then mask impossible fatigue jumps and "
        "renormalize. At k=0 an entirely unseen cell uses uniform feasible support.",
        "",
        "Policy rewards above are evaluated inside the fitted model, not on held-out matches. "
        "Optimization can exploit confounded or unsupported action coefficients.",
        "",
        "## Methods and limitations",
        "",
        "COSE361: Poisson MLE/quasi-likelihood and frequency MLE (ML 6 p.34-35,66-74); "
        "L2 Gaussian-prior MAP (lecture 7); Laplace smoothing (ML 6 p.36). "
        "Conditional independence factorizes T (Bayes nets 3 p.34-43); "
        "half-specific fatigue stationarity (HMM 4 p.28); backward induction (MDP 5 p.46-49).",
        "",
        "Fits use training matches only. Whole-match 70/15/15 split preserves the "
        "loader's seed-42 training membership. Held-out actual-goal likelihood selects "
        "target, L2 and fatigue cutoffs; conditional fatigue+red likelihood selects k. "
        "The test split is evaluated once, after selection. Full grids and split IDs "
        "are stored in the saved parameter metadata.",
        "The committed params.json, params_hybrid.json and softmax_params.json reuse the "
        "same 35-match test split. These are model-family comparisons on an already "
        "reported test split, not new independent confirmatory test sets.",
        "Bootstrap intervals condition on the selected target, L2 and preprocessing cutoffs; "
        "they do not include hyperparameter-selection uncertainty or guarantee nominal "
        "coverage after regularization. Match resampling accounts for within-match dependence, "
        "but not repeated teams across matches. The ablation uses the same resampling seed "
        "and procedure; its CIs and selected settings are also stored in metadata.",
        "",
        "Stance and substitutions are observational and confounded by team strength, "
        "score and time; score/time controls do not establish causal tactical effects. "
        "Fatigue is a workload proxy with arbitrary discretization; substitutions "
        "are aggregated to one action, and out-of-support fatigue changes are projected. "
        "Sparse man-advantage/action cells and tournament-only sampling limit generalization. "
        "Unexpected coefficient signs describe the sample, not coaching advice.",
        "",
        "Outcomes uses toy's at-most-one-goal approximation, while evaluation uses "
        "the underlying Poisson count likelihood. Net red events are exclusive; equal "
        "simultaneous dismissals cancel. Goal/fatigue/red factors are assumed conditionally "
        "independent, not empirically proven so. Both team perspectives are correlated; "
        "no independence-based uncertainty estimates are claimed. Stoppage time is folded "
        "into the last interval of each half, so equal five-minute exposure is approximate.",
        "",
        "Reproduce from a source checkout (numpy plus .[data,dev]):",
        "",
        "```bash",
        "python -m soccer_coach.data.statsbomb",
        "python -m soccer_coach.data.fit --prior toy"
        if hybrid
        else "python -m soccer_coach.data.fit",
        "```",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed/intervals.csv"))
    parser.add_argument("--prior", choices=("zero", "toy"), default="zero")
    parser.add_argument(
        "--output", type=Path, help="defaults to params[_hybrid].json for the prior"
    )
    parser.add_argument("--report", type=Path, help="Markdown output, defaults beside parameters")
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=200,
        metavar="B",
        help="positive number of match bootstrap refits (default: 200)",
    )
    args = parser.parse_args(argv)
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    output = args.output or (
        DEFAULT_PARAMS.with_name("params_hybrid.json") if args.prior == "toy" else DEFAULT_PARAMS
    )
    model, report = train_pipeline(
        pd.read_csv(args.input), bootstrap=args.bootstrap, prior=args.prior
    )
    print("Selected settings; evaluating optimal policy and three baselines...", flush=True)
    report["policy_values"] = policy_values(model)
    model.metadata.update(report)
    model.save(output)
    rendered = render_report(report)
    target = args.report or output.with_name(
        "REPORT_HYBRID.md" if args.prior == "toy" else "REPORT.md"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(rendered, encoding="utf-8")
    print(rendered)
    print(f"Saved parameters to {output}")


if __name__ == "__main__":
    main()
