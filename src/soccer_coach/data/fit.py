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
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from soccer_coach.data.dataset import (
    design_matrix,
    fatigue_observations,
    input_provenance,
    prepare_intervals,
    red_observations,
    split_matches,
    state_action,
    toy_goal_rates,
    validate_intervals,
)
from soccer_coach.data.dataset import goal_counts as _goals
from soccer_coach.data.dataset import with_fatigue as _with_fatigue
from soccer_coach.data.estimation import fit_coefficients as _fit_coefficients
from soccer_coach.data.estimation import (
    laplace_probabilities,
    poisson_log_likelihood,
)
from soccer_coach.data.priors import toy_prior_means
from soccer_coach.data.report import association_direction, policy_values, render_report
from soccer_coach.data.statsbomb import FATIGUE_SPLIT_SEED
from soccer_coach.data.transition_model import (
    DEFAULT_PARAMS,
    FEATURE_NAMES,
    DataTransitionModel,
    fatigue_support,
)

# Preserve existing public imports while dataset/report own their implementations.
__all__ = [
    "association_direction",
    "bootstrap_coefficients",
    "design_matrix",
    "fatigue_observations",
    "fit_frequencies",
    "fit_model",
    "frequency_log_likelihood",
    "input_provenance",
    "policy_values",
    "predict_rates",
    "red_observations",
    "render_report",
    "select_poisson_goal_model",
    "split_matches",
    "state_action",
    "train_pipeline",
    "validate_intervals",
]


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


def _frequency_counts(table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    observations, projected = fatigue_observations(table)
    counts = np.zeros((3, 2, 2, 3))
    if observations:
        np.add.at(counts, tuple(np.asarray(observations).T), 1)
    reds = np.bincount(red_observations(table), minlength=3)
    return counts, reds, {"fatigue_pairs": len(observations), "projected_fatigue_pairs": projected}


def _frequency_parameters(
    counts: np.ndarray, red_counts: np.ndarray, k: float
) -> tuple[np.ndarray, np.ndarray]:
    probabilities = np.zeros_like(counts)
    for f in range(3):
        for half in range(2):
            for sub in range(2):
                distribution = laplace_probabilities(counts[f, half, sub], k)
                support = list(fatigue_support(f, bool(sub)))
                distribution[[n for n in range(3) if n not in support]] = 0
                # An unseen unsmoothed cell is already uniform before masking;
                # support is always nonempty, so its sum is strictly positive.
                probabilities[f, half, sub] = distribution / distribution.sum()
    return probabilities, laplace_probabilities(red_counts, k)


def fit_frequencies(table: pd.DataFrame, k: float) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Frequency MLE + Laplace smoothing (ML p.34-36), followed by support masking."""
    counts, red_counts, diagnostics = _frequency_counts(table)
    return (*_frequency_parameters(counts, red_counts, k), diagnostics)


def _frequency_score(
    model: DataTransitionModel,
    observations: list[tuple[int, int, int, int]],
    reds: np.ndarray,
) -> float:
    # Score reds on ALL intervals and fatigue on observable adjacent pairs.
    fatigue_logs = [
        math.log(max(1e-300, model.fatigue_probabilities[index])) for index in observations
    ]
    red_logs = np.log(np.maximum(1e-300, model.red_probabilities[reds]))
    return float(np.mean(fatigue_logs) if fatigue_logs else 0) + float(red_logs.mean())


def frequency_log_likelihood(model: DataTransitionModel, table: pd.DataFrame) -> float:
    """Mean joint conditional fatigue+net-red LL on rows with adjacent fatigue labels."""
    return _frequency_score(model, fatigue_observations(table)[0], red_observations(table))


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


@dataclass(frozen=True)
class PoissonSelection:
    """Training fit selected by held-out actual-count LL, before transition fitting."""

    coefficients: list[np.ndarray]
    metadata: dict[str, Any]
    thresholds: tuple[float, float] | None
    score: float
    trials: list[dict[str, Any]]


def select_poisson_goal_model(
    table: pd.DataFrame,
    split: dict[str, list[int]],
    cutoffs: Sequence[tuple[float, float] | None],
    *,
    l2_grid: Sequence[float],
    feature_set: str = "full",
    prior: str = "zero",
) -> PoissonSelection:
    """Share the original count-LL grid and tie ordering across both model families.

    Inputs have already been validated by prepare_intervals. Build features and
    goal arrays once per cutoff; no frequency fitting or test scoring in the grid.
    COSE361 ML 6 p.33: held-out selects settings, train alone fits coefficients.
    """
    if not l2_grid or not cutoffs:
        raise ValueError("hyperparameter grids must not be empty")
    if prior not in ("zero", "toy") or (prior == "toy" and feature_set != "full"):
        raise ValueError("prior must be zero or toy; toy prior requires full action features")
    means = toy_prior_means() if prior == "toy" else None
    trials, best = [], None
    for thresholds in cutoffs:
        labeled = _with_fatigue(table, thresholds)
        training = labeled[labeled.match_id.isin(split["train"])]
        held = labeled[labeled.match_id.isin(split["held_out"])]
        x_train = design_matrix(training, feature_set=feature_set)
        x_held = design_matrix(held, feature_set=feature_set)
        goals, held_goals = _goals(training), _goals(held)
        for target in ("xg", "goals"):
            targets = training[[f"{target}_for", f"{target}_against"]].to_numpy(dtype=float)
            for strength in l2_grid:
                l2 = float(strength)
                coefficients, scales = _fit_coefficients(
                    x_train, targets, goals, target=target, l2=l2, prior_means=means
                )
                beta = np.stack(coefficients, axis=1)
                score = poisson_log_likelihood(held_goals, np.exp(np.clip(x_held @ beta, -30, 30)))
                trials.append(
                    dict(thresholds=thresholds, target=target, l2=l2, held_out_goal_ll=score)
                )
                if best is None or score > best.score:
                    metadata = dict(
                        feature_set=feature_set, target=target, l2=l2, xg_calibration=scales
                    )
                    if prior == "toy":
                        metadata.update(prior="toy", alpha_prior=l2, prior_means=means.tolist())
                    best = PoissonSelection(coefficients, metadata, thresholds, score, trials)
    return best


def train_pipeline(
    table: pd.DataFrame,
    *,
    l2_grid: Sequence[float] = (0.1, 1.0, 10.0, 100.0),
    k_grid: Sequence[float] = (0.1, 1.0, 10.0),
    bootstrap: int = 200,
    include_bootstrap: bool = True,
    feature_set: str = "full",
    prior: str = "zero",
    alpha_prior_grid: Sequence[float] = (0.0, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0),
) -> tuple[DataTransitionModel, dict[str, Any]]:
    """Select by held-out scores, then evaluate once on actual test goal counts.

    The hybrid's data reference omits its discarded top-level bootstrap via
    include_bootstrap=False. Its state-only ablation still retains the CIs used
    in the hybrid report. Defaults keep all externally reported CIs unchanged.
    """
    if not isinstance(bootstrap, (int, np.integer)) or bootstrap < 1:
        raise ValueError("bootstrap must be a positive integer")
    prepared = prepare_intervals(table)
    input_table = table
    table, split = prepared.table, prepared.split
    strengths = alpha_prior_grid if prior == "toy" else l2_grid
    if not k_grid:
        raise ValueError("hyperparameter grids must not be empty")
    selection = select_poisson_goal_model(
        table, split, prepared.cutoffs, l2_grid=strengths, feature_set=feature_set, prior=prior
    )
    thresholds, best_score, trials = selection.thresholds, selection.score, selection.trials
    labeled = _with_fatigue(table, thresholds)
    sets = {name: labeled[labeled.match_id.isin(ids)] for name, ids in split.items()}
    frequency_counts, red_counts, counts = _frequency_counts(sets["train"])
    held_observations = fatigue_observations(sets["held_out"])[0]
    held_reds = red_observations(sets["held_out"])
    frequency_trials = []
    best_frequency = -math.inf
    for k in k_grid:
        fatigue, reds = _frequency_parameters(frequency_counts, red_counts, float(k))
        candidate = DataTransitionModel(
            *selection.coefficients,
            fatigue,
            reds,
            metadata={**selection.metadata, "smoothing_k": float(k), **counts},
        )
        score = _frequency_score(candidate, held_observations, held_reds)
        frequency_trials.append({"k": float(k), "held_out_frequency_ll": score})
        if score > best_frequency:
            model, best_frequency = candidate, score

    test, training = sets["test"], sets["train"]
    constant = np.maximum(1e-12, _goals(training).mean(axis=0))
    toy_rates = toy_goal_rates(test)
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
            toy_goal_rates(held_out),
        ),
        "hybrid" if prior == "toy" else "data": best_score,
    }
    report = {
        "source": "StatsBomb Open Data (input table; see input_sha256)",
        **prepared.provenance,
        "excluded_exhausted_substitution_rows": prepared.excluded,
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
        "bootstrap": (
            bootstrap_coefficients(training, model, bootstrap=bootstrap)
            if include_bootstrap
            else None
        ),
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
            input_table,
            l2_grid=l2_grid,
            k_grid=k_grid,
            bootstrap=bootstrap,
            include_bootstrap=False,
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
