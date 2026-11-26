"""Three-class softmax versus Poisson (COSE361 ML 6 p.33,35,72-74).

Classes, in order, are our goal(s) only, opponent goal(s) only, and no goals.
Intervals where BOTH teams score are excluded from softmax/constant fitting
and from all four categorical evaluations, regardless of the net score. Their
counts are reported per split. Poisson still fits all eligible training rows,
as in data.fit; its independent Bernoulli probabilities p=1-exp(-lambda) are
conditioned on NOT both scoring for the categorical comparison. Multiple goals
by a single side count as that side's class. This avoids silently treating a
2-1 interval as no score change under the toy at-most-one-goal approximation.

The same seed-42 whole-match split and features are reused from data.fit.
Poisson target/L2/fatigue cutoffs are selected by the existing held-out count
LL criterion. Softmax uses those same feature cutoffs and selects only L2 by
held-out categorical LL. Test labels are scored only after every selection.
No refit on held-out; params.json is never written. The numerical model needs
only numpy; the offline CSV pipeline additionally needs the existing data extra.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from soccer_coach.data.transition_model import FEATURE_NAMES, features
from soccer_coach.mdp.spaces import Action, State

CLASS_NAMES = ("for", "against", "no_goals")
DEFAULT_OUTPUT = Path(__file__).with_name("fitted") / "softmax_params.json"
L2_GRID = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)


def _log_probabilities(design: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    logits = np.column_stack((design @ coefficients, np.zeros(len(design))))
    logits -= logits.max(axis=1, keepdims=True)
    return logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))


def predict_probabilities(design: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """Stable softmax; the no-goals reference class has fixed zero coefficients."""
    x, beta = np.asarray(design, dtype=float), np.asarray(coefficients, dtype=float)
    if x.ndim != 2 or beta.shape != (x.shape[1], 2):
        raise ValueError("design must be 2-D and coefficients must have shape (features, 2)")
    if not np.isfinite(x).all() or not np.isfinite(beta).all():
        raise ValueError("design and coefficients must be finite")
    return np.exp(_log_probabilities(x, beta))


def fit_softmax(
    design: np.ndarray,
    labels: np.ndarray,
    *,
    l2: float = 1.0,
    max_iterations: int = 200,
    tolerance: float = 1e-9,
) -> np.ndarray:
    """Numpy Newton MAP, minimizing -SUM log p(y|x) + l2/2 * ||beta[1:]||².

    Lecture 6 p.35/72-74: MLE at l2=0; positive L2 is a zero-mean Gaussian
    prior with precision l2 (MAP, lecture 7). Intercepts have flat priors.
    Both modeled classes are log odds relative to no goals. Minimum-norm
    Newton steps support unused/collinear features; backtracking ensures descent.
    All classes must occur in train for finite unpenalized intercept estimates.
    """
    x, y = np.asarray(design, dtype=float), np.asarray(labels)
    if x.ndim != 2 or not len(x) or not x.shape[1] or y.shape != (len(x),):
        raise ValueError("design must be nonempty 2-D with one label per row")
    if not np.isfinite(x).all() or not np.all(x[:, 0] == 1):
        raise ValueError("design must be finite with first-column intercept")
    if not np.isin(y, (0, 1, 2)).all() or len(np.unique(y)) != 3:
        raise ValueError("training labels must contain all three classes 0, 1, 2")
    if not math.isfinite(l2) or l2 < 0 or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("invalid L2 strength or tolerance")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    y = y.astype(int)
    beta = np.zeros((x.shape[1], 2))
    counts = np.bincount(y, minlength=3)
    beta[0] = np.log(counts[:2] / counts[2])
    penalty = np.full_like(beta, l2)
    penalty[0] = 0
    targets = np.eye(3)[y, :2]

    def objective(coef: np.ndarray) -> float:
        return float(
            -_log_probabilities(x, coef)[np.arange(len(y)), y].sum()
            + 0.5 * np.sum(penalty * coef**2)
        )

    for _ in range(max_iterations):
        probabilities = np.exp(_log_probabilities(x, beta))[:, :2]
        gradient = x.T @ (probabilities - targets) + penalty * beta
        if np.max(np.abs(gradient)) <= tolerance * len(y):
            return beta
        covariance = -probabilities[:, :, None] * probabilities[:, None, :]
        covariance[:, np.arange(2), np.arange(2)] += probabilities
        hessian = np.einsum("ni,nj,nab->iajb", x, x, covariance).reshape(beta.size, beta.size)
        hessian += np.diag(penalty.ravel())
        direction = np.linalg.lstsq(hessian, gradient.ravel(), rcond=None)[0].reshape(beta.shape)
        old, step = objective(beta), 1.0
        while step >= 2**-30:
            candidate = beta - step * direction
            roundoff = 8 * np.finfo(float).eps * max(1.0, abs(old))
            if objective(candidate) <= old - 1e-4 * step * np.sum(gradient * direction) + roundoff:
                break
            step *= 0.5
        else:
            raise RuntimeError("softmax Newton backtracking failed")
        beta = candidate
    raise RuntimeError("softmax regression did not converge")


def three_class_labels(goals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return eligibility mask and labels for eligible rows; exclude ALL both-score rows."""
    values = np.asarray(goals, dtype=float)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("goals must have shape (rows, 2)")
    if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
        raise ValueError("goals must be finite nonnegative integers")
    scored = values > 0
    keep = ~scored.all(axis=1)
    selected = scored[keep]
    return keep, np.where(selected[:, 0], 0, np.where(selected[:, 1], 1, 2))


def poisson_three_class(rates: np.ndarray) -> np.ndarray:
    """Condition independent p=1-exp(-lambda) on no simultaneous scoring.

    Unnormalized weights: (p_for*(1-p_against), (1-p_for)*p_against,
    (1-p_for)*(1-p_against)). Log-space normalization avoids cancellation and
    underflow, including zero rates and large rates. This is NOT the Skellam
    net-count distribution; both-score observations are excluded consistently.
    """
    values = np.asarray(rates, dtype=float)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("rates must have shape (rows, 2)")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("rates must be finite and nonnegative")
    # Divide each weight by P(neither): resulting odds are exp(lambda)-1.
    with np.errstate(divide="ignore"):
        log_odds = values + np.log(-np.expm1(-values))
    logits = np.column_stack((log_odds, np.zeros(len(values))))
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    return weights / weights.sum(axis=1, keepdims=True)


def categorical_log_likelihood(labels: np.ndarray, probabilities: np.ndarray) -> float:
    """Mean categorical test/held-out LL per retained team interval, higher is better."""
    y, p = np.asarray(labels), np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or not len(y) or p.shape != (len(y), 3) or not np.isin(y, (0, 1, 2)).all():
        raise ValueError("expected nonempty labels 0..2 and (rows, 3) probabilities")
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=1), 1):
        raise ValueError("probabilities must be finite, nonnegative and sum to one")
    with np.errstate(divide="ignore"):
        return float(np.log(p[np.arange(len(y)), y.astype(int)]).mean())


class SoftmaxModel:
    """Small standalone classifier, sharing x(State, Action) with the Poisson model."""

    def __init__(self, coefficients: np.ndarray, *, metadata: dict[str, Any] | None = None):
        self.coefficients = np.array(coefficients, dtype=float, copy=True)
        if self.coefficients.shape != (len(FEATURE_NAMES), 2):
            raise ValueError("coefficients must have shape (len(FEATURE_NAMES), 2)")
        if not np.isfinite(self.coefficients).all():
            raise ValueError("coefficients must be finite")
        self.coefficients.setflags(write=False)
        self.metadata = dict(metadata or {})

    def predict(self, state: State, action: Action) -> np.ndarray:
        return predict_probabilities(features(state, action)[None, :], self.coefficients)[0]

    def save(self, path: Path = DEFAULT_OUTPUT) -> None:
        path = Path(path)
        if path.name in ("params.json", "params_hybrid.json"):
            raise ValueError("refusing to overwrite Poisson parameters")
        payload = {
            "classes": CLASS_NAMES,
            "reference_class": "no_goals",
            "features": FEATURE_NAMES,
            "coefficients": self.coefficients.tolist(),
            "metadata": self.metadata,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path = DEFAULT_OUTPUT) -> SoftmaxModel:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if (
            tuple(payload["classes"]) != CLASS_NAMES
            or tuple(payload["features"]) != FEATURE_NAMES
            or payload["reference_class"] != "no_goals"
        ):
            raise ValueError("incompatible softmax feature or class schema")
        return cls(payload["coefficients"], metadata=payload["metadata"])


def train_pipeline(
    table: Any,
    *,
    l2_grid: Sequence[float] = L2_GRID,
    poisson_l2_grid: Sequence[float] = (0.1, 1.0, 10.0, 100.0),
) -> tuple[SoftmaxModel, dict[str, Any]]:
    """Reuse Poisson split/preprocessing/selection without its unrelated transition fits.

    CSVs need no red-card columns: only scoring is evaluated. All actual
    goal/xG/state fields are validated before hashing or filtering rows.
    """
    from soccer_coach.data.estimation import poisson_log_likelihood
    from soccer_coach.data.fit import (
        _enum,
        _fit_coefficients,
        _with_fatigue,
        design_matrix,
        input_provenance,
        split_matches,
        state_action,
        validate_intervals,
    )
    from soccer_coach.data.statsbomb import (
        FATIGUE_SPLIT_SEED,
        FATIGUE_THRESHOLDS,
        calibrate_fatigue_thresholds,
    )
    from soccer_coach.mdp.spaces import SubType
    from soccer_coach.mdp.toy_model import ToyTransitionModel

    if not l2_grid or not poisson_l2_grid:
        raise ValueError("L2 grids must not be empty")
    validate_intervals(table, require_red_cards=False, allow_exhausted_substitutions=True)
    provenance = input_provenance(table)
    invalid = (table.subs_left == 0) & table.sub_type.map(
        lambda value: _enum(SubType, value) is not SubType.NONE
    )
    table = table.loc[~invalid].copy()
    validate_intervals(table, require_red_cards=False)
    split = split_matches(table)
    cutoffs = [None]
    if "fatigue_minutes" in table:
        if not np.isfinite(table.fatigue_minutes.to_numpy(dtype=float)).all():
            raise ValueError("fatigue_minutes must be finite")
        cutoffs = list(
            dict.fromkeys([calibrate_fatigue_thresholds(table, split["train"]), FATIGUE_THRESHOLDS])
        )
    poisson_trials, best_poisson = [], None
    # Exactly data.fit's goal selection: all valid train/held-out rows, count LL.
    for thresholds in cutoffs:
        labeled = _with_fatigue(table, thresholds)
        train = labeled[labeled.match_id.isin(split["train"])]
        held = labeled[labeled.match_id.isin(split["held_out"])]
        x_train, x_held = design_matrix(train), design_matrix(held)
        goals = train[["goals_for", "goals_against"]].to_numpy(dtype=float)
        for target in ("xg", "goals"):
            targets = train[[f"{target}_for", f"{target}_against"]].to_numpy(dtype=float)
            for l2 in poisson_l2_grid:
                coef, _ = _fit_coefficients(x_train, targets, goals, target=target, l2=float(l2))
                beta = np.stack(coef, axis=1)
                score = poisson_log_likelihood(
                    held[["goals_for", "goals_against"]].to_numpy(dtype=float),
                    np.exp(np.clip(x_held @ beta, -30, 30)),
                )
                trial = dict(
                    target=target, l2=float(l2), thresholds=thresholds, held_out_count_ll=score
                )
                poisson_trials.append(trial)
                if best_poisson is None or score > best_poisson[0]:
                    best_poisson = (score, beta, trial)
    _, poisson_beta, poisson_selected = best_poisson
    labeled = _with_fatigue(table, poisson_selected["thresholds"])
    sets, labels, sizes = {}, {}, {}
    for name, ids in split.items():
        rows = labeled[labeled.match_id.isin(ids)]
        keep, labels[name] = three_class_labels(rows[["goals_for", "goals_against"]].to_numpy())
        sets[name] = rows.loc[keep]
        sizes[name] = dict(
            matches=len(ids),
            team_intervals=len(rows),
            both_scored_excluded=int((~keep).sum()),
            evaluated_intervals=int(keep.sum()),
        )
    x_train, x_held = design_matrix(sets["train"]), design_matrix(sets["held_out"])
    trials, best = [], None
    for l2 in l2_grid:
        beta = fit_softmax(x_train, labels["train"], l2=float(l2))
        score = categorical_log_likelihood(labels["held_out"], predict_probabilities(x_held, beta))
        trials.append(dict(l2=float(l2), held_out_ll=score))
        if best is None or score > best[0]:
            best = (score, beta, float(l2))
    held_score, coefficients, selected_l2 = best
    constant = np.bincount(labels["train"], minlength=3) / len(labels["train"])
    toy = ToyTransitionModel()

    def evaluate(name: str) -> dict[str, float]:
        rows, y = sets[name], labels[name]
        x = design_matrix(rows)
        toy_rates = np.array([toy.goal_rates(*state_action(row)) for row in rows.itertuples()])
        predictions = {
            "constant": np.broadcast_to(constant, (len(rows), 3)),
            "toy": poisson_three_class(toy_rates),
            "poisson": poisson_three_class(np.exp(np.clip(x @ poisson_beta, -30, 30))),
            "softmax": predict_probabilities(x, coefficients),
        }
        return {model: categorical_log_likelihood(y, p) for model, p in predictions.items()}

    held_scores = evaluate("held_out")
    # First and only test scoring, after freezing all model/preprocessing choices.
    test_scores = evaluate("test")
    report = dict(
        **provenance,
        split_seed=FATIGUE_SPLIT_SEED,
        split_match_ids=split,
        excluded_exhausted_substitution_rows=int(invalid.sum()),
        sizes=sizes,
        both_scored_rule="exclude; predictions conditional on not both scoring",
        selected_l2=selected_l2,
        held_out_ll=held_score,
        l2_trials=trials,
        poisson_selected=poisson_selected,
        poisson_trials=poisson_trials,
        held_out_ll_by_model=held_scores,
        test_ll=test_scores,
        constant_probabilities=constant.tolist(),
    )
    return SoftmaxModel(coefficients, metadata=report), report


def render_report(model: SoftmaxModel, report: dict[str, Any]) -> str:
    """Include the result/limitations needed for the orchestrator's PR description."""
    from soccer_coach.data.fit import association_direction

    selected = report["poisson_selected"]
    scores = report["test_ll"]
    delta_poisson = scores["softmax"] - scores["poisson"]
    delta_constant = scores["softmax"] - scores["constant"]
    lines = [
        "# Softmax versus Poisson score-change comparison",
        "",
        "Source: local StatsBomb Open Data interval table (no network).",
        f"Input SHA256: `{report['input_sha256']}`.",
        "Input SHA256 covers canonical shared scoring/state columns before row exclusion "
        "(including fatigue_minutes when supplied), not diagnostic or red-card columns.",
        f"Whole-match 70/15/15 split, seed={report['split_seed']}; reuses data.fit.split_matches.",
        "",
        "| Split | Matches | Team intervals | Both scored excluded | Scored intervals |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, size in report["sizes"].items():
        lines.append(
            f"| {name} | {size['matches']} | {size['team_intervals']} | "
            f"{size['both_scored_excluded']} | {size['evaluated_intervals']} |"
        )
    lines += [
        "",
        f"Excluded {report['excluded_exhausted_substitution_rows']} exhausted-substitution rows "
        "before splitting, matching the existing Poisson pipeline.",
        "Both-score counts above are team-perspective rows, not independent physical intervals. "
        "Every both-score interval (including 2-1) is excluded from categorical training/scoring. "
        "A retained interval with multiple goals by one side belongs to that side's class.",
        "",
        "Classes are (our goals only, opponent goals only, no goals). Poisson/toy use "
        "u=1-exp(-lambda_for), v=1-exp(-lambda_against); probabilities are "
        "[u(1-v), (1-u)v, (1-u)(1-v)] / (1-uv). All four models score exactly the same rows "
        "and event; no clipping of observed score differences. These are conditional "
        "categorical LLs, not the count LLs in REPORT.md, so their magnitudes are not comparable.",
        "",
        f"Selected softmax L2={report['selected_l2']:g}; held-out mean categorical "
        f"LL={report['held_out_ll']:.6f}.",
        "L2 multiplies the summed likelihood; intercepts are unpenalized. No-goals is the "
        "zero-coefficient reference class. Training only; no train+held-out refit.",
        "",
        "| L2 | Held-out categorical LL |",
        "|---:|---:|",
    ]
    lines += [f"| {t['l2']:g} | {t['held_out_ll']:.6f} |" for t in report["l2_trials"]]
    lines += [
        "",
        "Poisson independently reproduces the existing count-LL selection: "
        f"target={selected['target']}, "
        f"L2={selected['l2']:g}, fatigue cutoffs={selected['thresholds']}; "
        f"held-out count LL={selected['held_out_count_ll']:.6f}. "
        "It fits all valid training rows, including both-score rows, with training-only xG "
        "calibration. The original target/L2/cutoff grid and criterion are preserved rather "
        "than retuned to favor the new metric. Softmax shares its selected fatigue cutoffs "
        "and full x(s,a), including the post-substitution fatigue reset. The constant uses "
        "retained training class frequencies. No saved Poisson parameters are changed.",
        "",
        "| Model | Held-out mean categorical LL | Test mean categorical LL |",
        "|---|---:|---:|",
    ]
    for name, score in scores.items():
        lines.append(f"| {name} | {report['held_out_ll_by_model'][name]:.6f} | {score:.6f} |")
    lines += [
        "",
        f"Conclusion: softmax {'beats' if delta_poisson > 0 else 'does not beat'} Poisson "
        f"(delta={delta_poisson:+.6f}) and "
        f"{'beats' if delta_constant > 0 else 'does not beat'} the constant "
        f"(delta={delta_constant:+.6f}) on test. These are numerical LL comparisons; "
        "higher is better, with no significance claim. "
        + (
            "The near-zero difference from the constant gives no evidence of a useful "
            "generalization gain from changing model families."
            if abs(delta_constant) < 0.001
            else ""
        ),
        "",
        "## Coefficient interpretation",
        "",
        "Each beta is a change in log[P(class)/P(no goals)] relative to BALANCED stance "
        "and man_adv=0, holding other features fixed. exp(beta) is an odds ratio, not a "
        "goal-rate multiplier or marginal class probability change.",
        "",
        "| Feature | For log-odds | Against log-odds | Conditional association vs no goals |",
        "|---|---:|---:|---|",
    ]
    for name, (us, them) in zip(FEATURE_NAMES, model.coefficients, strict=True):
        if name.startswith(("stance:", "man:")):
            lines.append(
                f"| {name} | {us:+.6f} | {them:+.6f} | "
                f"scoring odds {association_direction(us, 0)}; "
                f"conceding odds {association_direction(them, 0)} |"
            )
    lines += [
        "",
        "## Methods and limitations",
        "",
        "COSE361 ML 6 p.33: train/held-out/test separation; p.35: frequency MLE and "
        "likelihood; p.72-74: multiclass logistic regression p(c|x)=exp(x beta_c)/sum_k "
        "exp(x beta_k). Maximize sum_i log p(y_i|x_i) - L2/2 sum_{j>0,c} beta_jc^2 "
        "using numpy Newton/backtracking. L2 is a zero-mean Gaussian prior/MAP (lecture 7). "
        "Bayes nets 3: Poisson factorizes conditionally independent scoring counts; softmax "
        "directly fits the joint categorical outcome without that factorization.",
        "",
        "Only train fits coefficients/calibration/frequencies and candidate fatigue terciles. "
        "Held-out selects settings; test is scored once after all choices are frozen. "
        "Split IDs, trials and selected settings are stored in softmax_params.json. "
        "This is a new model-family comparison on an already reported test split, not a "
        "new independent confirmatory test set.",
        "",
        "Stance proxy confounding is not solved by changing model families: observed "
        "formations/actions mix team strength, score/time response and selection effects. "
        "Score/time controls do not establish causal tactical effects. Fatigue is a "
        "discretized workload proxy; sparse manpower cells and tournament sampling limit "
        "generalization. Both-score exclusion changes the estimand to conditional outcomes "
        "and discards information; it is not an unconditional transition model. Both team "
        "perspectives and adjacent intervals are correlated. No uncertainty/significance "
        "estimate is claimed; small LL differences alone do not establish superiority.",
        "",
        "Reproduce: `python -m soccer_coach.data.softmax_model` (local intervals.csv required).",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed/intervals.csv"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if args.output.name in ("params.json", "params_hybrid.json"):
        parser.error("refusing to overwrite Poisson parameters")
    if not args.input.is_file():
        print(
            f"No local interval data at {args.input}. "
            "Run python -m soccer_coach.data.statsbomb first."
        )
        return
    try:
        import pandas as pd
    except ImportError:
        print('Fitting requires pandas: install the data extra with pip install -e ".[data,dev]".')
        return
    model, report = train_pipeline(pd.read_csv(args.input))
    model.save(args.output)
    rendered = render_report(model, report)
    args.output.with_name("REPORT_SOFTMAX.md").write_text(rendered, encoding="utf-8")
    print(rendered)
    print(f"Saved parameters to {args.output}")


if __name__ == "__main__":
    main()
