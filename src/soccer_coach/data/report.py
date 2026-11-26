"""Portable model reports and policy evaluation through public MDP contracts."""

from __future__ import annotations

from typing import Any

from soccer_coach.data.transition_model import FEATURE_NAMES, DataTransitionModel
from soccer_coach.mdp.spaces import initial_state


def association_direction(value: float, reference: float) -> str:
    """Describe exact reference effects without assigning a spurious direction."""
    return "higher" if value > reference else "lower" if value < reference else "unchanged"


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
