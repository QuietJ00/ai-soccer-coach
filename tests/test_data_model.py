"""Offline statistical recovery and complete shared-state TransitionModel checks."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from soccer_coach.data.estimation import (
    fit_poisson,
    laplace_probabilities,
    poisson_log_likelihood,
)
from soccer_coach.data.transition_model import (
    DEFAULT_PARAMS,
    FEATURE_NAMES,
    DataTransitionModel,
    fatigue_support,
    features,
)
from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import (
    N_STEPS,
    Action,
    Fatigue,
    Stance,
    State,
    SubType,
    all_states,
    initial_state,
    legal_actions,
)
from soccer_coach.mdp.toy_model import ToyTransitionModel
from soccer_coach.solver.value_iteration import evaluate_policy, solve


@pytest.fixture(scope="module", params=["params.json", "params_hybrid.json"])
def model(request):
    return DataTransitionModel.load(DEFAULT_PARAMS.with_name(request.param))


def test_every_state_and_legal_action_is_a_probability_distribution(model):
    for state in all_states():
        for action in legal_actions(state):
            outcomes = model.outcomes(state, action)
            assert len(dict(outcomes)) == len(outcomes)
            assert math.fsum(p for _, p in outcomes) == pytest.approx(1, abs=1e-12)
            for nxt, probability in outcomes:
                assert 0 < probability <= 1
                assert nxt.t == state.t + 1
                assert nxt.subs_left == state.subs_left - (action.sub is not SubType.NONE)
                assert -2 <= nxt.score_diff <= 2
                assert -1 <= nxt.man_adv <= 1
                assert int(nxt.fatigue) in fatigue_support(
                    int(state.fatigue), action.sub is not SubType.NONE
                )
                assert abs(nxt.fatigue - state.fatigue) <= 1


def test_invalid_transition_inputs(model):
    with pytest.raises(ValueError, match="terminal"):
        model.outcomes(replace(initial_state(), t=N_STEPS), Action(Stance.BALANCED, SubType.NONE))
    with pytest.raises(ValueError, match="substitutions left"):
        model.outcomes(
            replace(initial_state(), subs_left=0), Action(Stance.BALANCED, SubType.ATTACKING)
        )


def test_reference_features_and_sub_fatigue_reset():
    state = initial_state()
    action = Action(Stance.BALANCED, SubType.NONE)
    assert np.array_equal(features(state, action), [1] + [0] * (len(FEATURE_NAMES) - 1))
    x = features(replace(state, fatigue=Fatigue.HIGH, t=9), replace(action, sub=SubType.ATTACKING))
    assert x[FEATURE_NAMES.index("fatigue:MID")] == 1
    assert x[FEATURE_NAMES.index("fatigue:HIGH")] == 0
    assert x[FEATURE_NAMES.index("second_half")] == 1
    assert x[FEATURE_NAMES.index("sub:ATTACKING")] == 1


def test_save_load_and_invalid_schema(model, tmp_path):
    path = tmp_path / "nested/params.json"
    model.save(path)
    restored = DataTransitionModel.load(path)
    for state in (initial_state(), State(17, 2, 1, -1, Fatigue.HIGH)):
        for action in legal_actions(state):
            assert restored.goal_rates(state, action) == model.goal_rates(state, action)
            assert restored.outcomes(state, action) == model.outcomes(state, action)
    payload = json.loads(path.read_text())
    payload["feature_names"].reverse()
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="schema"):
        DataTransitionModel.load(path)


def test_reject_nonfinite_or_invalid_parameter_distributions(model):
    coefficients = model.coef_for.copy()
    coefficients[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        DataTransitionModel(
            coefficients, model.coef_against, model.fatigue_probabilities, model.red_probabilities
        )
    with pytest.raises(ValueError, match="sum to one"):
        DataTransitionModel(
            model.coef_for, model.coef_against, model.fatigue_probabilities, [1, 1, 1]
        )
    fatigue = model.fatigue_probabilities.copy()
    fatigue[0, 0, 0] = [0, 0, 1]
    with pytest.raises(ValueError, match="one-level"):
        DataTransitionModel(model.coef_for, model.coef_against, fatigue, model.red_probabilities)


def test_committed_model_solves_and_dominates_fixed_baselines(model):
    from soccer_coach.data.fit import policy_values
    from soccer_coach.sim.baselines import BASELINES

    values, policy = solve(model, RewardScheme.LEAGUE, sub_cost=0.02)
    reported = policy_values(model)
    assert set(reported) == {"optimal", *BASELINES}
    assert reported["optimal"] == values[initial_state()]
    assert len(policy) == sum(not state.is_terminal for state in all_states())
    assert 0 <= values[initial_state()] <= 3
    for name, baseline in BASELINES.items():
        fixed = evaluate_policy(model, baseline, RewardScheme.LEAGUE, sub_cost=0.02)
        assert reported[name] == fixed[initial_state()]
        assert values[initial_state()] >= fixed[initial_state()] - 1e-10


def test_numpy_poisson_recovers_known_count_coefficients():
    rng = np.random.default_rng(654)
    x = np.column_stack([np.ones(30000), rng.integers(0, 2, (30000, 3))])
    true = np.array([-2.0, 0.35, -0.3, 0.2])
    y = rng.poisson(np.exp(x @ true))
    fitted = fit_poisson(x, y, l2=0)
    # Sampling noise is judged against the fitted Fisher information, rather
    # than requiring a lucky fixed-seed count sample to equal its expectation.
    information = x.T @ (np.exp(x @ fitted)[:, None] * x)
    standard_errors = np.sqrt(np.diag(np.linalg.inv(information)))
    assert (np.abs(fitted - true) < 3.5 * standard_errors).all()
    assert np.max(np.abs(x.T @ (np.exp(x @ fitted) - y))) < 1e-4


def test_poisson_fractional_intercept_and_regularization():
    x = np.column_stack([np.ones(1000), np.tile([0, 1], 500)])
    y = np.where(x[:, 1] == 1, 0.2, 0.05)
    unpenalized = fit_poisson(x, y, l2=0)
    regularized = fit_poisson(x, y, l2=100)
    assert math.exp(unpenalized[1]) == pytest.approx(4)
    assert 0 < regularized[1] < unpenalized[1]
    assert np.exp(x @ regularized).mean() == pytest.approx(y.mean())
    assert np.exp(fit_poisson(x, np.zeros(len(x)))[0]) == pytest.approx(1e-12)
    assert poisson_log_likelihood(np.array([0, 1, 2]), np.ones(3)) == pytest.approx(
        (-3 - math.log(2)) / 3
    )


def test_zero_prior_is_exactly_the_original_poisson_fit():
    rng = np.random.default_rng(43)
    x = np.column_stack([np.ones(800), rng.integers(0, 2, (800, 3))])
    y = rng.poisson(np.exp(x @ [-1.5, 0.4, -0.3, 0.2]))
    for alpha in (0, 1, 100):
        assert np.array_equal(
            fit_poisson(x, y, l2=alpha),
            fit_poisson(x, y, l2=alpha, prior_mean=np.zeros(x.shape[1])),
        )


def test_prior_precision_limits_and_map_score_equations():
    x = np.column_stack([np.ones(900), np.tile(np.eye(3)[:, :2], (300, 1))])
    y = np.exp(x @ [-2.0, 0.4, -0.2])
    centre = np.array([0, math.log(0.55), math.log(1.35)])
    assert np.array_equal(fit_poisson(x, y, l2=0, prior_mean=centre), fit_poisson(x, y, l2=0))
    for alpha in (0.1, 100, 1e8):
        coef = fit_poisson(x, y, l2=alpha, prior_mean=centre)
        score = x.T @ (np.exp(x @ coef) - y)
        score[1:] += alpha * (coef[1:] - centre[1:])
        assert np.max(np.abs(score)) < 1e-5
        # Flat intercept prior keeps the observed mean, even with a strong prior.
        assert np.exp(x @ coef).mean() == pytest.approx(y.mean(), rel=1e-7)
    assert coef[1:] == pytest.approx(centre[1:], abs=1e-6)


@pytest.mark.parametrize("centre", [[0], [0, np.nan], [[0, 0]], [0, np.inf]])
def test_reject_invalid_prior_mean(centre):
    with pytest.raises(ValueError, match="prior_mean"):
        fit_poisson(np.ones((4, 2)), np.ones(4), prior_mean=centre)


def test_zero_targets_and_unobserved_columns_retain_the_map_prior():
    x = np.column_stack([np.ones(20), np.zeros(20)])
    centre = np.array([0, math.log(1.35)])
    coef = fit_poisson(x, np.zeros(20), l2=1, prior_mean=centre)
    assert coef[1] == centre[1]
    assert math.exp(coef[0]) == pytest.approx(1e-12)
    coef = fit_poisson(x, np.full(20, 0.2), l2=1, prior_mean=centre)
    assert coef[1] == pytest.approx(centre[1])
    assert np.exp(x @ coef) == pytest.approx(np.full(20, 0.2))


def test_toy_prior_is_only_direct_reference_coded_action_effects():
    from soccer_coach.data.priors import toy_prior_means

    means = toy_prior_means()
    toy = ToyTransitionModel()
    state = initial_state()
    reference = np.array(toy.goal_rates(state, Action(Stance.BALANCED, SubType.NONE)))
    assert means.shape == (2, len(FEATURE_NAMES))
    for j, name in enumerate(FEATURE_NAMES):
        if not name.startswith(("stance:", "sub:")):
            assert (means[:, j] == 0).all()
    for action in legal_actions(state):
        expected = np.array(toy.goal_rates(state, action)) / reference
        assert np.exp(means @ features(state, action)) == pytest.approx(expected)


def test_hybrid_unobserved_actions_use_prior_and_bootstrap_keeps_it(synthetic_table):
    from soccer_coach.data.fit import bootstrap_coefficients, fit_model
    from soccer_coach.data.priors import toy_prior_means

    table = synthetic_table.iloc[:720].assign(stance_proxy="BALANCED", sub_type="NONE")
    fitted = fit_model(table, prior="toy", l2=10)
    action_indices = [
        j for j, name in enumerate(FEATURE_NAMES) if name.startswith(("stance:", "sub:"))
    ]
    means = toy_prior_means()
    for side, coef in enumerate((fitted.coef_for, fitted.coef_against)):
        assert np.array_equal(coef[action_indices], means[side, action_indices])
    # Inspect refits via a stand-in that records their means, not row-level draws.
    from unittest.mock import patch

    from soccer_coach.data import fit

    with patch.object(fit, "_fit_coefficients", wraps=fit._fit_coefficients) as refit:
        bootstrap_coefficients(table, fitted, bootstrap=2)
    assert refit.call_count == 2
    for call in refit.call_args_list:
        assert np.array_equal(call.kwargs["prior_means"], means)
    mle = fit_model(table, prior="toy", l2=0)
    assert (mle.coef_for[action_indices] == 0).all()


def test_hybrid_cli_defaults_preserve_original_artifacts(
    synthetic_table, tmp_path, monkeypatch, capsys
):
    from soccer_coach.data import fit

    source = tmp_path / "intervals.csv"
    synthetic_table.iloc[:720].to_csv(source, index=False)
    original = tmp_path / "params.json"
    original.write_text("original parameters")
    original_report = tmp_path / "REPORT.md"
    original_report.write_text("original report")
    monkeypatch.setattr(fit, "DEFAULT_PARAMS", original)
    monkeypatch.setattr(fit, "policy_values", lambda model: {"optimal": 1.5})
    fit.main(["--input", str(source), "--prior", "toy", "--bootstrap", "2"])
    restored = DataTransitionModel.load(tmp_path / "params_hybrid.json")
    report = (tmp_path / "REPORT_HYBRID.md").read_text()
    assert original.read_text() == "original parameters"
    assert original_report.read_text() == "original report"
    assert restored.metadata["prior"] == "toy"
    assert restored.metadata["selected"]["alpha_prior"] in restored.metadata["alpha_prior_grid"]
    assert "Selected alpha_prior=" in report
    assert "Toy for | Toy against | Data for | Data against | Hybrid for | Hybrid against" in report
    assert "optimal | 1.500000" in report
    for name in ("constant", "toy", "data", "state_only", "hybrid"):
        assert f"| {name} |" in report
    assert "Saved parameters" in capsys.readouterr().out


@pytest.mark.parametrize("target", [[-1, 0], [np.nan, 1], [np.inf, 0]])
def test_bad_poisson_targets(target):
    with pytest.raises(ValueError, match="nonnegative"):
        fit_poisson(np.ones((2, 1)), np.array(target))


@pytest.mark.parametrize("tolerance", [math.nan, math.inf, -math.inf, 0, -1])
def test_poisson_rejects_invalid_tolerance(tolerance):
    with pytest.raises(ValueError, match="convergence"):
        fit_poisson(np.ones((2, 1)), np.ones(2), tolerance=tolerance)


@pytest.mark.parametrize("log_rate", [-1000, -30, 30, 1000])
def test_goal_rates_clamp_each_linear_predictor(model, log_rate):
    us, them = np.zeros(len(FEATURE_NAMES)), np.zeros(len(FEATURE_NAMES))
    us[0], them[0] = log_rate, -log_rate
    extreme = DataTransitionModel(us, them, model.fatigue_probabilities, model.red_probabilities)
    state = State(10, -1, 2, 1, Fatigue.HIGH)
    action = Action(Stance.ATTACKING, SubType.ATTACKING)
    expected = math.exp(max(-30, min(30, log_rate)))
    opposite = math.exp(max(-30, min(30, -log_rate)))
    assert extreme.goal_rates(state, action) == pytest.approx([expected, opposite], abs=0)
    assert sum(p for _, p in extreme.outcomes(state, action)) == pytest.approx(1)


def test_laplace_smoothing_and_unsmoothed_counts():
    assert laplace_probabilities(np.array([10, 0, 0]), 1) == pytest.approx(
        [11 / 13, 1 / 13, 1 / 13]
    )
    assert laplace_probabilities(np.array([3, 1, 0]), 0) == pytest.approx([0.75, 0.25, 0])
    assert laplace_probabilities(np.zeros(3), 0) == pytest.approx([1 / 3] * 3)
    with pytest.raises(ValueError, match="smoothing"):
        laplace_probabilities(np.zeros(3), -1)


@pytest.fixture(scope="module")
def synthetic_table():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(21)
    toy = ToyTransitionModel()
    rows = []
    # Independent factorial observations deliberately cover sparse tactical and
    # manpower cells. They test the regression, not a causal coaching policy.
    for i in range(10800):
        t = (i // 2) % 18
        state = State(
            t, int(rng.integers(-2, 3)), 5, int(rng.integers(-1, 2)), Fatigue(int(rng.integers(3)))
        )
        action = Action(Stance(int(rng.integers(3))), SubType(int(rng.integers(4))))
        rates = toy.goal_rates(state, action)
        goals = rng.poisson(rates)
        xg = rng.gamma(8, np.array(rates) / 8)
        rows.append(
            dict(
                match_id=i // 36,
                team="A" if i % 2 == 0 else "B",
                t=t,
                score_diff=state.score_diff,
                subs_left=state.subs_left,
                man_adv=state.man_adv,
                fatigue=state.fatigue.name,
                stance_proxy=action.stance.name,
                sub_type=action.sub.name,
                xg_for=xg[0],
                xg_against=xg[1],
                goals_for=goals[0],
                goals_against=goals[1],
                red_cards_for=0,
                red_cards_against=0,
            )
        )
    return pd.DataFrame(rows)


def test_toy_goal_rate_multipliers_recovered_from_synthetic_xg(synthetic_table):
    from soccer_coach.data.fit import fit_model

    fitted = fit_model(synthetic_table, l2=0.01)
    for name, for_expected, against_expected in (
        ("stance:ATTACKING", 1.35, 1.55),
        ("stance:DEFENSIVE", 0.55, 0.75),
        ("sub:ATTACKING", 1.1, 1.15),
        ("man:1", 1.35, 0.7),
        ("fatigue:HIGH", 0.78, 1.25),
        ("score:2", 1.0, 1.24),
    ):
        index = FEATURE_NAMES.index(name)
        assert math.exp(fitted.coef_for[index]) == pytest.approx(for_expected, rel=0.06)
        assert math.exp(fitted.coef_against[index]) == pytest.approx(against_expected, rel=0.06)
    # Calibration changes only intercepts and preserves each training goal mean.
    from soccer_coach.data.fit import predict_rates

    assert predict_rates(fitted, synthetic_table).mean(axis=0) == pytest.approx(
        synthetic_table[["goals_for", "goals_against"]].mean().to_numpy(), rel=1e-7
    )


@pytest.mark.parametrize("prior", ["zero", "toy"])
def test_match_split_and_selection_never_look_at_test(synthetic_table, prior):
    from soccer_coach.data.fit import split_matches, train_pipeline
    from soccer_coach.data.statsbomb import fatigue_training_matches

    table = synthetic_table.iloc[:720].copy()  # 20 whole matches
    split = split_matches(table)
    assert split["train"] == fatigue_training_matches(table.match_id.tolist())
    assert [len(split[name]) for name in ("train", "held_out", "test")] == [14, 3, 3]
    assert split == split_matches(table.sample(frac=1, random_state=3))
    assert not set(split["train"]) & (set(split["held_out"]) | set(split["test"]))
    assert not set(split["held_out"]) & set(split["test"])
    table["fatigue_minutes"] = table.t * 5.0
    options = dict(
        l2_grid=(1.0, 10.0),
        k_grid=(0.1, 1.0),
        bootstrap=2,
        prior=prior,
        alpha_prior_grid=(0.1, 10.0),
    )
    fitted, report = train_pipeline(table, **options)
    changed = table.copy()
    test = changed.match_id.isin(split["test"])
    changed.loc[test, ["xg_for", "xg_against", "goals_for", "goals_against"]] = 100
    changed.loc[test, "fatigue_minutes"] = 1000
    again, changed_report = train_pipeline(changed, **options)
    assert np.array_equal(fitted.coef_for, again.coef_for)
    assert np.array_equal(fitted.coef_against, again.coef_against)
    assert np.array_equal(fitted.fatigue_probabilities, again.fatigue_probabilities)
    assert report["selected"] == changed_report["selected"]
    assert report["bootstrap"] == changed_report["bootstrap"]
    assert report["ablation"] == changed_report["ablation"]
    assert report["held_out_goal_ll_by_model"] == changed_report["held_out_goal_ll_by_model"]
    assert report["test_goal_ll"] != changed_report["test_goal_ll"]
    if prior == "toy":
        assert report["data_reference"] == changed_report["data_reference"]
        assert (
            report["selected"]["alpha_prior"]
            == max(report["goal_trials"], key=lambda trial: trial["held_out_goal_ll"])["l2"]
        )
        assert set(report["test_goal_ll"]) == {"constant", "toy", "data", "state_only", "hybrid"}


def test_frequency_pairing_projection_and_clipped_reds(synthetic_table):
    from soccer_coach.data.fit import fit_frequencies, red_observations

    table = synthetic_table.iloc[:4].copy()
    # Each team has exactly one adjacent snapshot, even though input is shuffled.
    table["fatigue"] = ["LOW", "LOW", "HIGH", "HIGH"]
    table["sub_type"] = "NONE"
    table["man_adv"] = 1  # clipped state does not erase another opponent dismissal
    table.loc[table.index[0], "red_cards_against"] = 1
    assert red_observations(table).tolist() == [2, 0, 0, 0]
    probabilities, reds, counts = fit_frequencies(table.sample(frac=1, random_state=0), 0)
    assert counts == {"fatigue_pairs": 2, "projected_fatigue_pairs": 2}
    assert probabilities[0, 0, 0].tolist() == [0, 1, 0]
    assert reds == pytest.approx([0.75, 0, 0.25])
    smoothed, reds, _ = fit_frequencies(table, 1)
    assert (reds > 0).all()
    for f in range(3):
        for half in range(2):
            for sub in range(2):
                for nxt in fatigue_support(f, bool(sub)):
                    assert smoothed[f, half, sub, nxt] > 0
    gapped = table.copy()
    gapped.loc[gapped.t == 1, "t"] = 3
    _, _, counts = fit_frequencies(gapped, 1)
    assert counts["fatigue_pairs"] == 0


def test_reject_stale_or_duplicated_tables(synthetic_table):
    from soccer_coach.data.fit import validate_intervals

    with pytest.raises(ValueError, match="rebuild"):
        validate_intervals(synthetic_table.drop(columns="red_cards_for"))
    table = synthetic_table.iloc[:2].copy()
    table.iloc[1] = table.iloc[0]
    with pytest.raises(ValueError, match="duplicate"):
        validate_intervals(table)


def test_fit_cli_writes_params_and_report_offline(synthetic_table, tmp_path, monkeypatch, capsys):
    from soccer_coach.data import fit

    table = synthetic_table.iloc[:720]
    source = tmp_path / "intervals.csv"
    table.to_csv(source, index=False)
    # Full solver integration is covered above; CLI focuses on orchestration/I/O.
    monkeypatch.setattr(fit, "policy_values", lambda model: {"optimal": 1.5})
    output = tmp_path / "fitted/params.json"
    fit.main(["--input", str(source), "--output", str(output), "--bootstrap", "2"])
    restored = DataTransitionModel.load(output)
    assert restored.metadata["policy_values"]["optimal"] == 1.5
    text = output.with_name("REPORT.md").read_text()
    assert "Mean goal log-likelihood" in text
    assert "Conditional association" in text
    assert "95% CI (for)" in text
    assert "state_only" in text
    assert "cannot be presented as causal effects" in text
    assert restored.metadata["bootstrap"]["replicates"] == 2
    assert restored.metadata["ablation"]["bootstrap"]["replicates"] == 2
    assert "Saved parameters" in capsys.readouterr().out


def test_match_bootstrap_toy_ci_and_reproducibility(synthetic_table):
    from soccer_coach.data.fit import bootstrap_coefficients, fit_model

    table = synthetic_table
    fitted = fit_model(table, l2=0.01)
    result = bootstrap_coefficients(table, fitted, bootstrap=40, seed=42)
    for name, side, truth in (
        ("stance:ATTACKING", "for", 1.35),
        ("stance:DEFENSIVE", "for", 0.55),
        ("stance:ATTACKING", "against", 1.55),
        ("fatigue:HIGH", "against", 1.25),
    ):
        low, high = result["coefficient_ci"][name][side]
        assert low < truth < high
    small = bootstrap_coefficients(table, fitted, bootstrap=2, seed=17)
    assert small == bootstrap_coefficients(
        table.sample(frac=1, random_state=11), fitted, bootstrap=2, seed=17
    )
    assert small != bootstrap_coefficients(table, fitted, bootstrap=2, seed=18)
    single = bootstrap_coefficients(table, fitted, bootstrap=1)
    assert single["replicates"] == 1
    assert all(low == high for ci in single["coefficient_ci"].values() for low, high in ci.values())
    with pytest.raises(ValueError, match="positive integer"):
        bootstrap_coefficients(table, fitted, bootstrap=0)


def test_bootstrap_resamples_whole_matches_with_multiplicity(synthetic_table, monkeypatch):
    from soccer_coach.data import fit

    table = synthetic_table.iloc[:180].copy()  # five matches, two teams each
    fitted = fit.fit_model(table)
    # Unique row targets allow inspection of cluster membership through refits.
    table["xg_for"] = np.arange(1, len(table) + 1)
    seen = []

    def inspect_refit(x, targets, goals, *, target, l2):
        ids = targets[:, 0].astype(int) - 1
        counts = np.bincount(ids, minlength=len(table))
        multiplicities = counts.reshape(5, 36)
        assert (multiplicities == multiplicities[:, :1]).all()
        assert multiplicities[:, 0].sum() == 5
        seen.append(multiplicities[:, 0])
        return [np.zeros(len(FEATURE_NAMES)) for _ in range(2)], [1.0, 1.0]

    monkeypatch.setattr(fit, "_fit_coefficients", inspect_refit)
    fit.bootstrap_coefficients(table, fitted, bootstrap=4)
    assert any((counts > 1).any() and (counts == 0).any() for counts in seen)


def test_state_only_ablation_removes_all_action_goal_features(synthetic_table, tmp_path):
    from soccer_coach.data.fit import design_matrix, fit_model, predict_rates

    table = synthetic_table.iloc[:720].copy()
    model = fit_model(table, feature_set="state_only")
    removed = [i for i, name in enumerate(FEATURE_NAMES) if name.startswith(("stance:", "sub:"))]
    assert (model.coef_for[removed] == 0).all()
    assert (model.coef_against[removed] == 0).all()
    changed = table.copy()
    changed["stance_proxy"], changed["sub_type"] = "DEFENSIVE", "NONE"
    assert np.array_equal(predict_rates(model, table), predict_rates(model, changed))
    assert np.array_equal(
        design_matrix(table, feature_set="state_only"),
        design_matrix(changed, feature_set="state_only"),
    )
    state = State(10, -1, 2, 1, Fatigue.HIGH)
    for action in legal_actions(state):
        assert model.goal_rates(state, action) == pytest.approx(
            predict_rates(
                model,
                table.iloc[:1].assign(
                    t=10,
                    score_diff=-1,
                    subs_left=2,
                    man_adv=1,
                    fatigue="HIGH",
                    stance_proxy=action.stance.name,
                    sub_type=action.sub.name,
                ),
            )[0]
        )
        assert sum(p for _, p in model.outcomes(state, action)) == pytest.approx(1)
    path = tmp_path / "ablation.json"
    model.save(path)
    restored = DataTransitionModel.load(path)
    assert restored.outcomes(state, Action(Stance.ATTACKING, SubType.ATTACKING)) == model.outcomes(
        state, Action(Stance.ATTACKING, SubType.ATTACKING)
    )


def test_frequency_log_likelihood_scores_factors_and_terminal_reds(synthetic_table, model):
    from soccer_coach.data.fit import frequency_log_likelihood

    table = synthetic_table.iloc[:4].copy()
    table["t"] = [16, 16, 17, 17]
    table["fatigue"] = ["LOW", "LOW", "MID", "MID"]
    table["sub_type"] = "NONE"
    table.loc[table.index[-1], "red_cards_for"] = 1
    fatigue = model.fatigue_probabilities.copy()
    fatigue[0, 1, 0] = [0.75, 0.25, 0]
    scored = DataTransitionModel(model.coef_for, model.coef_against, fatigue, [0.5, 0.25, 0.25])
    red_ll = (3 * math.log(0.5) + math.log(0.25)) / 4
    assert frequency_log_likelihood(scored, table) == pytest.approx(math.log(0.25) + red_ll)
    gapped = table.assign(t=[14, 14, 17, 17])
    assert frequency_log_likelihood(scored, gapped) == pytest.approx(red_ll)
    fatigue[0, 1, 0] = [1, 0, 0]
    zero = DataTransitionModel(model.coef_for, model.coef_against, fatigue, [1, 0, 0])
    assert frequency_log_likelihood(zero, table) == pytest.approx(1.25 * math.log(1e-300))


def test_exhausted_substitution_rows_are_excluded_before_splitting(synthetic_table):
    import pandas as pd

    from soccer_coach.data.fit import train_pipeline

    table = synthetic_table.iloc[:720].copy()
    exceptional = table.iloc[:1].assign(
        match_id=999, subs_left=0, sub_type="ATTACKING", goals_for=1000, xg_for=1000
    )
    options = dict(l2_grid=(1.0,), k_grid=(1.0,), bootstrap=1, feature_set="state_only")
    clean, expected = train_pipeline(table, **options)
    fitted, report = train_pipeline(pd.concat([table, exceptional], ignore_index=True), **options)
    assert report["excluded_exhausted_substitution_rows"] == 1
    assert report["split_match_ids"] == expected["split_match_ids"]
    assert report["sizes"] == expected["sizes"]
    assert report["test_goal_ll"] == expected["test_goal_ll"]
    np.testing.assert_array_equal(fitted.coef_for, clean.coef_for)
    np.testing.assert_array_equal(fitted.fatigue_probabilities, clean.fatigue_probabilities)
    assert report["input_sha256"] != expected["input_sha256"]  # provenance precedes exclusions


def test_input_fingerprints_use_canonical_modeled_columns(synthetic_table):
    from soccer_coach.data.fit import input_provenance

    table = synthetic_table.iloc[:36].copy()
    expected = input_provenance(table, include_frequencies=True)
    changed = table.sample(frac=1, random_state=7).iloc[:, ::-1].assign(diagnostic="unused")
    changed["t"] = changed.t.astype(float)
    changed["fatigue"] = changed.fatigue.map(lambda name: Fatigue[name].value)
    assert input_provenance(changed, include_frequencies=True) == expected
    red_free = table.drop(columns=["red_cards_for", "red_cards_against"])
    assert input_provenance(red_free)["input_sha256"] == expected["input_sha256"]
    changed.loc[changed.index[0], "red_cards_for"] = 1
    provenance = input_provenance(changed, include_frequencies=True)
    assert provenance["input_sha256"] == expected["input_sha256"]
    assert provenance["frequency_input_sha256"] != expected["frequency_input_sha256"]
    for column in expected["input_sha256_columns"]:
        altered = table.copy()
        if column == "team":
            altered.loc[altered.index[0], column] = "Other"
        elif column in ("fatigue", "stance_proxy", "sub_type"):
            enum = {"fatigue": Fatigue, "stance_proxy": Stance, "sub_type": SubType}[column]
            original = enum[altered.iloc[0][column]].value
            altered.loc[altered.index[0], column] = enum((original + 1) % len(enum)).name
        else:
            altered.loc[altered.index[0], column] += 1
        assert input_provenance(altered)["input_sha256"] != expected["input_sha256"]
    with_minutes = table.assign(fatigue_minutes=10.0)
    assert input_provenance(with_minutes)["input_sha256"] != expected["input_sha256"]
    assert input_provenance(with_minutes.assign(fatigue_minutes=11.0)) != input_provenance(
        with_minutes
    )


def test_report_describes_exact_reference_multipliers_and_test_reuse(synthetic_table):
    from soccer_coach.data.fit import render_report, train_pipeline

    _, report = train_pipeline(
        synthetic_table.iloc[:720],
        l2_grid=(1.0,),
        k_grid=(1.0,),
        bootstrap=1,
        feature_set="state_only",
    )
    report["coefficient_multipliers"]["man:1"] = {"for": 1.0, "against": 1.0}
    text = render_report(report)
    assert "attack unchanged; conceding unchanged" in text
    assert "same 35-match test split" in text
    assert "not new independent confirmatory test sets" in text


@pytest.mark.parametrize("feature_set", ["full", "state_only"])
def test_cached_outcomes_exactly_match_uncached_factorization(model, feature_set):
    from collections import defaultdict
    from itertools import product

    from soccer_coach.mdp.spaces import clip_score_diff

    fitted = DataTransitionModel(
        model.coef_for,
        model.coef_against,
        model.fatigue_probabilities,
        model.red_probabilities,
        metadata={"feature_set": feature_set},
    )
    for half, score, man, fatigue in product((0, 9), range(-2, 3), range(-1, 2), Fatigue):
        state = State(half, score, 5, man, fatigue)
        for action in legal_actions(state):
            x = features(state, action, include_actions=feature_set == "full")
            us, them = (
                -math.expm1(-math.exp(max(-30.0, min(30.0, float(x @ coef)))))
                for coef in (fitted.coef_for, fitted.coef_against)
            )
            goals = (
                (0, (1 - us) * (1 - them) + us * them),
                (1, us * (1 - them)),
                (-1, (1 - us) * them),
            )
            sub = action.sub is not SubType.NONE
            expected = defaultdict(float)
            for diff, pg in goals:
                for f, pf in enumerate(
                    fitted.fatigue_probabilities[fatigue, int(half >= 9), int(sub)]
                ):
                    for red, pr in zip((0, -1, 1), fitted.red_probabilities, strict=True):
                        probability = float(pg * pf * pr)
                        if probability:
                            nxt = State(
                                state.t + 1,
                                clip_score_diff(score + diff),
                                5 - sub,
                                max(-1, min(1, man + red)),
                                Fatigue(f),
                            )
                            expected[nxt] += probability
            assert fitted.outcomes(state, action) == list(expected.items())
            shifted = replace(state, t=half + 8, subs_left=1)
            assert fitted.outcomes(shifted, action) == [
                (replace(nxt, t=shifted.t + 1, subs_left=1 - sub), p) for nxt, p in expected.items()
            ]
    assert len(fitted._outcome_cache) == 1080


def test_outcome_cache_reuses_distribution_and_isolates_returned_lists(model, monkeypatch):
    fitted = DataTransitionModel(
        model.coef_for, model.coef_against, model.fatigue_probabilities, model.red_probabilities
    )
    state = initial_state()
    action = Action(Stance.ATTACKING, SubType.ATTACKING)
    expected = fitted.outcomes(state, action)

    def unexpected_prediction(*args):
        pytest.fail("warm transition distribution recomputed goal rates")

    monkeypatch.setattr(fitted, "goal_rates", unexpected_prediction)
    returned = fitted.outcomes(state, action)
    returned.clear()
    assert fitted.outcomes(state, action) == expected
    shifted = replace(state, t=8, subs_left=2)
    assert fitted.outcomes(shifted, action) == [
        (replace(nxt, t=9, subs_left=1), p) for nxt, p in expected
    ]
    assert len(fitted._outcome_cache) == 1
    with pytest.raises(ValueError, match="substitutions left"):
        fitted.outcomes(replace(state, subs_left=0), action)
    with pytest.raises(ValueError, match="terminal"):
        fitted.outcomes(replace(state, t=N_STEPS), action)
    assert model._outcome_cache is not fitted._outcome_cache


@pytest.mark.parametrize("feature_set", ["full", "state_only"])
def test_vectorized_dataset_features_and_toy_rates_match_public_models(
    synthetic_table, feature_set
):
    from soccer_coach.data.dataset import design_matrix, state_action, toy_goal_rates

    table = synthetic_table.iloc[:720].sample(frac=1, random_state=3).copy()
    # Mixed names/codes, nonconsecutive indices and every action/fatigue level.
    table["fatigue"] = table.fatigue.astype(object)
    table.loc[table.index[::2], "fatigue"] = table.loc[table.index[::2], "fatigue"].map(
        lambda name: Fatigue[name].value
    )
    pairs = [state_action(row) for row in table.itertuples()]
    expected = np.stack(
        [features(state, action, include_actions=feature_set == "full") for state, action in pairs]
    )
    assert np.array_equal(design_matrix(table, feature_set=feature_set), expected)
    toy = ToyTransitionModel()
    assert np.array_equal(toy_goal_rates(table), [toy.goal_rates(*pair) for pair in pairs])


def test_vectorized_fatigue_pairs_preserve_group_order_and_gaps(synthetic_table):
    from soccer_coach.data.dataset import fatigue_observations, state_action

    table = synthetic_table.iloc[:180].sample(frac=1, random_state=19).iloc[::2]
    expected, projected = [], 0
    for _, group in table.groupby(["match_id", "team"], sort=False):
        rows = list(group.sort_values("t").itertuples())
        for row, nxt in zip(rows, rows[1:], strict=False):
            if nxt.t != row.t + 1:
                continue
            state, action = state_action(row)
            sub = action.sub is not SubType.NONE
            observed = Fatigue[nxt.fatigue].value
            support = fatigue_support(state.fatigue, sub)
            target = min(support, key=lambda level: abs(level - observed))
            projected += target != observed
            expected.append((int(state.fatigue), int(state.t >= 9), int(sub), target))
    assert expected and projected
    assert fatigue_observations(table) == (expected, projected)


def test_grid_size_does_not_repeat_dataset_or_frequency_preparation(synthetic_table, monkeypatch):
    from collections import Counter

    from soccer_coach.data import dataset, fit

    calls = Counter()

    def track(module, name):
        original = getattr(module, name)

        def counted(*args, **kwargs):
            calls[name] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, counted)

    for module, name in (
        (dataset, "validate_intervals"),
        (fit, "design_matrix"),
        (fit, "fatigue_observations"),
        (fit, "red_observations"),
        (fit, "_frequency_counts"),
    ):
        track(module, name)
    table = synthetic_table.iloc[:720].copy()
    table["fatigue_minutes"] = table.t * 5.0
    results = []
    for strengths, smoothing in (((1.0,), (1.0,)), ((0.1, 1.0, 10.0), (0.1, 1.0, 10.0))):
        calls.clear()
        fit.train_pipeline(
            table,
            l2_grid=strengths,
            k_grid=smoothing,
            bootstrap=1,
            include_bootstrap=False,
            feature_set="state_only",
        )
        results.append(calls.copy())
    assert results[0] == results[1]
    assert calls["validate_intervals"] == calls["_frequency_counts"] == 1
    assert calls["fatigue_observations"] == calls["red_observations"] == 2


def test_hybrid_skips_discarded_data_reference_bootstrap(synthetic_table, monkeypatch):
    from soccer_coach.data import fit

    original = fit.bootstrap_coefficients
    calls = []

    def record(training, model, **kwargs):
        calls.append((model.metadata.get("prior", "zero"), model.metadata["feature_set"]))
        return original(training, model, **kwargs)

    monkeypatch.setattr(fit, "bootstrap_coefficients", record)
    _, report = fit.train_pipeline(
        synthetic_table.iloc[:720],
        l2_grid=(1.0,),
        k_grid=(1.0,),
        alpha_prior_grid=(1.0,),
        bootstrap=1,
        prior="toy",
    )
    assert calls == [("toy", "full"), ("zero", "state_only")]
    assert report["bootstrap"]["replicates"] == report["ablation"]["bootstrap"]["replicates"] == 1


def test_committed_ll_report_and_initial_value_are_preserved(model):
    from soccer_coach.data.report import render_report

    hybrid = model.metadata.get("prior") == "toy"
    report = DEFAULT_PARAMS.with_name("REPORT_HYBRID.md" if hybrid else "REPORT.md")
    assert render_report(model.metadata) == report.read_text(encoding="utf-8")
    values, _ = solve(model, RewardScheme.LEAGUE, sub_cost=0.02)
    expected = 1.5929647135316407 if hybrid else 1.726520955058014
    assert values[initial_state()] == pytest.approx(expected, abs=1e-12, rel=0)
