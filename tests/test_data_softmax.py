"""Offline softmax recovery, event alignment, selection isolation and CLI checks."""

import json

import numpy as np
import pytest

from soccer_coach.data.softmax_model import (
    SoftmaxModel,
    categorical_log_likelihood,
    fit_softmax,
    poisson_three_class,
    predict_probabilities,
    three_class_labels,
)
from soccer_coach.data.transition_model import FEATURE_NAMES, features
from soccer_coach.mdp.spaces import Action, Fatigue, Stance, State, SubType
from soccer_coach.mdp.toy_model import ToyTransitionModel


def test_stable_predictions_are_distributions():
    x = np.array([[1, -1000], [1, 0], [1, 1000]], dtype=float)
    p = predict_probabilities(x, np.array([[0, 0], [2, -2]]))
    assert np.isfinite(p).all()
    assert (p >= 0).all()
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-14)
    np.testing.assert_allclose(p[1], [1 / 3] * 3)
    assert p[0, 1] == 1 and p[2, 0] == 1


@pytest.mark.parametrize("rates", [[[0, 0], [0, 1], [1, 0]], [[0.1, 0.2], [1000, 2000]]])
def test_poisson_three_class_normalizes_even_at_extreme_rates(rates):
    rates = np.array(rates, dtype=float)
    probabilities = poisson_three_class(rates)
    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-14)
    for pair, p in zip(rates, probabilities, strict=True):
        if max(pair) > 10:
            continue
        u, v = -np.expm1(-pair)
        expected = np.array([u * (1 - v), (1 - u) * v, (1 - u) * (1 - v)]) / (1 - u * v)
        np.testing.assert_allclose(p, expected, atol=1e-14)


def test_both_scoring_exclusion_and_multiple_goals_have_one_shared_event():
    keep, labels = three_class_labels([[0, 0], [2, 0], [0, 3], [1, 1], [2, 1], [1, 2]])
    assert keep.tolist() == [True, True, True, False, False, False]
    assert labels.tolist() == [2, 0, 1]
    p = np.array([[0.1, 0.2, 0.7], [0.3, 0.3, 0.4], [0.2, 0.5, 0.3]])
    assert categorical_log_likelihood(labels, p) == pytest.approx(np.log([0.7, 0.3, 0.5]).mean())


def test_recovers_toy_class_probabilities_from_synthetic_counts():
    rng = np.random.default_rng(53)
    state = State(0, 0, 3, 0, Fatigue.LOW)
    actions = [Action(stance, SubType.NONE) for stance in Stance]
    toy = ToyTransitionModel()
    rates = np.array([toy.goal_rates(state, action) for action in actions])
    groups = np.repeat(np.arange(3), 20000)
    goals = rng.poisson(rates[groups])
    keep, labels = three_class_labels(goals)
    # Three stance groups are saturated; no approximation to toy log-odds is needed.
    x = np.column_stack((np.ones(keep.sum()), groups[keep] == 1, groups[keep] == 2))
    beta = fit_softmax(x, labels, l2=0.01)
    probe = np.array([[1, 0, 0], [1, 1, 0], [1, 0, 1]])
    np.testing.assert_allclose(
        predict_probabilities(probe, beta), poisson_three_class(rates), atol=0.008
    )
    # An independent first-order optimality check for both class blocks.
    residual = predict_probabilities(x, beta)[:, :2] - np.eye(3)[labels, :2]
    gradient = x.T @ residual
    gradient[1:] += 0.01 * beta[1:]
    np.testing.assert_allclose(gradient, 0, atol=1e-4)


def test_large_l2_shrinks_slopes_toward_zero_and_preserves_class_means():
    rng = np.random.default_rng(7)
    x = np.column_stack((np.ones(6000), rng.normal(size=(6000, 2))))
    truth = np.array([[-1.5, -1.0], [1.0, -0.8], [-0.5, 0.7]])
    probabilities = predict_probabilities(x, truth)
    labels = (rng.random(len(x))[:, None] > probabilities.cumsum(axis=1)).sum(axis=1)
    weak = fit_softmax(x, labels, l2=0.1)
    strong = fit_softmax(x, labels, l2=1e8)
    assert np.linalg.norm(strong[1:]) < 1e-4 * np.linalg.norm(weak[1:])
    np.testing.assert_allclose(
        predict_probabilities(x, strong).mean(axis=0),
        np.bincount(labels, minlength=3) / len(labels),
        atol=1e-8,
    )


@pytest.mark.parametrize("l2", [-1, np.nan, np.inf])
def test_rejects_invalid_l2(l2):
    with pytest.raises(ValueError, match="L2"):
        fit_softmax(np.ones((3, 1)), np.arange(3), l2=l2)


def test_rejects_missing_classes_and_invalid_observations():
    with pytest.raises(ValueError, match="three classes"):
        fit_softmax(np.ones((3, 1)), [0, 0, 1])
    with pytest.raises(ValueError, match="intercept"):
        fit_softmax(np.zeros((3, 1)), np.arange(3))
    with pytest.raises(ValueError, match="nonnegative integers"):
        three_class_labels([[0.5, 0]])
    with pytest.raises(ValueError, match="nonnegative"):
        poisson_three_class([[-1, 0]])
    with pytest.raises(ValueError, match="sum to one"):
        categorical_log_likelihood([0], [[0.2, 0.2, 0.2]])


@pytest.fixture
def interval_table():
    pd = pytest.importorskip("pandas")
    rng, toy = np.random.default_rng(2026), ToyTransitionModel()
    rows = []
    for match in range(24):
        for t in range(18):
            for team in ("A", "B"):
                state = State(t, int(rng.integers(-2, 3)), 3, 0, Fatigue(t // 6))
                action = Action(list(Stance)[rng.integers(3)], SubType.NONE)
                rates = toy.goal_rates(state, action)
                goals = rng.poisson(rates)
                rows.append(
                    dict(
                        match_id=match,
                        team=team,
                        t=t,
                        score_diff=state.score_diff,
                        subs_left=3,
                        man_adv=0,
                        fatigue=state.fatigue.name,
                        fatigue_minutes=t * 5.0,
                        stance_proxy=action.stance.name,
                        sub_type="NONE",
                        goals_for=goals[0],
                        goals_against=goals[1],
                        xg_for=rates[0],
                        xg_against=rates[1],
                    )
                )
    table = pd.DataFrame(rows)
    # Ensure exclusion behavior occurs in each match, with both perspectives retained.
    table.loc[table.t == 0, ["goals_for", "goals_against"]] = 1
    return table


def test_selection_never_uses_test_labels_or_fatigue(interval_table):
    from soccer_coach.data.fit import split_matches
    from soccer_coach.data.softmax_model import train_pipeline

    split = split_matches(interval_table)
    options = dict(l2_grid=(0.1, 100.0), poisson_l2_grid=(1.0, 10.0))
    model, report = train_pipeline(interval_table, **options)
    changed = interval_table.copy()
    test = changed.match_id.isin(split["test"])
    changed.loc[test, ["goals_for", "goals_against", "xg_for", "xg_against"]] = [1, 0, 10, 0]
    changed.loc[test, "fatigue_minutes"] = 1000
    other, other_report = train_pipeline(changed, **options)
    np.testing.assert_array_equal(model.coefficients, other.coefficients)
    for key in ("split_match_ids", "selected_l2", "held_out_ll", "poisson_selected", "l2_trials"):
        assert report[key] == other_report[key]
    assert report["test_ll"] != other_report["test_ll"]
    assert report["split_match_ids"] == split
    for name, ids in split.items():
        rows = interval_table[interval_table.match_id.isin(ids)]
        keep, labels = three_class_labels(rows[["goals_for", "goals_against"]])
        assert report["sizes"][name]["evaluated_intervals"] == len(labels) == int(keep.sum())
        assert report["sizes"][name]["both_scored_excluded"] == int((~keep).sum())
    train = interval_table[interval_table.match_id.isin(split["train"])]
    _, y = three_class_labels(train[["goals_for", "goals_against"]])
    np.testing.assert_allclose(
        report["constant_probabilities"], np.bincount(y, minlength=3) / len(y)
    )


def test_model_serialization_shares_feature_contract_and_protects_poisson(tmp_path):
    beta = np.arange(len(FEATURE_NAMES) * 2).reshape(-1, 2) / 10
    model = SoftmaxModel(beta, metadata={"selected_l2": 10.0})
    path = tmp_path / "softmax_params.json"
    model.save(path)
    restored = SoftmaxModel.load(path)
    state, action = State(10, -1, 2, 1, Fatigue.HIGH), Action(Stance.ATTACKING, SubType.ATTACKING)
    np.testing.assert_allclose(
        restored.predict(state, action),
        predict_probabilities(features(state, action)[None], beta)[0],
    )
    assert restored.metadata == model.metadata
    protected = tmp_path / "params.json"
    protected.write_text("original")
    with pytest.raises(ValueError, match="overwrite"):
        model.save(protected)
    assert protected.read_text() == "original"
    payload = json.loads(path.read_text())
    payload["classes"] = list(reversed(payload["classes"]))
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="schema"):
        SoftmaxModel.load(path)


def test_cli_writes_report_offline(interval_table, tmp_path, capsys):
    from soccer_coach.data.softmax_model import main

    source, output = tmp_path / "intervals.csv", tmp_path / "fitted/softmax_params.json"
    interval_table.to_csv(source, index=False)
    main(["--input", str(source), "--output", str(output)])
    model = SoftmaxModel.load(output)
    assert set(model.metadata["test_ll"]) == {"constant", "toy", "poisson", "softmax"}
    report = output.with_name("REPORT_SOFTMAX.md").read_text()
    assert "Selected softmax L2=" in report
    assert "Both scored excluded" in report
    assert "For log-odds" in report
    assert "Stance proxy confounding is not solved" in report
    assert not output.with_name("params.json").exists()
    assert "Saved parameters" in capsys.readouterr().out


def test_cli_missing_data_exits_with_instructions_without_writing(tmp_path, capsys):
    from soccer_coach.data.softmax_model import main

    main(["--input", str(tmp_path / "missing.csv"), "--output", str(tmp_path / "softmax.json")])
    assert "No local interval data" in capsys.readouterr().out
    assert not (tmp_path / "softmax.json").exists()


def test_committed_softmax_parameters_load_offline():
    model = SoftmaxModel.load()
    state = State(10, -1, 2, 1, Fatigue.HIGH)
    for stance in Stance:
        probabilities = model.predict(state, Action(stance, SubType.NONE))
        assert np.isfinite(probabilities).all()
        assert (probabilities >= 0).all()
        assert probabilities.sum() == pytest.approx(1)
    assert len(model.metadata["split_match_ids"]["test"]) == 35
    assert not model.coefficients.flags.writeable


def test_committed_artifacts_share_scoring_provenance_and_test_split():
    from soccer_coach.data.transition_model import DEFAULT_PARAMS, DataTransitionModel

    softmax = SoftmaxModel.load().metadata
    for filename in ("params.json", "params_hybrid.json"):
        poisson = DataTransitionModel.load(DEFAULT_PARAMS.with_name(filename)).metadata
        for key in ("input_sha256", "input_sha256_columns", "split_match_ids"):
            assert poisson[key] == softmax[key]
        assert "red_cards_for" not in poisson["input_sha256_columns"]
        assert "red_cards_for" in poisson["frequency_input_sha256_columns"]
        assert poisson["frequency_input_sha256"] != poisson["input_sha256"]


def test_coefficients_are_copied_and_read_only(tmp_path):
    beta = np.zeros((len(FEATURE_NAMES), 2))
    model = SoftmaxModel(beta)
    beta[0, 0] = 10
    assert model.coefficients[0, 0] == 0
    with pytest.raises(ValueError, match="read-only"):
        model.coefficients[0, 0] = np.nan
    path = tmp_path / "softmax.json"
    model.save(path)
    assert not path.with_suffix(".json.tmp").exists()
    assert not SoftmaxModel.load(path).coefficients.flags.writeable


def test_save_preserves_existing_file_on_serialization_or_replace_failure(tmp_path, monkeypatch):
    from pathlib import Path

    path = tmp_path / "softmax.json"
    model = SoftmaxModel(np.zeros((len(FEATURE_NAMES), 2)))
    model.save(path)
    original = path.read_bytes()
    model.metadata["invalid"] = np.nan
    with pytest.raises(ValueError):
        model.save(path)
    assert path.read_bytes() == original
    model.metadata.clear()

    def fail_replace(temporary, target):
        assert temporary != target == path
        assert json.loads(temporary.read_text())["coefficients"] == model.coefficients.tolist()
        raise OSError("replacement failed")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="replacement failed"):
        model.save(path)
    assert path.read_bytes() == original


@pytest.mark.parametrize("missing", ["match_id", "team", "t", "subs_left", "sub_type", "goals_for"])
def test_pipeline_rejects_missing_columns_before_hashing_or_filtering(interval_table, missing):
    from soccer_coach.data.softmax_model import train_pipeline

    with pytest.raises(ValueError, match="missing columns"):
        train_pipeline(interval_table.drop(columns=missing))


@pytest.mark.parametrize("table", [None, [], {}, np.ones((2, 2))])
def test_pipeline_rejects_non_dataframe_inputs(table):
    from soccer_coach.data.softmax_model import train_pipeline

    with pytest.raises(ValueError, match="DataFrame"):
        train_pipeline(table)


def test_pipeline_excludes_exhausted_substitutions_before_split_and_fit(interval_table):
    import pandas as pd

    from soccer_coach.data.fit import input_provenance
    from soccer_coach.data.softmax_model import train_pipeline

    options = dict(l2_grid=(1.0,), poisson_l2_grid=(1.0,))
    clean, expected = train_pipeline(interval_table, **options)
    exceptional = interval_table.iloc[:1].assign(
        match_id=999,
        subs_left=0,
        sub_type="ATTACKING",
        xg_for=1000,
        goals_for=1000,
    )
    table = pd.concat([interval_table, exceptional], ignore_index=True)
    model, report = train_pipeline(table, **options)
    assert report["excluded_exhausted_substitution_rows"] == 1
    for key in ("split_match_ids", "sizes", "poisson_selected", "selected_l2", "test_ll"):
        assert report[key] == expected[key]
    np.testing.assert_array_equal(model.coefficients, clean.coefficients)
    assert report["input_sha256"] == input_provenance(table)["input_sha256"]
    assert report["input_sha256"] != expected["input_sha256"]


def test_report_describes_zero_log_odds_as_unchanged(interval_table):
    from soccer_coach.data.softmax_model import render_report, train_pipeline

    _, report = train_pipeline(interval_table, l2_grid=(1.0,), poisson_l2_grid=(1.0,))
    beta = np.zeros((len(FEATURE_NAMES), 2))
    beta[FEATURE_NAMES.index("stance:DEFENSIVE")] = [0.1, -0.1]
    text = render_report(SoftmaxModel(beta), report)
    assert "scoring odds unchanged; conceding odds unchanged" in text
    assert "scoring odds higher; conceding odds lower" in text


def test_blas_newton_hessian_matches_finite_difference_gradient(monkeypatch):
    rng = np.random.default_rng(65)
    x = np.column_stack((np.ones(120), rng.normal(size=(120, 3))))
    y = rng.choice(3, size=len(x), p=[0.2, 0.3, 0.5])
    l2 = 2.3
    beta = np.zeros((x.shape[1], 2))
    counts = np.bincount(y, minlength=3)
    beta[0] = np.log(counts[:2] / counts[2])
    penalty = np.full_like(beta, l2)
    penalty[0] = 0

    def gradient(flat):
        coefficients = flat.reshape(beta.shape)
        p = predict_probabilities(x, coefficients)[:, :2]
        return (x.T @ (p - np.eye(3)[y, :2]) + penalty * coefficients).ravel()

    step = np.eye(beta.size) * 1e-5
    numerical = np.column_stack(
        [(gradient(beta.ravel() + d) - gradient(beta.ravel() - d)) / 2e-5 for d in step]
    )
    original = np.linalg.lstsq
    checked = []

    def inspect(hessian, score, **kwargs):
        if not checked:
            np.testing.assert_allclose(hessian, numerical, atol=2e-8, rtol=2e-8)
            np.testing.assert_allclose(score, gradient(beta.ravel()), atol=1e-12)
            checked.append(True)
        return original(hessian, score, **kwargs)

    monkeypatch.setattr(np.linalg, "lstsq", inspect)
    fit_softmax(x, y, l2=l2)
    assert checked


def test_committed_softmax_ll_report_is_preserved():
    from soccer_coach.data.softmax_model import DEFAULT_OUTPUT, render_report

    model = SoftmaxModel.load()
    assert render_report(model, model.metadata) == DEFAULT_OUTPUT.with_name(
        "REPORT_SOFTMAX.md"
    ).read_text(encoding="utf-8")
