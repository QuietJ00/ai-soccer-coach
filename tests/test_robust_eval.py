import csv
import math
from dataclasses import replace

import pytest

from soccer_coach.data.transition_model import DataTransitionModel
from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import all_states, initial_state, legal_actions
from soccer_coach.mdp.toy_model import ToyParams, ToyTransitionModel
from soccer_coach.sim.baselines import BASELINES, chase_or_protect
from soccer_coach.sim.models import MODEL_NAMES
from soccer_coach.sim.robust_eval import (
    CROSS_CSV,
    CSV_FIELDS,
    MIX_SOURCE,
    RESULTS_DIR,
    ROBUST_CSV,
    RULE_SOURCE,
    SUMMARY_MD,
    W_TOYS,
    cross_rows,
    format_markdown,
    format_table,
    interpret,
    main,
    mix_name,
    robust_evaluate,
    star_name,
    write_csv,
)
from soccer_coach.solver.mixture import MixtureModel
from soccer_coach.solver.value_iteration import compile_model, evaluate_policy, solve

try:
    from test_fixtures import session_compiled_models, session_models
except ModuleNotFoundError:  # pragma: no cover
    from tests.test_fixtures import session_compiled_models, session_models

__all__ = ["session_compiled_models", "session_models"]

SUB_COST = 0.02


@pytest.fixture(scope="module")
def toy(session_models):
    return session_models["toy"]


@pytest.fixture(scope="module")
def data(session_models):
    return session_models["data"]


@pytest.fixture(scope="module")
def mix(toy, data):
    return MixtureModel([toy, data], [0.5, 0.5])


@pytest.fixture(scope="module")
def compiled_mix(mix):
    return compile_model(mix)


# ---------------------------------------------------------------- MixtureModel


def test_mixture_rejects_bad_weights(toy, data):
    for weights in ([0.5, 0.6], [1.0], [1.5, -0.5], [math.nan, 1.0], [0.3, 0.3]):
        with pytest.raises(ValueError):
            MixtureModel([toy, data], weights)
    with pytest.raises(ValueError):
        MixtureModel([], [])


def test_mixture_probabilities_sum_to_one_everywhere(mix):
    for s in all_states():
        if s.is_terminal:
            continue
        for a in legal_actions(s):
            out = mix.outcomes(s, a)
            assert sum(p for _, p in out) == pytest.approx(1.0, abs=1e-12)
            assert all(p >= 0 and nxt.t == s.t + 1 for nxt, p in out)
            assert len({nxt for nxt, _ in out}) == len(out)  # identical states merged


def test_mixture_is_weighted_sum_of_components(toy, data, mix):
    s = initial_state()
    for a in legal_actions(s):
        expected: dict = {}
        for model in (toy, data):
            for nxt, p in model.outcomes(s, a):
                expected[nxt] = expected.get(nxt, 0.0) + 0.5 * p
        got = dict(mix.outcomes(s, a))
        assert got.keys() == expected.keys()
        for nxt, p in expected.items():
            assert got[nxt] == pytest.approx(p, abs=1e-12)
        rates = [m.goal_rates(s, a) for m in (toy, data)]
        assert mix.goal_rates(s, a) == pytest.approx(
            tuple(0.5 * (x + y) for x, y in zip(*rates, strict=True))
        )


def test_weight_one_reproduces_toy(toy, data):
    pure = MixtureModel([toy, data], [1.0, 0.0])
    for s in all_states()[::37]:
        if s.is_terminal:
            continue
        for a in legal_actions(s):
            assert pure.outcomes(s, a) == toy.outcomes(s, a)
            assert pure.goal_rates(s, a) == toy.goal_rates(s, a)


def test_mixture_policy_evaluation_runs(session_compiled_models, compiled_mix):
    """V^pi under the mixture is computable (not necessarily the average of per-model V^pi)."""
    s0 = initial_state()
    v_mix = evaluate_policy(compiled_mix, chase_or_protect, RewardScheme.LEAGUE, SUB_COST)[s0]
    v_toy = evaluate_policy(
        session_compiled_models["toy"], chase_or_protect, RewardScheme.LEAGUE, SUB_COST
    )[s0]
    v_data = evaluate_policy(
        session_compiled_models["data"], chase_or_protect, RewardScheme.LEAGUE, SUB_COST
    )[s0]
    assert math.isfinite(v_mix) and 0.0 <= v_mix + 3 * SUB_COST and v_mix <= 3.0
    assert math.isfinite(0.5 * (v_toy + v_data))
    values, policy = solve(compiled_mix, RewardScheme.LEAGUE, sub_cost=SUB_COST)
    assert values[s0] >= v_mix - 1e-9  # pi*_mix is optimal on the mixture
    assert evaluate_policy(compiled_mix, policy, RewardScheme.LEAGUE, SUB_COST)[
        s0
    ] == pytest.approx(values[s0], abs=1e-9)


# ---------------------------------------------------------------- robust_eval


@pytest.fixture(scope="module")
def small_result(toy):
    """Two toy variants stand in for toy/data so the whole pipeline runs in a few seconds."""
    p = ToyParams()
    fake_data = ToyTransitionModel(replace(p, base_rate=p.base_rate * 1.4))
    return robust_evaluate(
        RewardScheme.LEAGUE, SUB_COST, {"toy": toy, "data": fake_data}, w_toys=(0.5, 1.0)
    )


def test_small_robust_eval_structure(small_result):
    r = small_result
    assert list(r.policies) == [
        mix_name(0.5),
        mix_name(1.0),
        star_name("toy"),
        star_name("data"),
        *BASELINES,
    ]
    assert len(r.rows) == len(r.policies) * 2
    for row in r.rows:
        assert row.regret >= -1e-9
        assert row.regret == pytest.approx(r.optimal[row.eval_model] - row.value)
        assert (row.w_toy is not None) == (row.solved_on == MIX_SOURCE)
    # the w_toy = 1 endpoint of the mixture is the toy optimum
    for m, w in (("toy", 1.0),):
        for e in ("toy", "data"):
            assert r.value(mix_name(w), e) == pytest.approx(r.value(star_name(m), e), abs=1e-9)
        assert r.value(star_name(m), m) == pytest.approx(r.optimal[m], abs=1e-9)
    summary = {s.policy: s for s in r.summary()}
    for name, s in summary.items():
        vals = [r.value(name, m) for m in r.optimal]
        assert s.worst == min(vals) and s.mean == pytest.approx(sum(vals) / len(vals))
    assert "M" in format_table(r) and len(interpret(r)) >= 3
    assert "| policy |" in format_markdown(r, RewardScheme.LEAGUE, SUB_COST)


def test_csv_schema(small_result, tmp_path):
    write_csv(small_result.rows, tmp_path / ROBUST_CSV)
    write_csv(cross_rows(small_result), tmp_path / CROSS_CSV)
    with (tmp_path / ROBUST_CSV).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == CSV_FIELDS
    assert len(rows) == len(small_result.rows)
    with (tmp_path / CROSS_CSV).open(encoding="utf-8") as f:
        cross = list(csv.DictReader(f))
    assert tuple(cross[0]) == CSV_FIELDS
    assert all(row["solved_on"] != MIX_SOURCE and row["w_toy"] == "" for row in cross)
    assert len(cross) == (2 + len(BASELINES)) * 2


def test_mixture_needs_toy_and_data(toy):
    with pytest.raises(ValueError):
        robust_evaluate(RewardScheme.LEAGUE, SUB_COST, {"toy": toy})


def test_hybrid_model_is_registered(session_models):
    assert MODEL_NAMES == ("toy", "data", "hybrid")
    hybrid = session_models["hybrid"]
    assert isinstance(hybrid, DataTransitionModel)
    s = initial_state()
    for a in legal_actions(s):
        assert sum(p for _, p in hybrid.outcomes(s, a)) == pytest.approx(1.0)
    assert hybrid.goal_rates(s, legal_actions(s)[0]) != session_models["data"].goal_rates(
        s, legal_actions(s)[0]
    )


def test_robust_eval_main_writes_files_and_prints_summary(
    small_result, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(
        "soccer_coach.sim.robust_eval.robust_evaluate", lambda *a, **k: small_result
    )
    main(["--out-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert "강건 정책 평가" in out and "해석" in out
    assert (tmp_path / ROBUST_CSV).is_file()
    assert (tmp_path / CROSS_CSV).is_file()
    md = (tmp_path / SUMMARY_MD).read_text(encoding="utf-8")
    assert "# Robust policy evaluation" in md and "## 해석" in md


def _read(name):
    with (RESULTS_DIR / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_committed_results_match_schema():
    """The committed CSVs (read by viz/) cover every policy x model of the default run."""
    n_policies = len(W_TOYS) + len(MODEL_NAMES) + len(BASELINES)
    robust = _read(ROBUST_CSV)
    assert tuple(robust[0]) == CSV_FIELDS
    assert len(robust) == n_policies * len(MODEL_NAMES)
    assert {r["eval_model"] for r in robust} == set(MODEL_NAMES)
    assert {r["w_toy"] for r in robust if r["solved_on"] == MIX_SOURCE} == {
        f"{w:.2f}" for w in W_TOYS
    }
    assert {r["solved_on"] for r in robust} == {MIX_SOURCE, RULE_SOURCE, *MODEL_NAMES}
    for r in robust:
        assert float(r["regret"]) >= -1e-6
    cross = _read(CROSS_CSV)
    assert tuple(cross[0]) == CSV_FIELDS
    assert len(cross) == (len(MODEL_NAMES) + len(BASELINES)) * len(MODEL_NAMES)
