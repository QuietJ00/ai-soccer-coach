import csv
import io
from pathlib import Path

import pytest

from soccer_coach.data.transition_model import DataTransitionModel
from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import initial_state, legal_actions
from soccer_coach.mdp.toy_model import ToyTransitionModel
from soccer_coach.sim import benchmark, demo, live
from soccer_coach.sim.cross_eval import (
    CSV_FIELDS,
    DEFAULT_CSV,
    cross_evaluate,
    disagreement,
    main,
    mdp_name,
    representative_states,
)
from soccer_coach.sim.models import MODEL_NAMES, load_model
from soccer_coach.solver.value_iteration import solve

SUB_COST = 0.02


@pytest.fixture(scope="module")
def models():
    return {name: load_model(name) for name in MODEL_NAMES}


@pytest.fixture(scope="module")
def result(models):
    return cross_evaluate(RewardScheme.LEAGUE, SUB_COST, models)


def test_load_model_default_is_toy_and_data_is_fitted():
    assert isinstance(load_model(), ToyTransitionModel)
    assert isinstance(load_model("toy"), ToyTransitionModel)
    assert isinstance(load_model("data"), DataTransitionModel)
    with pytest.raises(ValueError):
        load_model("nope")  # type: ignore[arg-type]


def test_data_model_outcomes_sum_to_one(models):
    s = initial_state()
    for a in legal_actions(s):
        assert sum(p for _, p in models["data"].outcomes(s, a)) == pytest.approx(1.0)


def test_diagonal_matches_solve(models, result):
    for name, model in models.items():
        values, _ = solve(model, RewardScheme.LEAGUE, sub_cost=SUB_COST)
        v_star = values[initial_state()]
        assert result.value(mdp_name(name), name) == pytest.approx(v_star, abs=1e-9)
        assert result.optimal[name] == pytest.approx(v_star, abs=1e-9)


def test_table_covers_every_pair_and_regret_is_nonnegative(result):
    assert len(result.rows) == (len(MODEL_NAMES) + 3) * len(MODEL_NAMES)
    for row in result.rows:
        assert row.regret >= -1e-9
        assert row.regret == pytest.approx(row.optimal_points - row.expected_points)
        assert (row.kind == "mdp") == bool(row.solved_on)


def test_policy_disagreement(result):
    toy, data = result.policies[mdp_name("toy")], result.policies[mdp_name("data")]
    assert disagreement(toy, toy) == (0.0, 0.0)
    any_diff, stance_diff = disagreement(toy, data)
    assert 0.0 <= stance_diff <= any_diff <= 1.0
    assert [(s.t * 5, s.score_diff) for s in representative_states()] == [(70, -1), (80, 1)]


def test_cli_prints_table_and_writes_csv(tmp_path, capsys):
    out = tmp_path / "cross_eval.csv"
    main(["--out", str(out)])
    text = capsys.readouterr().out
    assert "[1]" in text and "[2]" in text and "[3]" in text and "70분" in text
    with out.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == CSV_FIELDS
    assert len(rows) == (len(MODEL_NAMES) + 3) * len(MODEL_NAMES)


def test_default_csv_path_is_gitignored_runs_dir(tmp_path, monkeypatch, capsys):
    assert DEFAULT_CSV == Path("runs/cross_eval.csv")
    assert "presentation" not in DEFAULT_CSV.parts
    monkeypatch.chdir(tmp_path)
    main([])
    capsys.readouterr()
    assert (tmp_path / "runs" / "cross_eval.csv").is_file()
    assert not (tmp_path / "docs").exists()


def test_demo_runs_with_data_model(capsys):
    demo.main(["--model", "data", "--n-matches", "20"])
    text = capsys.readouterr().out
    assert "모델: data" in text and "90' 종료" in text and "MDP 정책" in text


def test_benchmark_runs_with_data_model(capsys):
    benchmark.main(["--model", "data", "--n", "3"])
    text = capsys.readouterr().out
    assert "data 모델로 계획" in text and "chase_or_protect" in text


def test_live_runs_with_data_model():
    out = io.StringIO()
    live.main(["--model", "data", "--minute", "75", "--score", "1-0"], out=out)
    assert "경기 종료" in out.getvalue()


def test_csv_schema_and_line_endings_match_robust_eval(tmp_path, capsys):
    from soccer_coach.sim import robust_eval

    out = tmp_path / "cross_eval.csv"
    main(["--out", str(out)])
    raw = out.read_bytes()
    assert b"\r\n" not in raw
    with out.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == robust_eval.CSV_FIELDS
    assert {r["solved_on"] for r in rows if not r["policy"].startswith("pi_star_")} == {
        robust_eval.RULE_SOURCE
    }
    committed = robust_eval.RESULTS_DIR / robust_eval.CROSS_CSV
    with committed.open(encoding="utf-8") as f:
        assert tuple(next(csv.reader(f))) == robust_eval.CSV_FIELDS


def test_policy_diff_covers_every_model_pair(tmp_path, capsys):
    main(["--out", str(tmp_path / "x.csv")])
    text = capsys.readouterr().out
    for i, m1 in enumerate(MODEL_NAMES):
        for m2 in MODEL_NAMES[i + 1 :]:
            assert f"π*({m1}) vs π*({m2})" in text
