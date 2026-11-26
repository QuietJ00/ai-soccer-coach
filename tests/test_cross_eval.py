import csv
import io
from pathlib import Path

import pytest

from soccer_coach.data.transition_model import DataTransitionModel
from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import initial_state, legal_actions
from soccer_coach.mdp.toy_model import ToyTransitionModel
from soccer_coach.sim import benchmark, demo, live, robust_eval
from soccer_coach.sim.cross_eval import (
    CSV_FIELDS,
    DEFAULT_CSV,
    disagreement,
    format_policy_diff,
    main,
    mdp_name,
    representative_states,
)
from soccer_coach.sim.models import MODEL_NAMES, load_model

try:
    from test_fixtures import (
        cached_compiled_models,
        session_cross_eval,
        session_models,
        session_solutions,
    )
except ModuleNotFoundError:  # pragma: no cover - fallback when imported as package
    from tests.test_fixtures import (
        cached_compiled_models,
        session_cross_eval,
        session_models,
        session_solutions,
    )

__all__ = ["session_cross_eval", "session_models", "session_solutions"]


@pytest.fixture(scope="module")
def cli_run(tmp_path_factory):
    """Run cross_eval.main once against the pre-compiled session models."""
    out = tmp_path_factory.mktemp("cross_eval") / "cross_eval.csv"
    buf = io.StringIO()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(robust_eval, "load_models", cached_compiled_models)
        mp.setattr("sys.stdout", buf)
        main(["--out", str(out)])
    return buf.getvalue(), out


def test_load_model_default_is_toy_and_data_is_fitted(session_models):
    assert isinstance(load_model(), ToyTransitionModel)
    assert isinstance(session_models["toy"], ToyTransitionModel)
    assert isinstance(session_models["data"], DataTransitionModel)
    with pytest.raises(ValueError):
        load_model("nope")  # type: ignore[arg-type]


def test_data_model_outcomes_sum_to_one(session_models):
    s = initial_state()
    for a in legal_actions(s):
        assert sum(p for _, p in session_models["data"].outcomes(s, a)) == pytest.approx(1.0)


def test_diagonal_matches_solve(session_solutions, session_cross_eval):
    s0 = initial_state()
    for name, (values, _) in session_solutions.items():
        v_star = values[s0]
        assert session_cross_eval.value(mdp_name(name), name) == pytest.approx(v_star, abs=1e-9)
        assert session_cross_eval.optimal[name] == pytest.approx(v_star, abs=1e-9)


def test_table_covers_every_pair_and_regret_is_nonnegative(session_cross_eval):
    assert len(session_cross_eval.rows) == (len(MODEL_NAMES) + 3) * len(MODEL_NAMES)
    for row in session_cross_eval.rows:
        assert row.regret >= -1e-9
        assert row.regret == pytest.approx(row.optimal_points - row.expected_points)
        assert (row.kind == "mdp") == bool(row.solved_on)


def test_policy_disagreement(session_cross_eval):
    toy = session_cross_eval.policies[mdp_name("toy")]
    data = session_cross_eval.policies[mdp_name("data")]
    assert disagreement(toy, toy) == (0.0, 0.0)
    any_diff, stance_diff = disagreement(toy, data)
    assert 0.0 <= stance_diff <= any_diff <= 1.0
    assert [(s.t * 5, s.score_diff) for s in representative_states()] == [(70, -1), (80, 1)]


def test_cli_prints_table_and_writes_csv(cli_run):
    text, out = cli_run
    assert "[1]" in text and "[2]" in text and "[3]" in text and "70분" in text
    with out.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == CSV_FIELDS
    assert len(rows) == (len(MODEL_NAMES) + 3) * len(MODEL_NAMES)


def test_default_csv_path_is_gitignored_runs_dir(tmp_path, monkeypatch, capsys, session_cross_eval):
    assert DEFAULT_CSV == Path("runs/cross_eval.csv")
    assert "presentation" not in DEFAULT_CSV.parts
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "soccer_coach.sim.cross_eval.cross_evaluate", lambda *a, **k: session_cross_eval
    )
    main([])
    capsys.readouterr()
    assert (tmp_path / "runs" / "cross_eval.csv").is_file()
    assert not (tmp_path / "docs").exists()


def test_demo_runs_with_data_model(monkeypatch, capsys):
    monkeypatch.setattr(demo, "load_model", lambda n: cached_compiled_models()[n])
    demo.main(["--model", "data", "--n-matches", "20"])
    text = capsys.readouterr().out
    assert "모델: data" in text and "90' 종료" in text and "MDP 정책" in text


def test_benchmark_runs_with_data_model(monkeypatch, capsys):
    monkeypatch.setattr(benchmark, "load_model", lambda n: cached_compiled_models()[n])
    benchmark.main(["--model", "data", "--n", "3"])
    text = capsys.readouterr().out
    assert "data 모델로 계획" in text and "chase_or_protect" in text


def test_live_runs_with_data_model(monkeypatch):
    monkeypatch.setattr(live, "load_model", lambda n: cached_compiled_models()[n])
    out = io.StringIO()
    live.main(["--model", "data", "--minute", "75", "--score", "1-0"], out=out)
    assert "경기 종료" in out.getvalue()
    assert RewardScheme.LEAGUE.value == "league"


def test_csv_schema_and_line_endings_match_robust_eval(cli_run):
    _, out = cli_run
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


def test_policy_diff_covers_every_model_pair(session_cross_eval):
    text = format_policy_diff(session_cross_eval)
    for i, m1 in enumerate(MODEL_NAMES):
        for m2 in MODEL_NAMES[i + 1 :]:
            assert f"π*({m1}) vs π*({m2})" in text
