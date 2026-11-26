"""Fast tests for Stage 3 learning visualizations using small synthetic CSV fixtures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
from matplotlib.figure import Figure

from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import Action, Fatigue, Stance, SubType
from soccer_coach.sim.baselines import chase_or_protect, never_change
from soccer_coach.sim.benchmark import Benchmark, planned_policy_index, policy_index_of
from soccer_coach.viz.learning import (
    generate_learning_figures,
    plot_belief_probs,
    plot_choice_probs,
    plot_data_vs_toy_if_available,
    plot_model_vs_dqn,
    plot_online_learning,
    plot_opponent_performance,
    plot_overfitting_curve,
    plot_sub_cost_sensitivity,
    read_csv,
    write_csv,
)
from soccer_coach.viz.learning_compute import (
    CHOICE_REF_LABELS,
    WRONG_PRIOR_PARAMS,
    compute_online_data,
    wrong_prior_model,
)
from soccer_coach.viz.style import DATA_DIR


def _populate_fake_csvs(data_dir: Path) -> None:
    write_csv(
        data_dir / "references.csv",
        ["metric", "value"],
        [
            {"metric": "optimal_league", "value": "1.378"},
            {"metric": "best_baseline_league", "value": "1.259"},
            {"metric": "bench_untrained", "value": "1.126"},
            {"metric": "bench_wrong_prior", "value": "1.176"},
            {"metric": "bench_fixed_rule", "value": "1.174"},
            {"metric": "bench_nominal", "value": "1.284"},
            {"metric": "bench_oracle", "value": "1.305"},
        ],
    )
    write_csv(
        data_dir / "model_vs_dqn.csv",
        ["method", "episodes", "value", "agreement", "loss", "epsilon"],
        [
            {
                "method": "model_based",
                "episodes": 1000,
                "value": 1.25,
                "agreement": 0.65,
                "loss": 0.8,
                "epsilon": 0.2,
            },
            {
                "method": "model_based",
                "episodes": 2000,
                "value": 1.35,
                "agreement": 0.85,
                "loss": 0.6,
                "epsilon": 0.2,
            },
            {
                "method": "dqn",
                "episodes": 1000,
                "value": 1.05,
                "agreement": 0.25,
                "loss": 0.2,
                "epsilon": 0.8,
            },
            {
                "method": "dqn",
                "episodes": 2000,
                "value": 1.18,
                "agreement": 0.42,
                "loss": 0.1,
                "epsilon": 0.4,
            },
        ],
    )
    write_csv(
        data_dir / "online_learning.csv",
        ["matches", "heldout_value", "prior_wrong_value", "prior_correct_value", "epsilon"],
        [
            {
                "matches": 0,
                "heldout_value": 1.126,
                "prior_wrong_value": 1.176,
                "prior_correct_value": 1.284,
                "epsilon": 0.50,
            },
            {
                "matches": 20,
                "heldout_value": 1.10,
                "prior_wrong_value": 1.21,
                "prior_correct_value": 1.285,
                "epsilon": 0.40,
            },
            {
                "matches": 40,
                "heldout_value": 1.08,
                "prior_wrong_value": 1.27,
                "prior_correct_value": 1.283,
                "epsilon": 0.30,
            },
        ],
    )
    write_csv(
        data_dir / "overfitting.csv",
        [
            "matches",
            "random_heldout",
            "same_heldout",
            "same_train_opp",
            "scratch_random_heldout",
            "scratch_same_heldout",
        ],
        [
            {
                "matches": 0,
                "random_heldout": 1.176,
                "same_heldout": 1.176,
                "same_train_opp": 1.062,
                "scratch_random_heldout": 1.126,
                "scratch_same_heldout": 1.126,
            },
            {
                "matches": 20,
                "random_heldout": 1.21,
                "same_heldout": 1.05,
                "same_train_opp": 0.95,
                "scratch_random_heldout": 1.10,
                "scratch_same_heldout": 1.04,
            },
            {
                "matches": 40,
                "random_heldout": 1.27,
                "same_heldout": 1.13,
                "same_train_opp": 0.97,
                "scratch_random_heldout": 1.08,
                "scratch_same_heldout": 1.07,
            },
        ],
    )
    write_csv(
        data_dir / "belief_probs.csv",
        ["state_label", "stage", "p_score", "p_concede", "true_p_score", "true_p_concede"],
        [
            {
                "state_label": "0' 0:0",
                "stage": 0,
                "p_score": 0.333,
                "p_concede": 0.333,
                "true_p_score": 0.07,
                "true_p_concede": 0.07,
            },
            {
                "state_label": "0' 0:0",
                "stage": 10,
                "p_score": 0.14,
                "p_concede": 0.12,
                "true_p_score": 0.07,
                "true_p_concede": 0.07,
            },
            {
                "state_label": "0' 0:0",
                "stage": 100,
                "p_score": 0.08,
                "p_concede": 0.075,
                "true_p_score": 0.07,
                "true_p_concede": 0.07,
            },
            {
                "state_label": "60' 0:1 교체3",
                "stage": 0,
                "p_score": 0.333,
                "p_concede": 0.333,
                "true_p_score": 0.09,
                "true_p_concede": 0.10,
            },
            {
                "state_label": "60' 0:1 교체3",
                "stage": 10,
                "p_score": 0.16,
                "p_concede": 0.15,
                "true_p_score": 0.09,
                "true_p_concede": 0.10,
            },
            {
                "state_label": "60' 0:1 교체3",
                "stage": 100,
                "p_score": 0.10,
                "p_concede": 0.10,
                "true_p_score": 0.09,
                "true_p_concede": 0.10,
            },
        ],
    )
    choice_rows = []
    for st_lbl in ("60' 0:1 교체3", "75' 1:0 교체2"):
        for m, top_p in ((0, 1.0 / 12), (20, 0.45), (40, 0.85)):
            rem = (1.0 - top_p) / 11
            for aid in range(12):
                choice_rows.append(
                    {
                        "state_label": st_lbl,
                        "matches": m,
                        "action_idx": aid,
                        "action_short": f"A{aid}",
                        "stance": aid // 4,
                        "probability": top_p if aid == 0 else rem,
                    }
                )
    write_csv(
        data_dir / "choice_probs.csv",
        ["state_label", "matches", "action_idx", "action_short", "stance", "probability"],
        choice_rows,
    )
    write_csv(
        data_dir / "opponent_performance.csv",
        [
            "opponent_id",
            "oracle",
            "nominal",
            "online",
            "online_scratch",
            "fixed_rule",
            "gap_nominal",
            "gap_online",
            "gap_online_scratch",
            "gap_fixed_rule",
            "description",
        ],
        [
            {
                "opponent_id": i,
                "oracle": 1.30,
                "nominal": 1.28,
                "online": 1.27 - 0.005 * i,
                "online_scratch": 1.10 - 0.01 * i,
                "fixed_rule": 1.15,
                "gap_nominal": 0.02,
                "gap_online": 0.03 + 0.005 * i,
                "gap_online_scratch": 0.20 + 0.01 * i,
                "gap_fixed_rule": 0.15,
                "description": f"opp-{i}",
            }
            for i in range(1, 7)
        ],
    )
    write_csv(
        data_dir / "sub_cost_sensitivity.csv",
        ["sub_cost", "expected_points", "avg_subs"],
        [
            {"sub_cost": 0.0, "expected_points": 1.42, "avg_subs": 4.2},
            {"sub_cost": 0.02, "expected_points": 1.378, "avg_subs": 1.7},
            {"sub_cost": 0.10, "expected_points": 1.33, "avg_subs": 0.2},
        ],
    )


def test_all_learning_plot_functions_return_figures(tmp_path: Path) -> None:
    _populate_fake_csvs(tmp_path)
    refs = {r["metric"]: float(r["value"]) for r in read_csv(tmp_path / "references.csv")}

    figs = [
        plot_model_vs_dqn(read_csv(tmp_path / "model_vs_dqn.csv"), refs),
        plot_online_learning(read_csv(tmp_path / "online_learning.csv"), refs),
        plot_overfitting_curve(read_csv(tmp_path / "overfitting.csv")),
        plot_belief_probs(read_csv(tmp_path / "belief_probs.csv")),
        plot_choice_probs(read_csv(tmp_path / "choice_probs.csv")),
        plot_opponent_performance(read_csv(tmp_path / "opponent_performance.csv")),
        plot_sub_cost_sensitivity(read_csv(tmp_path / "sub_cost_sensitivity.csv")),
    ]
    for fig in figs:
        try:
            assert isinstance(fig, Figure)
            assert len(fig.axes) >= 1
        finally:
            plt.close(fig)


def test_generate_learning_figures_from_fake_csvs(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "figures"
    _populate_fake_csvs(data_dir)

    paths = generate_learning_figures(data_dir=data_dir, out_dir=out_dir)
    names = {p.name for p in paths}
    expected = {
        "learning_model_vs_dqn.png",
        "online_learning_curve.png",
        "overfitting_curve.png",
        "belief_probs_evolution.png",
        "choice_probs_evolution.png",
        "opponent_performance.png",
        "sub_cost_sensitivity.png",
    }
    assert expected.issubset(names)
    for p in paths:
        assert p.exists()
        assert 0 < p.stat().st_size < 1_000_000


def test_optional_data_vs_toy_handles_missing_module(tmp_path: Path) -> None:
    # Should not crash when DataTransitionModel is not yet merged
    result = plot_data_vs_toy_if_available(out_dir=tmp_path)
    assert result is None or result.exists()


def test_committed_online_csv_starts_at_never_change_and_includes_priors() -> None:
    """Issue #72: after #61 tie-break fix, from-scratch starts at ~1.126 (not 0.937)."""
    refs = {r["metric"]: float(r["value"]) for r in read_csv(DATA_DIR / "references.csv")}
    assert refs["bench_untrained"] == pytest.approx(1.126, abs=0.002)

    online_rows = read_csv(DATA_DIR / "online_learning.csv")
    row0 = next(r for r in online_rows if int(r["matches"]) == 0)
    row_end = max(online_rows, key=lambda r: int(r["matches"]))
    assert float(row0["heldout_value"]) == pytest.approx(1.126, abs=0.002)
    assert "prior_wrong_value" in row0
    assert "prior_correct_value" in row0
    assert float(row_end["prior_wrong_value"]) > float(row0["prior_wrong_value"]) + 0.05


def test_compute_online_data_coaches_priors_initial_values_and_csvs(tmp_path: Path) -> None:
    """Run compute_online_data() with few matches and verify all three coaches & output CSVs."""
    # Verify WRONG_PRIOR_PARAMS matches the deliberately misspecified prior contract
    assert WRONG_PRIOR_PARAMS.base_rate == pytest.approx(0.8 * 1.35 / 18)
    assert WRONG_PRIOR_PARAMS.stance_us[Stance.ATTACKING] == pytest.approx(1.15)
    assert WRONG_PRIOR_PARAMS.stance_them[Stance.ATTACKING] == pytest.approx(1.25)
    assert all(WRONG_PRIOR_PARAMS.fatigue_us[f] == pytest.approx(1.0) for f in Fatigue)
    assert all(WRONG_PRIOR_PARAMS.fatigue_them[f] == pytest.approx(1.0) for f in Fatigue)

    n_bench = 4
    sub_cost = 0.02
    saved = compute_online_data(
        data_dir=tmp_path,
        sub_cost=sub_cost,
        online_matches=4,
        eval_every=2,
        n_bench=n_bench,
        seed=0,
    )

    expected_keys = {
        "online_learning",
        "overfitting",
        "belief_probs",
        "choice_probs",
        "opponent_performance",
        "references",
    }
    assert set(saved.keys()) == expected_keys
    for path in saved.values():
        assert path.exists()

    # Exact benchmark reference values for the same held-out opponent subset
    scheme = RewardScheme.LEAGUE
    bench = Benchmark(scheme, sub_cost=sub_cost, n=n_bench, seed=2024)
    expected_never_change = bench.value(policy_index_of(never_change))
    expected_always_defend = bench.value(
        policy_index_of(lambda _s: Action(Stance.DEFENSIVE, SubType.NONE))
    )
    expected_wrong_prior = bench.value(planned_policy_index(wrong_prior_model(), scheme, sub_cost))
    expected_correct_prior = bench.nominal()
    expected_fixed_rule = bench.value(policy_index_of(chase_or_protect))
    expected_oracle = bench.oracle()

    # 1. references.csv matches the three coaches' initial policies and tie-break fix
    refs = {r["metric"]: float(r["value"]) for r in read_csv(saved["references"])}
    assert refs["bench_untrained"] == pytest.approx(expected_never_change, abs=1e-5)
    assert refs["bench_untrained"] != pytest.approx(expected_always_defend, abs=1e-2)
    assert refs["bench_wrong_prior"] == pytest.approx(expected_wrong_prior, abs=1e-5)
    assert refs["bench_nominal"] == pytest.approx(expected_correct_prior, abs=1e-5)
    assert refs["bench_fixed_rule"] == pytest.approx(expected_fixed_rule, abs=1e-5)
    assert refs["bench_oracle"] == pytest.approx(expected_oracle, abs=1e-5)

    # 2. online_learning.csv: three coaches wired to distinct initial policies + learning step
    online_rows = read_csv(saved["online_learning"])
    assert [int(r["matches"]) for r in online_rows] == [0, 2, 4]
    row0, row_end = online_rows[0], online_rows[-1]
    assert float(row0["heldout_value"]) == pytest.approx(expected_never_change, abs=1e-5)
    assert float(row0["prior_wrong_value"]) == pytest.approx(expected_wrong_prior, abs=1e-5)
    assert float(row0["prior_correct_value"]) == pytest.approx(expected_correct_prior, abs=1e-5)
    assert float(row0["prior_correct_value"]) > float(row0["prior_wrong_value"])
    assert float(row0["prior_correct_value"]) > float(row0["heldout_value"])
    assert float(row_end["epsilon"]) < float(row0["epsilon"])

    # 3. overfitting.csv: wrong-prior and from-scratch baselines at m=0
    overfit_rows = read_csv(saved["overfitting"])
    assert [int(r["matches"]) for r in overfit_rows] == [0, 2, 4]
    of0 = overfit_rows[0]
    assert float(of0["random_heldout"]) == pytest.approx(expected_wrong_prior, abs=1e-5)
    assert float(of0["same_heldout"]) == pytest.approx(expected_wrong_prior, abs=1e-5)
    assert float(of0["scratch_random_heldout"]) == pytest.approx(expected_never_change, abs=1e-5)
    assert float(of0["scratch_same_heldout"]) == pytest.approx(expected_never_change, abs=1e-5)

    # 4. belief_probs.csv: untrained starts at 1/3 uniform and updates after 4 matches
    belief_rows = read_csv(saved["belief_probs"])
    stage0 = [r for r in belief_rows if int(r["stage"]) == 0]
    stage4 = [r for r in belief_rows if int(r["stage"]) == 4]
    assert len(stage0) > 0 and len(stage4) == len(stage0)
    for r in stage0:
        assert float(r["p_score"]) == pytest.approx(1.0 / 3, abs=1e-3)
        assert float(r["p_concede"]) == pytest.approx(1.0 / 3, abs=1e-3)
    assert any(
        abs(float(r["p_score"]) - 1.0 / 3) > 1e-3 or abs(float(r["p_concede"]) - 1.0 / 3) > 1e-3
        for r in stage4
    )

    # 5. choice_probs.csv: probabilities across all 12 actions sum to 1 per (state, match)
    choice_rows = read_csv(saved["choice_probs"])
    for st_lbl in CHOICE_REF_LABELS:
        for m in (0, 2, 4):
            probs = [
                float(r["probability"])
                for r in choice_rows
                if r["state_label"] == st_lbl and int(r["matches"]) == m
            ]
            assert len(probs) == 12
            assert sum(probs) == pytest.approx(1.0, abs=1e-4)

    # 6. opponent_performance.csv: one row per benchmark opponent with consistent gaps
    opp_rows = read_csv(saved["opponent_performance"])
    assert len(opp_rows) == n_bench
    for r in opp_rows:
        ora = float(r["oracle"])
        assert float(r["gap_online"]) == pytest.approx(ora - float(r["online"]), abs=1e-5)
        assert float(r["gap_online_scratch"]) == pytest.approx(
            ora - float(r["online_scratch"]), abs=1e-5
        )

    # 7. Generated CSVs render cleanly through the plotting functions
    figs = [
        plot_online_learning(online_rows, refs),
        plot_overfitting_curve(overfit_rows),
        plot_belief_probs(belief_rows),
        plot_choice_probs(choice_rows),
        plot_opponent_performance(opp_rows),
    ]
    for fig in figs:
        try:
            assert isinstance(fig, Figure)
        finally:
            plt.close(fig)
