"""Tests for interim report visualizations and MDP diagram (Issue #8)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import Fatigue, State
from soccer_coach.mdp.toy_model import ToyTransitionModel
from soccer_coach.solver.value_iteration import solve
from soccer_coach.viz.diagrams import plot_mdp_diagram
from soccer_coach.viz.policy_heatmap import value_grid
from soccer_coach.viz.report import (
    backward_snapshots,
    compute_baseline_comparison,
    generate_interim_figures,
    plot_baseline_comparison,
    plot_q_values,
    plot_toy_stance_rates,
    plot_value_iteration_progress,
)


def test_plot_mdp_diagram_creates_figure() -> None:
    fig = plot_mdp_diagram()
    try:
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 1
        # At least 4 boxes (8 FancyBboxPatch including headers) + arrows
        assert len(fig.axes[0].patches) >= 8
    finally:
        plt.close(fig)


def test_plot_toy_stance_rates_creates_figure() -> None:
    fig = plot_toy_stance_rates()
    try:
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 1
        assert len(fig.axes[0].patches) == 6  # 3 stances x 2 (ours, theirs)
    finally:
        plt.close(fig)


def test_backward_snapshots_fill_progressively() -> None:
    model = ToyTransitionModel()
    snaps = backward_snapshots(
        model, RewardScheme.LEAGUE, sub_cost=0.02, snapshot_steps=(17, 12, 6, 0)
    )
    assert [step for step, _ in snaps] == [17, 12, 6, 0]

    # At t=17 only column 17 is finite; at t=0 all 18 columns are finite
    g17 = value_grid(snaps[0][1])
    g0 = value_grid(snaps[-1][1])
    assert np.all(np.isfinite(g17[:, 17]))
    assert np.all(np.isnan(g17[:, :17]))
    assert np.all(np.isfinite(g0))

    fig = plot_value_iteration_progress(snaps)
    try:
        assert isinstance(fig, Figure)
        assert len(fig.axes) >= 4
    finally:
        plt.close(fig)


@pytest.fixture(scope="module")
def _toy_league_solution():
    model = ToyTransitionModel()
    values, policy = solve(model, RewardScheme.LEAGUE, sub_cost=0.02)
    return model, values, policy


def test_plot_q_values_highlights_argmax(_toy_league_solution) -> None:
    model, values, _ = _toy_league_solution
    states = [
        ("70' 0:1", State(14, -1, 3, 0, Fatigue.HIGH)),
        ("80' 1:0", State(16, 1, 2, 0, Fatigue.HIGH)),
    ]
    fig = plot_q_values(model, values, states, sub_cost=0.02)
    try:
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 2
        for ax in fig.axes:
            assert len(ax.patches) == 12  # 3 stances x 4 sub types
    finally:
        plt.close(fig)


def test_baseline_comparison_exact_and_mc(_toy_league_solution) -> None:
    model, values, policy = _toy_league_solution
    rows = compute_baseline_comparison(
        model, policy, values, RewardScheme.LEAGUE, sub_cost=0.02, n_matches=200, seed=0
    )
    assert len(rows) == 4
    assert rows[0].key == "mdp"
    # MDP optimal must be >= every fixed baseline in exact expected points
    for r in rows[1:]:
        assert rows[0].exact_value >= r.exact_value
    for r in rows:
        total_rate = r.mc_stats.win_rate + r.mc_stats.draw_rate + r.mc_stats.loss_rate
        assert total_rate == pytest.approx(1.0)

    fig = plot_baseline_comparison(rows, scheme=RewardScheme.LEAGUE)
    try:
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 2
    finally:
        plt.close(fig)


def test_generate_interim_figures_cli(tmp_path: Path) -> None:
    paths = generate_interim_figures(sub_cost=0.02, n_matches=200, seed=0, out_dir=tmp_path)
    names = {p.name for p in paths}
    assert names == {
        "mdp_diagram.png",
        "toy_stance_rates.png",
        "value_iteration_progress.png",
        "values_league.png",
        "policy_compare.png",
        "q_values_examples.png",
        "baseline_comparison.png",
    }
    for p in paths:
        assert p.exists()
        assert 0 < p.stat().st_size < 1_000_000


def test_interim_notebook_is_valid_json_with_outputs() -> None:
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "interim_report.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 6
    assert all(len(c.get("outputs", [])) > 0 for c in code_cells)
