"""Tests for policy and value heatmap visualizations (Issue #7)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from soccer_coach.mdp.spaces import (
    N_STEPS,
    SCORE_DIFF_MAX,
    SCORE_DIFF_MIN,
    Action,
    Fatigue,
    Policy,
    Stance,
    State,
    SubType,
    Values,
)
from soccer_coach.sim.demo import typical_fatigue
from soccer_coach.viz.policy_heatmap import (
    cell_labels,
    generate_policy_figures,
    plot_policy,
    plot_policy_comparison,
    plot_values,
    policy_grid,
    sub_grid,
    value_grid,
)
from soccer_coach.viz.style import save


def _handcrafted_policy(*, subs_left: int = 3, man_adv: int = 0) -> Policy:
    """Small deterministic policy with known stance and substitution per (t, score_diff)."""
    pol: Policy = {}
    for t in range(N_STEPS):
        for d in range(SCORE_DIFF_MIN, SCORE_DIFF_MAX + 1):
            if d < 0:
                stance = Stance.ATTACKING
                sub = SubType.ATTACKING if t == 14 else SubType.NONE
            elif d > 0:
                stance = Stance.DEFENSIVE
                sub = SubType.DEFENSIVE if t == 16 else SubType.NONE
            else:
                stance = Stance.BALANCED
                sub = SubType.LIKE_FOR_LIKE if t == 12 else SubType.NONE
            for fat in Fatigue:
                pol[State(t, d, subs_left, man_adv, fat)] = Action(stance, sub)
    return pol


def _handcrafted_values(*, subs_left: int = 3, man_adv: int = 0) -> Values:
    vals: Values = {}
    for t in range(N_STEPS):
        for d in range(SCORE_DIFF_MIN, SCORE_DIFF_MAX + 1):
            v = 1.5 + 0.5 * d + 0.01 * t
            for fat in Fatigue:
                vals[State(t, d, subs_left, man_adv, fat)] = v
    return vals


def test_policy_grid_and_cell_labels_match_handcrafted_policy() -> None:
    pol = _handcrafted_policy()
    stances = policy_grid(pol, subs_left=3, man_adv=0, fatigue="typical")
    subs = sub_grid(pol, subs_left=3, man_adv=0, fatigue="typical")
    labels = cell_labels(pol, subs_left=3, man_adv=0, fatigue="typical")

    assert stances.shape == (5, 18)
    assert subs.shape == (5, 18)
    assert labels.shape == (5, 18)

    # Row 0 is score_diff = -2 (ATTACKING), row 2 is 0 (BALANCED), row 4 is +2 (DEFENSIVE)
    assert np.all(stances[0, :] == int(Stance.ATTACKING))
    assert np.all(stances[1, :] == int(Stance.ATTACKING))
    assert np.all(stances[2, :] == int(Stance.BALANCED))
    assert np.all(stances[3, :] == int(Stance.DEFENSIVE))
    assert np.all(stances[4, :] == int(Stance.DEFENSIVE))

    # Specific substitutions encoded in handcrafted policy
    assert subs[0, 14] == int(SubType.ATTACKING)
    assert labels[0, 14] == "A▲"
    assert subs[2, 12] == int(SubType.LIKE_FOR_LIKE)
    assert labels[2, 12] == "B↔"
    assert subs[4, 16] == int(SubType.DEFENSIVE)
    assert labels[4, 16] == "D▼"
    assert labels[2, 0] == "B"


def test_policy_grid_respects_fixed_vs_typical_fatigue() -> None:
    pol = _handcrafted_policy()
    # Override only Fatigue.HIGH at t=0, d=0 (where typical_fatigue(0) is LOW)
    assert typical_fatigue(0) is Fatigue.LOW
    pol[State(0, 0, 3, 0, Fatigue.HIGH)] = Action(Stance.ATTACKING, SubType.ATTACKING)

    typical = policy_grid(pol, fatigue="typical")
    fixed_high = policy_grid(pol, fatigue=Fatigue.HIGH)
    assert typical[2, 0] == int(Stance.BALANCED)
    assert fixed_high[2, 0] == int(Stance.ATTACKING)


def test_plot_policy_axes_and_rendered_annotations() -> None:
    pol = _handcrafted_policy()
    fig = plot_policy(pol, subs_left=3, man_adv=0, fatigue="typical", title="Test Policy")
    try:
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 1
        ax = fig.axes[0]
        assert ax.get_xlim() == pytest.approx((-0.5, 17.5))
        assert ax.get_ylim() == pytest.approx((-0.5, 4.5))
        assert len(ax.get_xticks()) == 18
        assert len(ax.get_yticks()) == 5

        # Rendered image array matches policy_grid
        img_array = np.asarray(ax.images[0].get_array())
        expected = policy_grid(pol)
        assert np.array_equal(img_array, expected)

        # Rendered cell text matches cell_labels
        text_map = {
            (round(t.get_position()[1]), round(t.get_position()[0])): t.get_text() for t in ax.texts
        }
        assert text_map[(0, 14)] == "A▲"
        assert text_map[(2, 12)] == "B↔"
        assert text_map[(4, 16)] == "D▼"
        assert text_map[(2, 0)] == "B"
    finally:
        plt.close(fig)


def test_plot_values_axes_and_grid() -> None:
    vals = _handcrafted_values()
    grid = value_grid(vals)
    assert grid.shape == (5, 18)
    assert grid[0, 0] == pytest.approx(0.5)
    assert grid[4, 17] == pytest.approx(2.67)

    fig = plot_values(vals, title="Test Values")
    try:
        assert isinstance(fig, Figure)
        # Main heatmap axis + colorbar axis
        assert len(fig.axes) == 2
        ax = fig.axes[0]
        assert ax.get_xlim() == pytest.approx((-0.5, 17.5))
        assert ax.get_ylim() == pytest.approx((-0.5, 4.5))
        assert len(ax.texts) == 90
    finally:
        plt.close(fig)


def test_plot_policy_comparison_and_save(tmp_path: Path) -> None:
    pol_a = _handcrafted_policy()
    pol_b = _handcrafted_policy()
    pol_b[State(10, 0, 3, 0, typical_fatigue(10))] = Action(Stance.ATTACKING, SubType.NONE)

    fig = plot_policy_comparison({"Policy A": pol_a, "Policy B": pol_b})
    try:
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 2
        for ax in fig.axes:
            assert ax.get_xlim() == pytest.approx((-0.5, 17.5))
            assert ax.get_ylim() == pytest.approx((-0.5, 4.5))
        out_path = save(fig, "test_compare", out_dir=tmp_path)
        assert out_path.exists()
        assert out_path.stat().st_size > 0
    finally:
        plt.close(fig)


def test_generate_policy_figures_cli(tmp_path: Path) -> None:
    paths = generate_policy_figures(sub_cost=0.02, out_dir=tmp_path)
    names = {p.name for p in paths}
    assert names == {
        "policy_league.png",
        "policy_knockout.png",
        "policy_compare.png",
        "values_league.png",
    }
    for p in paths:
        assert p.exists()
        assert 0 < p.stat().st_size < 1_000_000
