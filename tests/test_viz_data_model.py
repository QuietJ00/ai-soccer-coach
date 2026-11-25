"""Tests for data-estimated transition model visualizations (Issue #38)."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
from matplotlib.container import BarContainer, ErrorbarContainer
from matplotlib.figure import Figure

from soccer_coach.viz.data_model import (
    generate_data_model_figures,
    load_params,
    plot_coefficients,
    plot_cross_eval,
    plot_model_fit,
)


def _fake_params(*, with_ci: bool = True) -> dict[str, object]:
    features = [
        "intercept",
        "stance:DEFENSIVE",
        "stance:ATTACKING",
        "fatigue:HIGH",
    ]
    coef_for = [math.log(0.05), math.log(1.2), math.log(1.1), math.log(0.9)]
    coef_against = [math.log(0.05), math.log(0.95), math.log(1.15), math.log(1.25)]
    metadata: dict[str, object] = {
        "test_goal_ll": {
            "constant": -0.4781,
            "toy": -0.4791,
            "data": -0.4788,
        }
    }
    if with_ci:
        metadata["bootstrap"] = {
            "replicates": 50,
            "coefficient_ci": {
                "intercept": {"for": [0.04, 0.06], "against": [0.04, 0.06]},
                "stance:DEFENSIVE": {"for": [1.0, 1.4], "against": [0.8, 1.1]},
                "stance:ATTACKING": {"for": [0.9, 1.3], "against": [1.0, 1.3]},
                "fatigue:HIGH": {"for": [0.75, 1.05], "against": [1.05, 1.45]},
            },
        }
    return {
        "schema_version": 1,
        "feature_names": features,
        "coef_for": coef_for,
        "coef_against": coef_against,
        "metadata": metadata,
    }


def test_plot_coefficients_bar_count_and_ci() -> None:
    params = _fake_params(with_ci=True)
    fig = plot_coefficients(params)
    try:
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 1
        ax = fig.axes[0]
        # 3 non-intercept features x 2 (scoring + conceding) = 6 bars
        assert len(ax.patches) == 6
        bar_containers = [c for c in ax.containers if isinstance(c, BarContainer)]
        err_containers = [c for c in ax.containers if isinstance(c, ErrorbarContainer)]
        assert len(bar_containers) == 2
        assert len(err_containers) == 2
        # Errorbar containers should be present when bootstrap CI exists
        assert all(c.errorbar is not None for c in bar_containers)
    finally:
        plt.close(fig)


def test_plot_coefficients_without_ci_and_with_intercept() -> None:
    params = _fake_params(with_ci=False)
    fig = plot_coefficients(params, include_intercept=True)
    try:
        assert isinstance(fig, Figure)
        ax = fig.axes[0]
        # All 4 features x 2 = 8 bars
        assert len(ax.patches) == 8
        bar_containers = [c for c in ax.containers if isinstance(c, BarContainer)]
        err_containers = [c for c in ax.containers if isinstance(c, ErrorbarContainer)]
        assert len(bar_containers) == 2
        assert len(err_containers) == 0
        assert all(c.errorbar is None for c in bar_containers)
    finally:
        plt.close(fig)


def test_plot_model_fit_from_params_and_dict() -> None:
    params = _fake_params()
    fig1 = plot_model_fit(params)
    try:
        assert isinstance(fig1, Figure)
        assert len(fig1.axes[0].patches) == 3  # constant, toy, data
    finally:
        plt.close(fig1)

    fig2 = plot_model_fit({"constant": -0.48, "toy": -0.49, "data": -0.479, "state_only": -0.481})
    try:
        assert isinstance(fig2, Figure)
        assert len(fig2.axes[0].patches) == 4
    finally:
        plt.close(fig2)


def test_plot_cross_eval_missing_csv_skips_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "cross_eval.csv"
    fig = plot_cross_eval(missing)
    assert fig is None
    captured = capsys.readouterr()
    assert "skipping" in captured.out.lower()


def test_plot_cross_eval_with_fake_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "cross_eval.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["solved_on", "evaluated_on", "expected_points"])
        writer.writeheader()
        writer.writerow({"solved_on": "toy", "evaluated_on": "toy", "expected_points": "1.378"})
        writer.writerow({"solved_on": "toy", "evaluated_on": "data", "expected_points": "1.310"})
        writer.writerow({"solved_on": "data", "evaluated_on": "toy", "expected_points": "1.220"})
        writer.writerow({"solved_on": "data", "evaluated_on": "data", "expected_points": "1.727"})

    fig = plot_cross_eval(csv_path)
    assert isinstance(fig, Figure)
    try:
        # 1 main heatmap axis + 1 colorbar axis
        assert len(fig.axes) == 2
        assert len(fig.axes[0].texts) == 4
    finally:
        plt.close(fig)


def test_generate_data_model_figures_cli(tmp_path: Path) -> None:
    params = load_params()
    assert "feature_names" in params
    paths = generate_data_model_figures(
        cross_eval_csv=tmp_path / "nonexistent.csv",
        sub_cost=0.02,
        out_dir=tmp_path,
    )
    names = {p.name for p in paths}
    assert names == {
        "data_coefficients.png",
        "data_model_fit.png",
        "data_vs_toy_policy.png",
    }
    for p in paths:
        assert p.exists()
        assert 0 < p.stat().st_size < 1_000_000
