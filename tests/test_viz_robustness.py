"""Tests for model-uncertainty and robust policy visualizations (Issue #45)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from soccer_coach.viz.robustness import (
    best_human_rule,
    best_maxmin_weight,
    cross_eval_grid,
    generate_robustness_figures,
    load_eval_rows,
    max_regret_by_policy,
    plot_cross_eval,
    plot_regret_bars,
    plot_robust_tradeoff,
)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    fieldnames = ["policy", "solved_on", "w_toy", "eval_model", "value", "regret"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def _fake_cross_rows() -> list[dict[str, Any]]:
    return [
        {
            "policy": "pi_star_toy",
            "solved_on": "toy",
            "w_toy": "",
            "eval_model": "toy",
            "value": "1.400",
            "regret": "0.000",
        },
        {
            "policy": "pi_star_toy",
            "solved_on": "toy",
            "w_toy": "",
            "eval_model": "data",
            "value": "1.250",
            "regret": "0.450",
        },
        {
            "policy": "pi_star_data",
            "solved_on": "data",
            "w_toy": "",
            "eval_model": "toy",
            "value": "0.950",
            "regret": "0.450",
        },
        {
            "policy": "pi_star_data",
            "solved_on": "data",
            "w_toy": "",
            "eval_model": "data",
            "value": "1.700",
            "regret": "0.000",
        },
        {
            "policy": "chase_or_protect",
            "solved_on": "rule",
            "w_toy": "",
            "eval_model": "toy",
            "value": "1.260",
            "regret": "0.140",
        },
        {
            "policy": "chase_or_protect",
            "solved_on": "rule",
            "w_toy": "",
            "eval_model": "data",
            "value": "1.280",
            "regret": "0.420",
        },
    ]


def _fake_robust_rows() -> list[dict[str, Any]]:
    return [
        # w=0.00 -> worst 0.950, max regret 0.450
        {
            "policy": "mix_w0.00",
            "solved_on": "mix(toy,data)",
            "w_toy": "0.00",
            "eval_model": "toy",
            "value": "0.950",
            "regret": "0.450",
        },
        {
            "policy": "mix_w0.00",
            "solved_on": "mix(toy,data)",
            "w_toy": "0.00",
            "eval_model": "data",
            "value": "1.700",
            "regret": "0.000",
        },
        # w=0.50 -> worst 1.220, max regret 0.180 (lowest max regret)
        {
            "policy": "mix_w0.50",
            "solved_on": "mix(toy,data)",
            "w_toy": "0.50",
            "eval_model": "toy",
            "value": "1.220",
            "regret": "0.180",
        },
        {
            "policy": "mix_w0.50",
            "solved_on": "mix(toy,data)",
            "w_toy": "0.50",
            "eval_model": "data",
            "value": "1.550",
            "regret": "0.150",
        },
        # w=0.75 -> worst 1.350 (highest worst), max regret 0.350
        {
            "policy": "mix_w0.75",
            "solved_on": "mix(toy,data)",
            "w_toy": "0.75",
            "eval_model": "toy",
            "value": "1.370",
            "regret": "0.030",
        },
        {
            "policy": "mix_w0.75",
            "solved_on": "mix(toy,data)",
            "w_toy": "0.75",
            "eval_model": "data",
            "value": "1.350",
            "regret": "0.350",
        },
        # w=1.00 -> worst 1.250, max regret 0.450
        {
            "policy": "mix_w1.00",
            "solved_on": "mix(toy,data)",
            "w_toy": "1.00",
            "eval_model": "toy",
            "value": "1.400",
            "regret": "0.000",
        },
        {
            "policy": "mix_w1.00",
            "solved_on": "mix(toy,data)",
            "w_toy": "1.00",
            "eval_model": "data",
            "value": "1.250",
            "regret": "0.450",
        },
        # Human rules
        {
            "policy": "never_change",
            "solved_on": "rule",
            "w_toy": "",
            "eval_model": "toy",
            "value": "1.200",
            "regret": "0.200",
        },
        {
            "policy": "never_change",
            "solved_on": "rule",
            "w_toy": "",
            "eval_model": "data",
            "value": "1.310",
            "regret": "0.390",
        },
        {
            "policy": "chase_or_protect",
            "solved_on": "rule",
            "w_toy": "",
            "eval_model": "toy",
            "value": "1.260",
            "regret": "0.140",
        },
        {
            "policy": "chase_or_protect",
            "solved_on": "rule",
            "w_toy": "",
            "eval_model": "data",
            "value": "1.280",
            "regret": "0.420",
        },
    ]


class _FakeDataFrame:
    """Minimal DataFrame duck-type supporting `to_dict(orient='records')`."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def to_dict(self, *, orient: str = "records") -> list[dict[str, Any]]:
        assert orient == "records"
        return [dict(r) for r in self._rows]


def test_cross_eval_grid_matches_input_values(tmp_path: Path) -> None:
    csv_path = _write_csv(tmp_path / "cross_eval.csv", _fake_cross_rows())
    rows = load_eval_rows(csv_path)
    policies, eval_models, grid = cross_eval_grid(rows)

    assert policies == ["pi_star_toy", "pi_star_data", "chase_or_protect"]
    assert eval_models == ["toy", "data"]
    expected = np.array([[1.400, 1.250], [0.950, 1.700], [1.260, 1.280]])
    np.testing.assert_allclose(grid, expected)

    fig = plot_cross_eval(_FakeDataFrame(rows))
    try:
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 2  # heatmap + colorbar
        ax = fig.axes[0]
        assert len(ax.texts) == 6
        img_data = np.asarray(ax.images[0].get_array(), dtype=float)
        np.testing.assert_allclose(img_data, expected)
        # Column maxima highlighted with 2 Rectangle patches
        assert len(ax.patches) == 2
        # Footer note is computed from input data rather than hardcoded
        footer = fig.texts[-1].get_text()
        assert "0.950" in footer
        assert "0.916" not in footer
    finally:
        plt.close(fig)


def test_best_maxmin_weight_and_human_rule(tmp_path: Path) -> None:
    csv_path = _write_csv(tmp_path / "robust_eval.csv", _fake_robust_rows())
    rows = load_eval_rows(csv_path)

    best_w, best_worst = best_maxmin_weight(rows)
    assert best_w == pytest.approx(0.75)
    assert best_worst == pytest.approx(1.350)

    rule = best_human_rule(rows)
    assert rule is not None
    assert rule[0] == "chase_or_protect"
    assert rule[1] == pytest.approx(1.260)

    fig = plot_robust_tradeoff(rows)
    try:
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 1
        # 2 eval model lines + 1 worst-case line + 1 rule hline + 1 best_w vline
        assert len(fig.axes[0].lines) == 5
    finally:
        plt.close(fig)


def test_plot_regret_bars_sorts_by_max_regret(tmp_path: Path) -> None:
    csv_path = _write_csv(tmp_path / "robust_eval.csv", _fake_robust_rows())
    rows = load_eval_rows(csv_path)

    summary = max_regret_by_policy(rows)
    assert summary[0][0] == "mix_w0.50"
    assert summary[0][1] == pytest.approx(0.180)
    assert [r for _, r in summary] == sorted(r for _, r in summary)

    fig = plot_regret_bars(rows)
    try:
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 1
        assert len(fig.axes[0].patches) == len(summary)
    finally:
        plt.close(fig)


def test_generate_robustness_figures_from_fake_csvs(tmp_path: Path) -> None:
    cross_csv = _write_csv(tmp_path / "cross_eval.csv", _fake_cross_rows())
    robust_csv = _write_csv(tmp_path / "robust_eval.csv", _fake_robust_rows())
    out_dir = tmp_path / "figs"

    paths = generate_robustness_figures(
        cross_eval_csv=cross_csv,
        robust_eval_csv=robust_csv,
        out_dir=out_dir,
    )
    assert {p.name for p in paths} == {
        "data_cross_eval.png",
        "robust_tradeoff.png",
        "robust_regret.png",
    }
    for p in paths:
        assert p.exists()
        assert 0 < p.stat().st_size < 1_000_000


def test_plot_robust_tradeoff_note_reflects_input_data() -> None:
    alt_rows = [
        {
            "policy": "mix_w0.25",
            "solved_on": "mix(toy,data)",
            "w_toy": "0.25",
            "eval_model": "toy",
            "value": "1.200",
            "regret": "0.100",
        },
        {
            "policy": "mix_w0.25",
            "solved_on": "mix(toy,data)",
            "w_toy": "0.25",
            "eval_model": "data",
            "value": "1.250",
            "regret": "0.050",
        },
        {
            "policy": "mix_w0.75",
            "solved_on": "mix(toy,data)",
            "w_toy": "0.75",
            "eval_model": "toy",
            "value": "1.300",
            "regret": "0.000",
        },
        {
            "policy": "mix_w0.75",
            "solved_on": "mix(toy,data)",
            "w_toy": "0.75",
            "eval_model": "data",
            "value": "1.100",
            "regret": "0.200",
        },
        {
            "policy": "chase_or_protect",
            "solved_on": "rule",
            "w_toy": "",
            "eval_model": "toy",
            "value": "1.280",
            "regret": "0.020",
        },
        {
            "policy": "chase_or_protect",
            "solved_on": "rule",
            "w_toy": "",
            "eval_model": "data",
            "value": "1.260",
            "regret": "0.040",
        },
    ]
    fig = plot_robust_tradeoff(alt_rows)
    try:
        footer = fig.texts[-1].get_text()
        assert "0.25" in footer
        assert "1.200" in footer
        assert "1.260" in footer
        assert "0.75" not in footer
    finally:
        plt.close(fig)
