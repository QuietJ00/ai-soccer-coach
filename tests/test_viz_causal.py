"""Tests for causal graph (Bayes Net) and confounding evidence visualizations (Issue #57)."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
from matplotlib.container import BarContainer, ErrorbarContainer
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, Rectangle

from soccer_coach.viz.causal_graph import (
    CAUSAL_EDGES,
    CAUSAL_NODES,
    generate_causal_figures,
    plot_causal_graph,
    plot_confounding_evidence,
)
from soccer_coach.viz.data_model import load_params


def _fake_params(*, n_stances: int = 2, with_ci: bool = False) -> dict[str, object]:
    features = [
        "intercept",
        "stance:DEFENSIVE",
        "stance:ATTACKING",
        "sub:ATTACKING",
        "fatigue:HIGH",
    ]
    coef_for = [math.log(0.05), math.log(1.40), math.log(1.10), math.log(1.05), math.log(0.95)]
    coef_against = [math.log(0.05), math.log(0.98), math.log(0.88), math.log(1.15), math.log(1.20)]

    if n_stances == 3:
        features.append("stance:ULTRA_ATTACKING")
        coef_for.append(math.log(1.30))
        coef_against.append(math.log(1.35))

    params: dict[str, object] = {
        "schema_version": 1,
        "feature_names": features,
        "coef_for": coef_for,
        "coef_against": coef_against,
    }
    if with_ci:
        params["metadata"] = {
            "bootstrap": {
                "replicates": 50,
                "coefficient_ci": {
                    "stance:DEFENSIVE": {"for": [1.1, 1.7], "against": [0.8, 1.15]},
                    "stance:ATTACKING": {"for": [0.9, 1.35], "against": [0.75, 1.02]},
                },
            }
        }
    return params


def test_plot_causal_graph_returns_figure_with_expected_arrow_count() -> None:
    expected_edges = {
        ("team_strength", "score_diff"),
        ("team_strength", "goals"),
        ("score_diff", "stance"),
        ("time", "stance"),
        ("score_diff", "goals"),
        ("stance", "goals"),
        ("sub", "fatigue"),
        ("time", "fatigue"),
        ("fatigue", "goals"),
    }
    assert {(e.src, e.dst) for e in CAUSAL_EDGES} == expected_edges
    assert len(CAUSAL_EDGES) == 9
    assert len(CAUSAL_NODES) == 7

    fig = plot_causal_graph()
    try:
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 1
        ax = fig.axes[0]
        arrows = [p for p in ax.patches if isinstance(p, FancyArrowPatch)]
        assert len(arrows) == len(CAUSAL_EDGES) == 9
    finally:
        plt.close(fig)


@pytest.mark.parametrize(("n_stances", "with_ci"), [(2, False), (2, True), (3, False)])
def test_plot_confounding_evidence_fake_params_bar_count(n_stances: int, with_ci: bool) -> None:
    params = _fake_params(n_stances=n_stances, with_ci=with_ci)
    fig = plot_confounding_evidence(params)
    try:
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 1
        ax = fig.axes[0]
        bar_containers = [c for c in ax.containers if isinstance(c, BarContainer)]
        assert len(bar_containers) == 2
        total_bars = sum(len(c) for c in bar_containers)
        assert total_bars == n_stances * 2
        rect_bars = [p for p in ax.patches if isinstance(p, Rectangle)]
        assert len(rect_bars) == n_stances * 2

        err_containers = [c for c in ax.containers if isinstance(c, ErrorbarContainer)]
        assert len(err_containers) == (2 if with_ci else 0)
    finally:
        plt.close(fig)


def test_plot_confounding_evidence_uses_real_params_values() -> None:
    params = load_params()
    stance_indices = [
        i for i, name in enumerate(params["feature_names"]) if str(name).startswith("stance:")
    ]
    assert len(stance_indices) >= 2

    fig = plot_confounding_evidence(params)
    try:
        ax = fig.axes[0]
        bar_containers = [c for c in ax.containers if isinstance(c, BarContainer)]
        assert len(bar_containers) == 2
        heights_for = [bar.get_height() for bar in bar_containers[0]]
        heights_ag = [bar.get_height() for bar in bar_containers[1]]
        expected_for = [math.exp(float(params["coef_for"][i])) for i in stance_indices]
        expected_ag = [math.exp(float(params["coef_against"][i])) for i in stance_indices]
        assert heights_for == pytest.approx(expected_for)
        assert heights_ag == pytest.approx(expected_ag)
    finally:
        plt.close(fig)


def test_generate_causal_figures_saves_pngs_under_1mb(tmp_path: Path) -> None:
    paths = generate_causal_figures(out_dir=tmp_path)
    names = {p.name for p in paths}
    assert names == {"causal_graph.png", "causal_confounding_evidence.png"}
    for p in paths:
        assert p.exists()
        assert 0 < p.stat().st_size < 1_000_000
