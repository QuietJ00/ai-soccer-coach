"""Causal graph (Bayes Net DAG) and confounding evidence plots for the data transition model.

Owner: antigravity.
Usage:
    python -m soccer_coach.viz.causal_graph

Lecture concepts:
    - 3. Bayes Net (1) p.34-43 conditional independence, (2) p.13, 17, 23 structure & factorization
    - 6. ML p.33 generalization and observational limits

All plot_* functions are pure functions returning `matplotlib.figure.Figure`;
saving is handled separately via `soccer_coach.viz.style.save`.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

from soccer_coach.data.transition_model import DEFAULT_PARAMS
from soccer_coach.viz.data_model import load_params
from soccer_coach.viz.style import configure_style, label, save


@dataclass(frozen=True)
class CausalNode:
    key: str
    label_ko: str
    label_en: str
    x: float
    y: float
    w: float
    h: float
    observed: bool = True
    role: str = "state"  # "confounder" | "state" | "action" | "outcome"


@dataclass(frozen=True)
class CausalEdge:
    src: str
    dst: str
    kind: str = "other"  # "target" | "backdoor" | "other"
    rad: float = 0.0
    label_ko: str = ""
    label_en: str = ""
    label_offset: tuple[float, float] = (0.0, 0.0)


# Seven nodes of the observational data-generating DAG.
CAUSAL_NODES: tuple[CausalNode, ...] = (
    CausalNode(
        key="team_strength",
        label_ko="팀 실력\n(관측 안 됨)",
        label_en="Team Strength\n(Unobserved)",
        x=0.54,
        y=0.79,
        w=0.17,
        h=0.115,
        observed=False,
        role="confounder",
    ),
    CausalNode(
        key="score_diff",
        label_ko="실제 점수 차\n(회귀: ±2 클리핑)",
        label_en="True Score Diff\n(reg: clipped ±2)",
        x=0.35,
        y=0.61,
        w=0.175,
        h=0.105,
        observed=True,
        role="state",
    ),
    CausalNode(
        key="time",
        label_ko="시간 (t)",
        label_en="Time (t)",
        x=0.11,
        y=0.29,
        w=0.125,
        h=0.095,
        observed=True,
        role="state",
    ),
    CausalNode(
        key="stance",
        label_ko="전술\n(포메이션 변화)",
        label_en="Stance\n(Formation Change)",
        x=0.35,
        y=0.37,
        w=0.175,
        h=0.105,
        observed=True,
        role="action",
    ),
    CausalNode(
        key="sub",
        label_ko="교체",
        label_en="Substitution",
        x=0.11,
        y=0.13,
        w=0.125,
        h=0.095,
        observed=True,
        role="action",
    ),
    CausalNode(
        key="fatigue",
        label_ko="체력",
        label_en="Fatigue",
        x=0.51,
        y=0.16,
        w=0.135,
        h=0.095,
        observed=True,
        role="state",
    ),
    CausalNode(
        key="goals",
        label_ko="우리 득점 /\n상대 득점",
        label_en="Goals For /\nGoals Against",
        x=0.85,
        y=0.49,
        w=0.18,
        h=0.12,
        observed=True,
        role="outcome",
    ),
)

# Nine directed edges (exact list from issue #57).
# Backdoor paths highlighted in red:
#   1) stance <- score_diff -> goals
#   2) stance <- score_diff <- team_strength -> goals
# Target causal effect highlighted in thick blue:
#   stance -> goals
CAUSAL_EDGES: tuple[CausalEdge, ...] = (
    CausalEdge("team_strength", "score_diff", kind="backdoor", rad=0.08),
    CausalEdge(
        "team_strength",
        "goals",
        kind="backdoor",
        rad=-0.12,
        label_ko="뒷문 경로 2\n(팀 실력 경유)",
        label_en="Backdoor 2\n(via team strength)",
        label_offset=(0.055, 0.045),
    ),
    CausalEdge("score_diff", "stance", kind="backdoor", rad=0.0),
    CausalEdge("time", "stance", kind="other", rad=-0.05),
    CausalEdge(
        "score_diff",
        "goals",
        kind="backdoor",
        rad=0.04,
        label_ko="뒷문 경로 1",
        label_en="Backdoor 1",
        label_offset=(0.0, 0.045),
    ),
    CausalEdge(
        "stance",
        "goals",
        kind="target",
        rad=-0.04,
        label_ko="알고 싶은 효과\n(인과 전술 효과)",
        label_en="Target Causal Effect\n(stance -> goals)",
        label_offset=(0.0, -0.055),
    ),
    CausalEdge("sub", "fatigue", kind="other", rad=0.03),
    CausalEdge("time", "fatigue", kind="other", rad=-0.04),
    CausalEdge("fatigue", "goals", kind="other", rad=0.10),
)

_NODE_STYLE: dict[str, tuple[str, str]] = {
    "confounder": ("#FFF5F5", "#C53030"),
    "state": ("#EDF2F7", "#4A5568"),
    "action": ("#EBF8FF", "#2B6CB0"),
    "outcome": ("#F0FFF4", "#2F855A"),
}

_EDGE_STYLE: dict[str, tuple[str, float]] = {
    "target": ("#2B6CB0", 3.4),
    "backdoor": ("#C53030", 2.3),
    "other": ("#718096", 1.6),
}

_STANCE_LABELS_KO: dict[str, str] = {
    "stance:DEFENSIVE": "수비 전술\n(stance:DEFENSIVE)",
    "stance:ATTACKING": "공격 전술\n(stance:ATTACKING)",
}

_STANCE_LABELS_EN: dict[str, str] = {
    "stance:DEFENSIVE": "Defensive Stance\n(stance:DEFENSIVE)",
    "stance:ATTACKING": "Attacking Stance\n(stance:ATTACKING)",
}

# Football-intuition expected direction relative to 1.0 (balanced baseline):
# -1 means expected < 1.0 (lower rate), +1 means expected > 1.0 (higher rate).
_EXPECTED_DIRECTION: dict[str, tuple[int, int]] = {
    "stance:DEFENSIVE": (-1, -1),
    "stance:ATTACKING": (1, 1),
}


def _box_boundary_point(
    src: CausalNode,
    dst: CausalNode,
    *,
    pad: float = 0.012,
) -> tuple[float, float]:
    """Compute exit point on the boundary of `src` along the ray toward `dst`."""
    dx = dst.x - src.x
    dy = dst.y - src.y
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return (src.x, src.y)
    half_w = src.w / 2 + pad
    half_h = src.h / 2 + pad
    tx = half_w / abs(dx) if abs(dx) > 1e-9 else float("inf")
    ty = half_h / abs(dy) if abs(dy) > 1e-9 else float("inf")
    t = min(tx, ty)
    return (src.x + dx * t, src.y + dy * t)


def _draw_node(ax: Axes, node: CausalNode) -> None:
    facecolor, edgecolor = _NODE_STYLE[node.role]
    box = FancyBboxPatch(
        (node.x - node.w / 2, node.y - node.h / 2),
        node.w,
        node.h,
        boxstyle="round,pad=0.012,rounding_size=0.022",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=2.1 if not node.observed or node.role in ("action", "outcome") else 1.7,
        linestyle="--" if not node.observed else "-",
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        node.x,
        node.y,
        label(node.label_ko, node.label_en),
        ha="center",
        va="center",
        fontsize=9.6,
        fontweight="bold" if node.role in ("confounder", "action", "outcome") else "normal",
        color="#1A202C",
        linespacing=1.25,
        zorder=4,
    )


def _draw_edge(ax: Axes, src: CausalNode, dst: CausalNode, edge: CausalEdge) -> FancyArrowPatch:
    start = _box_boundary_point(src, dst)
    end = _box_boundary_point(dst, src)
    color, lw = _EDGE_STYLE[edge.kind]
    head_len = 11 if edge.kind == "target" else 9
    head_w = 6.5 if edge.kind == "target" else 5.2

    arrow = FancyArrowPatch(
        start,
        end,
        connectionstyle=f"arc3,rad={edge.rad}",
        arrowstyle=f"-|>,head_length={head_len},head_width={head_w}",
        linewidth=lw,
        color=color,
        zorder=5 if edge.kind != "other" else 2,
    )
    ax.add_patch(arrow)

    text = label(edge.label_ko, edge.label_en)
    if text:
        mx = 0.5 * (start[0] + end[0]) + edge.label_offset[0]
        my = 0.5 * (start[1] + end[1]) + edge.label_offset[1]
        ax.text(
            mx,
            my,
            text,
            ha="center",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color=color,
            bbox={
                "boxstyle": "round,pad=0.22",
                "facecolor": "white",
                "edgecolor": color,
                "linewidth": 0.7,
                "alpha": 0.94,
            },
            zorder=6,
        )
    return arrow


def plot_causal_graph(title: str = "") -> Figure:
    """Draw the Bayes Net causal DAG explaining observational confounding in the data model."""
    configure_style()
    fig, ax = plt.subplots(figsize=(12.6, 6.8))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    resolved_title = title or label(
        "관측 데이터 모델의 인과 그래프 (3강 Bayes Net: 조건부 독립과 교란)",
        "Causal Graph (DAG) of Observational Confounding (Lec 3 Bayes Net)",
    )
    ax.text(
        0.5,
        0.955,
        resolved_title,
        ha="center",
        va="center",
        fontsize=13.0,
        fontweight="bold",
        color="#1A202C",
    )
    subtitle = label(
        "회귀는 실제 점수 차가 아닌 ±2 클리핑 관측치만 조건화해 "
        "실제 점수 차를 완전히 통제하지 못하므로 뒷문 경로의 잔여 교란이 남을 수 있다",
        "Regression conditions only on ±2 clipped score diff rather than true score diff, "
        "leaving residual confounding along backdoor paths",
    )
    ax.text(0.5, 0.905, subtitle, ha="center", va="center", fontsize=9.4, color="#4A5568")

    node_map = {n.key: n for n in CAUSAL_NODES}
    for node in CAUSAL_NODES:
        _draw_node(ax, node)
    for edge in CAUSAL_EDGES:
        _draw_edge(ax, node_map[edge.src], node_map[edge.dst], edge)

    legend_handles = [
        Line2D(
            [0],
            [0],
            color="#2B6CB0",
            linewidth=3.4,
            label=label(
                "알고 싶은 인과 효과 (전술 → 득점)",
                "Target causal effect (Stance → Goals)",
            ),
        ),
        Line2D(
            [0],
            [0],
            color="#C53030",
            linewidth=2.3,
            label=label(
                "뒷문 경로: 전술 ← 실제 점수 차 → 득점 / 전술 ← 실제 점수 차 ← 팀 실력 → 득점",
                "Backdoor paths: Stance ← True Score → Goals & "
                "Stance ← True Score ← Strength → Goals",
            ),
        ),
        Line2D(
            [0],
            [0],
            color="#718096",
            linewidth=1.6,
            label=label(
                "기타 상태·행동 경로 (시간·교체·체력)",
                "Other state/action paths (Time, Sub, Fatigue)",
            ),
        ),
        Patch(
            facecolor="#FFF5F5",
            edgecolor="#C53030",
            linestyle="--",
            linewidth=1.8,
            label=label(
                "점선 노드: 관측되지 않은 잠재 변수",
                "Dashed node: unobserved latent variable",
            ),
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=2,
        frameon=True,
        facecolor="#F7FAFC",
        edgecolor="#CBD5E0",
        fontsize=8.6,
    )
    fig.tight_layout()
    return fig


def _extract_bootstrap_ci(params: Mapping[str, Any]) -> Mapping[str, Any] | None:
    meta = params.get("metadata")
    if isinstance(meta, Mapping):
        boot = meta.get("bootstrap")
        if isinstance(boot, Mapping) and isinstance(boot.get("coefficient_ci"), Mapping):
            return boot["coefficient_ci"]
    boot_top = params.get("bootstrap")
    if isinstance(boot_top, Mapping) and isinstance(boot_top.get("coefficient_ci"), Mapping):
        return boot_top["coefficient_ci"]
    ci_top = params.get("coefficient_ci")
    if isinstance(ci_top, Mapping):
        return ci_top
    return None


def _stance_label(name: str) -> str:
    return label(_STANCE_LABELS_KO.get(name, name), _STANCE_LABELS_EN.get(name, name))


def plot_confounding_evidence(
    params: Mapping[str, Any],
    *,
    title: str = "",
) -> Figure:
    """Plot stance exp(beta) multipliers from `params` alongside intuitive expected directions."""
    configure_style()
    names_all = [str(n) for n in params["feature_names"]]
    coef_for_all = [float(v) for v in params["coef_for"]]
    coef_ag_all = [float(v) for v in params["coef_against"]]
    if not (len(names_all) == len(coef_for_all) == len(coef_ag_all)):
        raise ValueError("feature_names, coef_for, and coef_against must have equal length")

    stance_features: list[str] = []
    mult_for: list[float] = []
    mult_ag: list[float] = []
    for name, bf, ba in zip(names_all, coef_for_all, coef_ag_all, strict=True):
        if name.startswith("stance:"):
            stance_features.append(name)
            mult_for.append(math.exp(bf))
            mult_ag.append(math.exp(ba))

    n = len(stance_features)
    if n == 0:
        raise ValueError("No stance:* features found in params")

    ci_map = _extract_bootstrap_ci(params)
    ci_for_rows: list[tuple[int, float, float]] = []
    ci_ag_rows: list[tuple[int, float, float]] = []
    if ci_map is not None:
        for idx, feat in enumerate(stance_features):
            entry = ci_map.get(feat)
            if not isinstance(entry, Mapping):
                continue
            if "for" in entry:
                lo, hi = sorted((float(entry["for"][0]), float(entry["for"][1])))
                ci_for_rows.append((idx, lo, hi))
            if "against" in entry:
                lo, hi = sorted((float(entry["against"][0]), float(entry["against"][1])))
                ci_ag_rows.append((idx, lo, hi))

    fig, ax = plt.subplots(figsize=(max(8.8, 4.4 * n), 5.6))
    x = np.arange(n, dtype=float)
    bar_w = 0.24
    offset = 0.16

    bars_for = ax.bar(
        x - offset,
        mult_for,
        width=bar_w,
        color="#2B6CB0",
        edgecolor="#1A365D",
        linewidth=0.9,
        label=label("우리 득점률 배수 exp(β_for)", "Scoring multiplier exp(β_for)"),
        zorder=3,
    )
    bars_ag = ax.bar(
        x + offset,
        mult_ag,
        width=bar_w,
        color="#C53030",
        edgecolor="#742A2A",
        linewidth=0.9,
        label=label("상대 득점률 배수 exp(β_against)", "Conceding multiplier exp(β_against)"),
        zorder=3,
    )

    if ci_for_rows:
        xf = np.array([x[i] - offset for i, _, _ in ci_for_rows], dtype=float)
        mid_f = np.array([0.5 * (lo + hi) for _, lo, hi in ci_for_rows], dtype=float)
        half_f = np.array([0.5 * (hi - lo) for _, lo, hi in ci_for_rows], dtype=float)
        ax.errorbar(
            xf,
            mid_f,
            yerr=half_f,
            fmt="none",
            ecolor="#1A365D",
            elinewidth=1.3,
            capsize=4,
            zorder=4,
        )
    if ci_ag_rows:
        xa = np.array([x[i] + offset for i, _, _ in ci_ag_rows], dtype=float)
        mid_a = np.array([0.5 * (lo + hi) for _, lo, hi in ci_ag_rows], dtype=float)
        half_a = np.array([0.5 * (hi - lo) for _, lo, hi in ci_ag_rows], dtype=float)
        ax.errorbar(
            xa,
            mid_a,
            yerr=half_a,
            fmt="none",
            ecolor="#742A2A",
            elinewidth=1.3,
            capsize=4,
            zorder=4,
        )

    ax.axhline(
        1.0,
        color="#2D3748",
        linestyle="--",
        linewidth=1.4,
        label=label("기준선 1.0 (균형 전술과 동일)", "Baseline 1.0 (same as Balanced)"),
        zorder=2,
    )

    # Dynamic y-axis upper limit accounting for CIs.
    max_y = max(max(mult_for), max(mult_ag), 1.35)
    if ci_for_rows:
        max_y = max(max_y, max(hi for _, _, hi in ci_for_rows))
    if ci_ag_rows:
        max_y = max(max_y, max(hi for _, _, hi in ci_ag_rows))
    ax.set_ylim(0.0, max_y * 1.18)
    ax.set_xlim(-0.68, n - 0.32)

    # Bar value labels positioned above CI top if CI exists, otherwise above bar top.
    ci_for_hi = {i: hi for i, _, hi in ci_for_rows}
    ci_ag_hi = {i: hi for i, _, hi in ci_ag_rows}
    for idx, bar in enumerate(bars_for):
        val = mult_for[idx]
        top_y = max(val, ci_for_hi.get(idx, val))
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            top_y + max_y * 0.025,
            f"×{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.6,
            fontweight="bold",
            color="#1A365D",
        )
    for idx, bar in enumerate(bars_ag):
        val = mult_ag[idx]
        top_y = max(val, ci_ag_hi.get(idx, val))
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            top_y + max_y * 0.025,
            f"×{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.6,
            fontweight="bold",
            color="#742A2A",
        )

    # Intuitive expected-direction arrows anchored at baseline 1.0 beside each bar.
    arrow_delta = 0.25
    arrow_x_shift = 0.39
    for idx, feat in enumerate(stance_features):
        expected = _EXPECTED_DIRECTION.get(feat)
        if expected is None:
            continue
        exp_for, exp_ag = expected
        for side_shift, direction, actual in (
            (-arrow_x_shift, exp_for, mult_for[idx]),
            (arrow_x_shift, exp_ag, mult_ag[idx]),
        ):
            ax_x = x[idx] + side_shift
            y_end = 1.0 + direction * arrow_delta
            reversed_sign = (direction < 0 and actual > 1.0) or (direction > 0 and actual < 1.0)
            arr_color = "#D69E2E" if reversed_sign else "#2F855A"
            ax.annotate(
                "",
                xy=(ax_x, y_end),
                xytext=(ax_x, 1.0),
                arrowprops={
                    "arrowstyle": "-|>,head_length=0.55,head_width=0.32",
                    "color": arr_color,
                    "lw": 2.2,
                },
                zorder=5,
            )
            tag = (
                label("상식 기대\n(↓ <1)", "Expected\n(↓ <1)")
                if direction < 0
                else label("상식 기대\n(↑ >1)", "Expected\n(↑ >1)")
            )
            ax.text(
                ax_x,
                y_end + (0.04 if direction > 0 else -0.04),
                tag,
                ha="center",
                va="bottom" if direction > 0 else "top",
                fontsize=7.8,
                fontweight="bold",
                color=arr_color,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([_stance_label(f) for f in stance_features], fontsize=10.2)
    ax.set_ylabel(
        label(
            "균형 전술 대비 5분 득점·실점률 배수 exp(β)",
            "5-min Goal Rate Multiplier exp(β) vs Balanced",
        ),
        fontsize=10.0,
    )
    ax.set_title(
        title
        or label(
            "교란의 증거: 전술 계수 exp(β) vs 축구 상식 기대 방향 (3강 Bayes Net · 6강 ML)",
            "Confounding Evidence: Stance exp(β) vs Intuitive Direction (Lec 3 Bayes Net)",
        ),
        fontsize=11.6,
        fontweight="bold",
        pad=12,
    )

    handles, labels_list = ax.get_legend_handles_labels()
    handles.append(
        Line2D(
            [0],
            [0],
            color="#D69E2E",
            linewidth=2.2,
            label=label("상식 기대 방향 (실제 추정과 반대)", "Expected direction (contradicted)"),
        )
    )
    handles.append(
        Line2D(
            [0],
            [0],
            color="#2F855A",
            linewidth=2.2,
            label=label("상식 기대 방향 (실제 추정과 일치)", "Expected direction (consistent)"),
        )
    )
    ax.legend(handles=handles, frameon=False, loc="upper right", fontsize=8.4)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    note = label(
        "수비 전술의 득점 배수 상승·공격 전술의 실점 배수 하락은 '전술의 인과 효과'가 아니라 "
        "그 전술을 선택하는 경기 상황·팀 실력의 교란을 반영한다.",
        "Higher scoring under Defensive and lower conceding under Attacking reflect "
        "confounded game context and team strength, not causal tactical effects.",
    )
    fig.text(0.5, 0.01, note, ha="center", va="bottom", fontsize=8.4, color="#4A5568")
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    return fig


def generate_causal_figures(
    *,
    params_path: Path = DEFAULT_PARAMS,
    out_dir: Path | None = None,
) -> list[Path]:
    """Generate both causal-graph and confounding-evidence PNGs."""
    params = load_params(params_path)
    paths: list[Path] = []
    paths.append(save(plot_causal_graph(), "causal_graph", out_dir=out_dir, close=True))
    paths.append(
        save(
            plot_confounding_evidence(params),
            "causal_confounding_evidence",
            out_dir=out_dir,
            close=True,
        )
    )
    return paths


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate causal graph (Bayes Net) and confounding evidence figures."
    )
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS, help="Path to params.json.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for PNGs.")
    args = parser.parse_args(argv)

    paths = generate_causal_figures(params_path=args.params, out_dir=args.out_dir)
    for p in paths:
        print(f"saved: {p}")


if __name__ == "__main__":
    main()
