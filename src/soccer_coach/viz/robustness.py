"""Model-uncertainty and robust policy visualizations and CLI (Issue #45).

Owner: antigravity.
Usage:
    python -m soccer_coach.viz.robustness

All `plot_*` functions are pure functions accepting a DataFrame-like object
(via `to_dict(orient="records")`), a sequence of row mappings, or a CSV path,
and returning a `matplotlib.figure.Figure`.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from soccer_coach.viz.style import REPO_ROOT, configure_style, label, save

SIM_RESULTS_DIR = REPO_ROOT / "src" / "soccer_coach" / "sim" / "results"
DEFAULT_CROSS_EVAL_CSV = SIM_RESULTS_DIR / "cross_eval.csv"
DEFAULT_ROBUST_EVAL_CSV = SIM_RESULTS_DIR / "robust_eval.csv"

RowsInput = Path | str | Sequence[Mapping[str, Any]] | Any

POLICY_LABELS_KO: dict[str, str] = {
    "pi_star_toy": "π* (Toy 모델)",
    "pi_star_data": "π* (Data 모델)",
    "pi_star_hybrid": "π* (Hybrid 모델)",
    "never_change": "규칙: 무변화",
    "habitual_subs": "규칙: 관습 교체",
    "chase_or_protect": "규칙: 추격/수비",
    "mix_w0.00": "혼합 π* (w=0.00)",
    "mix_w0.25": "혼합 π* (w=0.25)",
    "mix_w0.50": "혼합 π* (w=0.50)",
    "mix_w0.75": "혼합 π* (w=0.75)",
    "mix_w1.00": "혼합 π* (w=1.00)",
}

POLICY_LABELS_EN: dict[str, str] = {
    "pi_star_toy": "π* (Toy)",
    "pi_star_data": "π* (Data)",
    "pi_star_hybrid": "π* (Hybrid)",
    "never_change": "Rule: Never Change",
    "habitual_subs": "Rule: Habitual Subs",
    "chase_or_protect": "Rule: Chase/Protect",
    "mix_w0.00": "Mix π* (w=0.00)",
    "mix_w0.25": "Mix π* (w=0.25)",
    "mix_w0.50": "Mix π* (w=0.50)",
    "mix_w0.75": "Mix π* (w=0.75)",
    "mix_w1.00": "Mix π* (w=1.00)",
}

EVAL_MODEL_LABELS_KO: dict[str, str] = {
    "toy": "Toy 모델",
    "data": "Data 모델 (StatsBomb)",
    "hybrid": "Hybrid 모델",
}

EVAL_MODEL_LABELS_EN: dict[str, str] = {
    "toy": "Toy Model",
    "data": "Data Model (StatsBomb)",
    "hybrid": "Hybrid Model",
}

EVAL_MODEL_COLORS: dict[str, str] = {
    "toy": "#2B6CB0",  # blue
    "data": "#C53030",  # red
    "hybrid": "#2F855A",  # green
}

EVAL_MODEL_MARKERS: dict[str, str] = {
    "toy": "o",
    "data": "s",
    "hybrid": "^",
}

FALLBACK_COLORS: tuple[str, ...] = ("#2B6CB0", "#C53030", "#2F855A", "#B7791F", "#6B46C1")
FALLBACK_MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v")


def _policy_label(name: str) -> str:
    return label(POLICY_LABELS_KO.get(name, name), POLICY_LABELS_EN.get(name, name))


def _eval_model_label(name: str) -> str:
    return label(EVAL_MODEL_LABELS_KO.get(name, name), EVAL_MODEL_LABELS_EN.get(name, name))


def load_eval_rows(path: Path | str) -> list[dict[str, str]]:
    """Read evaluation CSV file as a list of row dictionaries."""
    csv_path = Path(path)
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"Empty evaluation CSV: {csv_path}")
    return rows


def _normalize_rows(rows: RowsInput) -> list[dict[str, Any]]:
    """Accept a CSV path, pandas DataFrame, or iterable of row mappings."""
    if isinstance(rows, (Path, str)):
        return load_eval_rows(rows)
    if hasattr(rows, "to_dict") and callable(rows.to_dict):
        records = rows.to_dict(orient="records")
        return [dict(r) for r in records]
    if isinstance(rows, Iterable):
        out = [dict(r) for r in rows]
        if not out:
            raise ValueError("Evaluation rows are empty")
        return out
    raise TypeError(f"Unsupported rows input type: {type(rows)!r}")


def _find_col(fieldnames: Sequence[str], candidates: Sequence[str]) -> str | None:
    lower_map = {k.lower(): k for k in fieldnames}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _parse_optional_float(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, float):
        return None if np.isnan(raw) else raw
    s = str(raw).strip()
    if not s or s.lower() == "nan":
        return None
    return float(s)


def cross_eval_grid(rows: RowsInput) -> tuple[list[str], list[str], np.ndarray]:
    """Build `(policies, eval_models, grid)` matrix of expected points from rows.

    Supports both long-format rows (`policy`/`solved_on`, `eval_model`/`evaluated_on`,
    `value`/`expected_points`) and wide-format matrix rows.
    """
    data = _normalize_rows(rows)
    fieldnames = list(data[0].keys())

    policy_col = _find_col(
        fieldnames, ("policy", "policy_model", "solved_on", "solve_model", "solver")
    )
    eval_col = _find_col(
        fieldnames, ("eval_model", "evaluated_on", "env_model", "environment", "model")
    )
    val_col = _find_col(
        fieldnames, ("value", "expected_points", "expected_reward", "points", "reward")
    )

    if policy_col and eval_col and val_col:
        policies = list(dict.fromkeys(str(r[policy_col]) for r in data))
        eval_models = list(dict.fromkeys(str(r[eval_col]) for r in data))
        grid = np.full((len(policies), len(eval_models)), np.nan, dtype=float)
        p_idx = {p: i for i, p in enumerate(policies)}
        e_idx = {e: j for j, e in enumerate(eval_models)}
        for r in data:
            grid[p_idx[str(r[policy_col])], e_idx[str(r[eval_col])]] = float(r[val_col])
        return policies, eval_models, grid

    # Wide matrix fallback: first column = policy/solved_on, remaining = eval models.
    row_col = fieldnames[0]
    eval_models = [str(c) for c in fieldnames[1:]]
    policies = [str(r[row_col]) for r in data]
    grid = np.array([[float(r[e]) for e in eval_models] for r in data], dtype=float)
    return policies, eval_models, grid


def best_maxmin_weight(rows: RowsInput) -> tuple[float, float]:
    """Return `(best_w_toy, best_worst_value)` maximizing worst-case expected points.

    Considers only rows with a numeric `w_toy` value. Ties break toward smaller `w_toy`.
    """
    data = _normalize_rows(rows)
    fieldnames = list(data[0].keys())
    w_col = _find_col(fieldnames, ("w_toy", "weight", "w"))
    eval_col = _find_col(
        fieldnames, ("eval_model", "evaluated_on", "env_model", "environment", "model")
    )
    val_col = _find_col(
        fieldnames, ("value", "expected_points", "expected_reward", "points", "reward")
    )
    if not (w_col and eval_col and val_col):
        raise ValueError("Rows must contain w_toy, eval_model, and value columns")

    by_w: dict[float, dict[str, float]] = {}
    for r in data:
        w = _parse_optional_float(r.get(w_col))
        if w is None:
            continue
        by_w.setdefault(w, {})[str(r[eval_col])] = float(r[val_col])

    if not by_w:
        raise ValueError("No rows with numeric w_toy found")

    best_w: float | None = None
    best_worst = -float("inf")
    for w in sorted(by_w):
        worst = min(by_w[w].values())
        if worst > best_worst:
            best_worst = worst
            best_w = w

    assert best_w is not None
    return best_w, best_worst


def best_human_rule(rows: RowsInput) -> tuple[str, float] | None:
    """Return `(policy_name, worst_case_value)` for the best human rule (`solved_on == 'rule'`)."""
    data = _normalize_rows(rows)
    fieldnames = list(data[0].keys())
    policy_col = _find_col(fieldnames, ("policy", "policy_model"))
    solved_col = _find_col(fieldnames, ("solved_on", "solve_model"))
    val_col = _find_col(
        fieldnames, ("value", "expected_points", "expected_reward", "points", "reward")
    )
    if not (policy_col and val_col):
        return None

    rule_vals: dict[str, list[float]] = {}
    for r in data:
        is_rule = False
        if solved_col is not None and str(r.get(solved_col, "")).strip().lower() == "rule":
            is_rule = True
        elif str(r.get(policy_col, "")) in {"never_change", "habitual_subs", "chase_or_protect"}:
            is_rule = True
        if is_rule:
            rule_vals.setdefault(str(r[policy_col]), []).append(float(r[val_col]))

    if not rule_vals:
        return None

    best_name = max(rule_vals, key=lambda name: min(rule_vals[name]))
    return best_name, min(rule_vals[best_name])


def max_regret_by_policy(rows: RowsInput) -> list[tuple[str, float]]:
    """Return `(policy, max_regret)` pairs sorted ascending by max regret (best first)."""
    data = _normalize_rows(rows)
    fieldnames = list(data[0].keys())
    policy_col = _find_col(
        fieldnames, ("policy", "policy_model", "solved_on", "solve_model", "solver")
    )
    eval_col = _find_col(
        fieldnames, ("eval_model", "evaluated_on", "env_model", "environment", "model")
    )
    regret_col = _find_col(fieldnames, ("regret", "max_regret"))
    val_col = _find_col(
        fieldnames, ("value", "expected_points", "expected_reward", "points", "reward")
    )
    if not policy_col:
        raise ValueError("Rows must contain a policy column")

    regrets: dict[str, list[float]] = {}
    if regret_col is not None:
        for r in data:
            regrets.setdefault(str(r[policy_col]), []).append(float(r[regret_col]))
    elif eval_col is not None and val_col is not None:
        best_per_eval: dict[str, float] = {}
        for r in data:
            em = str(r[eval_col])
            v = float(r[val_col])
            best_per_eval[em] = max(best_per_eval.get(em, -float("inf")), v)
        for r in data:
            em = str(r[eval_col])
            v = float(r[val_col])
            regrets.setdefault(str(r[policy_col]), []).append(best_per_eval[em] - v)
    else:
        raise ValueError("Rows must contain regret or (eval_model, value) columns")

    summary = [(p, max(vals)) for p, vals in regrets.items()]
    summary.sort(key=lambda item: item[1])
    return summary


def plot_cross_eval(
    rows: RowsInput,
    *,
    title: str = "",
) -> Figure:
    """Plot policy (solved-on model) x evaluated-on model expected points heatmap.

    Annotates each cell with its expected points and highlights each column's maximum.
    """
    configure_style()
    policies, eval_models, grid = cross_eval_grid(rows)

    fig_w = max(6.8, 2.1 * len(eval_models) + 2.8)
    fig_h = max(4.4, 0.72 * len(policies) + 2.1)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    im = ax.imshow(grid, cmap="YlGnBu", aspect="auto")

    finite = grid[np.isfinite(grid)]
    mid = float(0.5 * (finite.min() + finite.max())) if finite.size else 0.0

    # Find column maxima (all rows tied within 1e-9 of column max).
    col_max: list[float] = []
    for j in range(len(eval_models)):
        col_vals = grid[:, j]
        col_finite = col_vals[np.isfinite(col_vals)]
        col_max.append(float(col_finite.max()) if col_finite.size else float("nan"))

    for i in range(len(policies)):
        for j in range(len(eval_models)):
            v = grid[i, j]
            if not np.isfinite(v):
                continue
            is_best = np.isfinite(col_max[j]) and abs(v - col_max[j]) <= 1e-9
            text_str = f"{v:.3f}★" if is_best else f"{v:.3f}"
            ax.text(
                j,
                i,
                text_str,
                ha="center",
                va="center",
                color="#FFFFFF" if v >= mid else "#1A202C",
                fontsize=10.5 if is_best else 9.8,
                fontweight="bold" if is_best else "normal",
            )
            if is_best:
                rect = Rectangle(
                    (j - 0.48, i - 0.48),
                    0.96,
                    0.96,
                    fill=False,
                    edgecolor="#D69E2E",
                    linewidth=2.4,
                    zorder=4,
                )
                ax.add_patch(rect)

    ax.set_xticks(np.arange(len(eval_models)))
    ax.set_xticklabels([_eval_model_label(e) for e in eval_models], fontsize=9.8)
    ax.set_yticks(np.arange(len(policies)))
    ax.set_yticklabels([_policy_label(p) for p in policies], fontsize=9.6)
    ax.set_xlabel(label("평가 모델 (Evaluated On)", "Evaluated On Model"), fontsize=10.2)
    ax.set_ylabel(label("정책 / 계획 모델 (Policy)", "Policy / Solved-On Model"), fontsize=10.2)
    ax.set_title(
        title
        or label(
            "교차 평가: 정책 × 평가 모델 기대 승점 (5강 MDP p.74–75 · 6강 ML p.33 모델 오지정)",
            "Cross-Evaluation: Policy × Eval Model Expected Points "
            "(Lec 5 MDP p.74–75 · Lec 6 ML p.33)",
        ),
        fontsize=11.0,
        fontweight="bold",
        pad=11,
    )

    cbar = fig.colorbar(im, ax=ax, shrink=0.88)
    cbar.set_label(label("기대 승점 V^π(s0)", "Expected Points V^π(s0)"), fontsize=9.5)

    if finite.size:
        min_flat = int(np.nanargmin(grid))
        min_i, min_j = divmod(min_flat, len(eval_models))
        min_val = float(grid[min_i, min_j])
        min_policy = _policy_label(policies[min_i])
        min_eval = _eval_model_label(eval_models[min_j])
        note = label(
            f"★ 금색 테두리 = 각 평가 모델(열) 최고 기대 승점 | "
            f"최저: {min_policy} ({min_eval} 평가, {min_val:.3f})",
            f"★ Gold border = best expected points per column | "
            f"Lowest: {min_policy} on {min_eval} ({min_val:.3f})",
        )
    else:
        note = label(
            "★ 금색 테두리 = 각 평가 모델(열) 최고 기대 승점",
            "★ Gold border = best expected points per column",
        )
    fig.text(0.5, 0.01, note, ha="center", va="bottom", fontsize=8.3, color="#4A5568")
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    return fig


def plot_robust_tradeoff(
    rows: RowsInput,
    *,
    title: str = "",
) -> Figure:
    """Plot expected points vs mixture weight `w_toy` across evaluation models.

    Draws the best human rule as a horizontal dashed line and highlights the
    max-min optimal weight `w*`.
    """
    configure_style()
    data = _normalize_rows(rows)
    fieldnames = list(data[0].keys())

    w_col = _find_col(fieldnames, ("w_toy", "weight", "w"))
    eval_col = _find_col(
        fieldnames, ("eval_model", "evaluated_on", "env_model", "environment", "model")
    )
    val_col = _find_col(
        fieldnames, ("value", "expected_points", "expected_reward", "points", "reward")
    )
    if not (w_col and eval_col and val_col):
        raise ValueError("Rows must contain w_toy, eval_model, and value columns")

    eval_models: list[str] = []
    series: dict[str, dict[float, float]] = {}
    for r in data:
        w = _parse_optional_float(r.get(w_col))
        if w is None:
            continue
        em = str(r[eval_col])
        if em not in series:
            eval_models.append(em)
            series[em] = {}
        series[em][w] = float(r[val_col])

    if not series:
        raise ValueError("No mixture weight rows found for plot_robust_tradeoff")

    ws = sorted({w for d in series.values() for w in d})
    worst_curve = [min(series[em][w] for em in eval_models if w in series[em]) for w in ws]
    best_w, best_worst = best_maxmin_weight(data)
    rule_info = best_human_rule(data)

    fig, ax = plt.subplots(figsize=(9.2, 5.2))

    for idx, em in enumerate(eval_models):
        color = EVAL_MODEL_COLORS.get(em, FALLBACK_COLORS[idx % len(FALLBACK_COLORS)])
        marker = EVAL_MODEL_MARKERS.get(em, FALLBACK_MARKERS[idx % len(FALLBACK_MARKERS)])
        xs = [w for w in ws if w in series[em]]
        ys = [series[em][w] for w in xs]
        ax.plot(
            xs,
            ys,
            color=color,
            marker=marker,
            linewidth=2.0,
            markersize=6.5,
            label=_eval_model_label(em),
            zorder=3,
        )

    ax.plot(
        ws,
        worst_curve,
        color="#1A202C",
        linestyle="-",
        linewidth=2.4,
        marker="D",
        markersize=5.5,
        alpha=0.85,
        label=label("최악값 min_m V^π(s0)", "Worst-case min_m V^π(s0)"),
        zorder=4,
    )

    if rule_info is not None:
        rule_name, rule_worst = rule_info
        ax.axhline(
            rule_worst,
            color="#718096",
            linestyle="--",
            linewidth=1.6,
            label=label(
                f"최고 사람 규칙 최악값 ({_policy_label(rule_name)}: {rule_worst:.3f})",
                f"Best human rule worst-case ({_policy_label(rule_name)}: {rule_worst:.3f})",
            ),
            zorder=2,
        )

    ax.axvline(best_w, color="#D69E2E", linestyle=":", linewidth=1.6, zorder=2)
    ax.scatter(
        [best_w],
        [best_worst],
        color="#D69E2E",
        edgecolor="#1A202C",
        linewidth=1.2,
        s=150,
        marker="*",
        zorder=6,
        label=label(
            f"max-min 최적 w_toy={best_w:.2f} (최악값 {best_worst:.3f})",
            f"Max-min best w_toy={best_w:.2f} (worst={best_worst:.3f})",
        ),
    )

    offset_x = -0.22 if best_w > 0.6 else 0.05
    ax.annotate(
        label(
            f"최악값 최대\nw={best_w:.2f} ({best_worst:.3f})",
            f"Max-min optimum\nw={best_w:.2f} ({best_worst:.3f})",
        ),
        xy=(best_w, best_worst),
        xytext=(max(0.02, min(0.72, best_w + offset_x)), best_worst - 0.22),
        fontsize=8.8,
        fontweight="bold",
        color="#744210",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#FEFCBF", "ec": "#D69E2E", "lw": 1.0},
        arrowprops={"arrowstyle": "->", "color": "#B7791F", "lw": 1.2},
        zorder=7,
    )

    ax.set_xticks(ws)
    ax.set_xticklabels([f"{w:.2f}" for w in ws], fontsize=9.5)
    ax.set_xlim(-0.04, 1.04)
    all_vals = [v for d in series.values() for v in d.values()]
    if rule_info is not None:
        all_vals.append(rule_info[1])
    y_lo, y_hi = min(all_vals), max(all_vals)
    y_pad = max(0.08, 0.14 * (y_hi - y_lo))
    ax.set_ylim(y_lo - y_pad, y_hi + y_pad * 0.7)

    ax.set_xlabel(
        label(
            "혼합 가중치 w_toy  (0 = Data 모델 100%,  1 = Toy 모델 100%)",
            "Mixture Weight w_toy  (0 = 100% Data model,  1 = 100% Toy model)",
        ),
        fontsize=10.0,
    )
    ax.set_ylabel(
        label("기대 승점 V^π(s0)", "Expected Points V^π(s0)"),
        fontsize=10.0,
    )
    ax.set_title(
        title
        or label(
            "혼합 정책 가중치(w_toy)별 평가 모델 트레이드오프 (2강 Game: 기대값 vs 최악값 기준)",
            "Mixture Policy Trade-off across Eval Models (Lec 2 Game: Expected vs Worst-Case)",
        ),
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="best", fontsize=8.4)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if rule_info is not None:
        _, rule_worst = rule_info
        delta = best_worst - rule_worst
        if delta > 0:
            note = label(
                f"★ max-min 최적 w_toy={best_w:.2f} (최악값 {best_worst:.3f}) — "
                f"최고 사람 규칙 최악값({rule_worst:.3f})보다 +{delta:.3f}점 우위",
                f"★ Max-min best w_toy={best_w:.2f} (worst {best_worst:.3f}) — "
                f"+{delta:.3f} above best human rule worst-case ({rule_worst:.3f})",
            )
        else:
            note = label(
                f"★ max-min 최적 w_toy={best_w:.2f} (최악값 {best_worst:.3f}) | "
                f"최고 사람 규칙 최악값 {rule_worst:.3f}",
                f"★ Max-min best w_toy={best_w:.2f} (worst {best_worst:.3f}) | "
                f"Best human rule worst-case {rule_worst:.3f}",
            )
    else:
        note = label(
            f"★ max-min 최적 w_toy={best_w:.2f} (평가 모델 최악값 {best_worst:.3f})",
            f"★ Max-min best w_toy={best_w:.2f} (worst-case across eval models {best_worst:.3f})",
        )
    fig.text(0.5, 0.01, note, ha="center", va="bottom", fontsize=8.3, color="#4A5568")
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    return fig


def plot_regret_bars(
    rows: RowsInput,
    *,
    title: str = "",
) -> Figure:
    """Plot horizontal bars of maximum regret across evaluation models per policy."""
    configure_style()
    summary = max_regret_by_policy(rows)
    if not summary:
        raise ValueError("No policies found for regret bars")

    policies = [p for p, _ in summary]
    max_regrets = [r for _, r in summary]
    best_regret = min(max_regrets)

    y = np.arange(len(policies))
    colors: list[str] = []
    edge_colors: list[str] = []
    for p, r in summary:
        if abs(r - best_regret) <= 1e-9:
            colors.append("#2F855A")  # highlight minimax-regret best
            edge_colors.append("#1C4532")
        elif p.startswith("mix_"):
            colors.append("#3182CE")  # mixture policies
            edge_colors.append("#1A365D")
        elif p.startswith("pi_star_"):
            colors.append("#C53030")  # single-model MDP policies
            edge_colors.append("#742A2A")
        else:
            colors.append("#A0AEC0")  # human rules
            edge_colors.append("#4A5568")

    fig_h = max(4.2, 0.48 * len(policies) + 1.8)
    fig, ax = plt.subplots(figsize=(9.2, fig_h))

    bars = ax.barh(
        y,
        max_regrets,
        height=0.62,
        color=colors,
        edgecolor=edge_colors,
        linewidth=0.9,
    )

    max_val = max(max_regrets) if max_regrets else 0.5
    for bar, r in zip(bars, max_regrets, strict=True):
        is_best = abs(r - best_regret) <= 1e-9
        ax.text(
            r + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{r:.3f}" + (" ★" if is_best else ""),
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold" if is_best else "normal",
            color="#1C4532" if is_best else "#1A202C",
        )

    ax.set_yticks(y)
    ax.set_yticklabels([_policy_label(p) for p in policies], fontsize=9.3)
    ax.invert_yaxis()
    ax.set_xlim(0.0, max_val * 1.18)
    ax.set_xlabel(
        label(
            "최대 Regret = max_m [ V*_m(s0) − V^π_m(s0) ]  (낮을수록 강건)",
            "Max Regret = max_m [ V*_m(s0) − V^π_m(s0) ]  (lower = more robust)",
        ),
        fontsize=9.8,
    )
    ax.set_title(
        title
        or label(
            "정책별 최대 Regret 비교 (2강 Game: 최악값·Minimax Regret · 5강 MDP 모델 불확실성)",
            "Maximum Regret by Policy (Lec 2 Game: Minimax Regret · Lec 5 MDP Uncertainty)",
        ),
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    note = label(
        "초록(★)=Minimax Regret 최선 | 파랑=혼합 정책 | 빨강=단일 모델 π* | 회색=사람 규칙",
        "Green(★)=Minimax-regret best | Blue=Mixture | Red=Single-model π* | Gray=Human rules",
    )
    fig.text(0.5, 0.01, note, ha="center", va="bottom", fontsize=8.3, color="#4A5568")
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    return fig


def generate_robustness_figures(
    *,
    cross_eval_csv: Path = DEFAULT_CROSS_EVAL_CSV,
    robust_eval_csv: Path = DEFAULT_ROBUST_EVAL_CSV,
    out_dir: Path | None = None,
) -> list[Path]:
    """Generate `data_cross_eval.png`, `robust_tradeoff.png`, and `robust_regret.png`."""
    cross_rows = load_eval_rows(cross_eval_csv)
    robust_rows = load_eval_rows(robust_eval_csv)

    paths: list[Path] = []
    paths.append(save(plot_cross_eval(cross_rows), "data_cross_eval", out_dir=out_dir, close=True))
    paths.append(
        save(plot_robust_tradeoff(robust_rows), "robust_tradeoff", out_dir=out_dir, close=True)
    )
    paths.append(save(plot_regret_bars(robust_rows), "robust_regret", out_dir=out_dir, close=True))
    return paths


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate model-uncertainty and robustness figures."
    )
    parser.add_argument(
        "--cross-eval-csv",
        type=Path,
        default=DEFAULT_CROSS_EVAL_CSV,
        help="Path to cross_eval.csv.",
    )
    parser.add_argument(
        "--robust-eval-csv",
        type=Path,
        default=DEFAULT_ROBUST_EVAL_CSV,
        help="Path to robust_eval.csv.",
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for PNGs.")
    args = parser.parse_args(argv)

    paths = generate_robustness_figures(
        cross_eval_csv=args.cross_eval_csv,
        robust_eval_csv=args.robust_eval_csv,
        out_dir=args.out_dir,
    )
    for p in paths:
        print(f"saved: {p}")


if __name__ == "__main__":
    main()
