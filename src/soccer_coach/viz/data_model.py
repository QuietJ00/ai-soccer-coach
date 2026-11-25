"""Data-estimated transition model visualizations and CLI.

Owner: antigravity.
Usage:
    python -m soccer_coach.viz.data_model

All plot_* functions are pure functions returning `matplotlib.figure.Figure`
(or `None` for `plot_cross_eval` when the optional CSV file is absent).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from soccer_coach.data.transition_model import DEFAULT_PARAMS, DataTransitionModel
from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import Policy
from soccer_coach.mdp.toy_model import ToyTransitionModel
from soccer_coach.solver.value_iteration import solve
from soccer_coach.viz.policy_heatmap import plot_policy_comparison
from soccer_coach.viz.style import DATA_DIR, configure_style, label, save

DEFAULT_CROSS_EVAL_CSV = DATA_DIR / "cross_eval.csv"

FEATURE_LABELS_KO: dict[str, str] = {
    "intercept": "절편 (기본 5분 득점률)",
    "stance:DEFENSIVE": "전술: 수비 (vs 균형)",
    "stance:ATTACKING": "전술: 공격 (vs 균형)",
    "sub:LIKE_FOR_LIKE": "교체: 동일 포지션",
    "sub:ATTACKING": "교체: 공격수 투입",
    "sub:DEFENSIVE": "교체: 수비수 투입",
    "score:-2": "점수차: -2 이하",
    "score:-1": "점수차: -1",
    "score:1": "점수차: +1",
    "score:2": "점수차: +2 이상",
    "man:-1": "수적 열세 (-1)",
    "man:1": "수적 우위 (+1)",
    "fatigue:MID": "체력: 중간 (vs 낮음)",
    "fatigue:HIGH": "체력: 높음 (vs 낮음)",
    "second_half": "후반전 (45분 이후)",
}

FEATURE_LABELS_EN: dict[str, str] = {
    "intercept": "Intercept (base 5-min rate)",
    "stance:DEFENSIVE": "Stance: Defensive (vs Bal)",
    "stance:ATTACKING": "Stance: Attacking (vs Bal)",
    "sub:LIKE_FOR_LIKE": "Sub: Like-for-like",
    "sub:ATTACKING": "Sub: Attacking",
    "sub:DEFENSIVE": "Sub: Defensive",
    "score:-2": "Score diff: -2",
    "score:-1": "Score diff: -1",
    "score:1": "Score diff: +1",
    "score:2": "Score diff: +2",
    "man:-1": "Man down (-1)",
    "man:1": "Man advantage (+1)",
    "fatigue:MID": "Fatigue: Mid (vs Low)",
    "fatigue:HIGH": "Fatigue: High (vs Low)",
    "second_half": "Second half",
}

MODEL_LABELS_KO: dict[str, str] = {
    "constant": "상수 모델\n(train 평균)",
    "toy": "Toy 모델\n(수동 파라미터)",
    "data": "데이터 모델\n(StatsBomb MLE)",
    "state_only": "상태 전용 모델\n(행동 제외)",
}

MODEL_LABELS_EN: dict[str, str] = {
    "constant": "Constant\n(train mean)",
    "toy": "Toy Model\n(hand-tuned)",
    "data": "Data Model\n(StatsBomb MLE)",
    "state_only": "State-Only\n(no actions)",
}

MODEL_ORDER: tuple[str, ...] = ("constant", "toy", "data", "state_only")


def load_params(path: Path | str = DEFAULT_PARAMS) -> dict[str, Any]:
    """Load fitted parameter JSON dictionary."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _feature_label(name: str) -> str:
    return label(FEATURE_LABELS_KO.get(name, name), FEATURE_LABELS_EN.get(name, name))


def _model_label(name: str) -> str:
    return label(MODEL_LABELS_KO.get(name, name), MODEL_LABELS_EN.get(name, name))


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


def plot_coefficients(
    params: Mapping[str, Any],
    *,
    include_intercept: bool = False,
    title: str = "",
) -> Figure:
    """Plot scoring/conceding exp(beta) rate multipliers with reference line at 1.0.

    If bootstrap 95% CIs are present in `params`, error bars are drawn; otherwise omitted.
    """
    configure_style()
    names_all = list(params["feature_names"])
    coef_for_all = [float(v) for v in params["coef_for"]]
    coef_ag_all = [float(v) for v in params["coef_against"]]
    if not (len(names_all) == len(coef_for_all) == len(coef_ag_all)):
        raise ValueError("feature_names, coef_for, and coef_against must have equal length")

    intercept_for: float | None = None
    intercept_ag: float | None = None
    features: list[str] = []
    mult_for: list[float] = []
    mult_ag: list[float] = []

    for name, bf, ba in zip(names_all, coef_for_all, coef_ag_all, strict=True):
        if name == "intercept" and not include_intercept:
            intercept_for = math.exp(bf)
            intercept_ag = math.exp(ba)
            continue
        features.append(name)
        mult_for.append(math.exp(bf))
        mult_ag.append(math.exp(ba))

    n = len(features)
    if n == 0:
        raise ValueError("No features to plot")

    ci_map = _extract_bootstrap_ci(params)
    ci_for_rows: list[tuple[int, float, float]] = []
    ci_ag_rows: list[tuple[int, float, float]] = []
    if ci_map is not None:
        for idx, f in enumerate(features):
            entry = ci_map.get(f)
            if not isinstance(entry, Mapping):
                continue
            if "for" in entry:
                f_lo, f_hi = sorted((float(entry["for"][0]), float(entry["for"][1])))
                ci_for_rows.append((idx, f_lo, f_hi))
            if "against" in entry:
                a_lo, a_hi = sorted((float(entry["against"][0]), float(entry["against"][1])))
                ci_ag_rows.append((idx, a_lo, a_hi))
    has_ci = bool(ci_for_rows or ci_ag_rows)

    fig_h = max(4.2, 0.48 * n + 1.8)
    fig, ax = plt.subplots(figsize=(10.5, fig_h))
    y = np.arange(n)
    bar_h = 0.36

    ax.barh(
        y - bar_h / 2,
        mult_for,
        height=bar_h,
        color="#2B6CB0",
        edgecolor="#1A365D",
        linewidth=0.6,
        label=label("우리 득점률 배수 exp(β_for)", "Scoring multiplier exp(β_for)"),
    )
    ax.barh(
        y + bar_h / 2,
        mult_ag,
        height=bar_h,
        color="#C53030",
        edgecolor="#742A2A",
        linewidth=0.6,
        label=label("상대 득점률 배수 exp(β_against)", "Conceding multiplier exp(β_against)"),
    )

    if ci_for_rows:
        y_f = np.array([y[i] - bar_h / 2 for i, _, _ in ci_for_rows], dtype=float)
        mid_f = np.array([0.5 * (lo + hi) for _, lo, hi in ci_for_rows], dtype=float)
        half_f = np.array([0.5 * (hi - lo) for _, lo, hi in ci_for_rows], dtype=float)
        ax.errorbar(
            mid_f,
            y_f,
            xerr=half_f,
            fmt="none",
            ecolor="#1A365D",
            elinewidth=1.1,
            capsize=2.5,
            zorder=4,
        )
    if ci_ag_rows:
        y_a = np.array([y[i] + bar_h / 2 for i, _, _ in ci_ag_rows], dtype=float)
        mid_a = np.array([0.5 * (lo + hi) for _, lo, hi in ci_ag_rows], dtype=float)
        half_a = np.array([0.5 * (hi - lo) for _, lo, hi in ci_ag_rows], dtype=float)
        ax.errorbar(
            mid_a,
            y_a,
            xerr=half_a,
            fmt="none",
            ecolor="#742A2A",
            elinewidth=1.1,
            capsize=2.5,
            zorder=4,
        )

    ax.axvline(1.0, color="#2D3748", linestyle="--", linewidth=1.2, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([_feature_label(f) for f in features], fontsize=9.2)
    ax.invert_yaxis()

    max_val = max(max(mult_for), max(mult_ag), 1.2)
    if ci_for_rows:
        max_val = max(max_val, max(hi for _, _, hi in ci_for_rows))
    if ci_ag_rows:
        max_val = max(max_val, max(hi for _, _, hi in ci_ag_rows))
    ax.set_xlim(0.0, max_val * 1.12)
    ax.set_xlabel(
        label(
            "참조 상태 대비 5분 득점률 배수 exp(β)  (기준선 1.0 = 변화 없음)",
            "5-min Goal Rate Multiplier exp(β) vs Reference (1.0 = no change)",
        ),
        fontsize=9.8,
    )
    ci_tag_ko = " + 95% Match Bootstrap CI" if has_ci else ""
    ci_tag_en = " + 95% Match Bootstrap CI" if has_ci else ""
    ax.set_title(
        title
        or label(
            f"StatsBomb 데이터 모델 추정 계수 exp(β){ci_tag_ko} (6강 ML: Poisson MLE / L2 MAP)",
            f"StatsBomb Data Model Coefficients exp(β){ci_tag_en} (Lec 6 ML: Poisson MLE / L2 MAP)",
        ),
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax.legend(frameon=False, loc="lower right", fontsize=9.2)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    base_info = ""
    if intercept_for is not None and intercept_ag is not None:
        base_info = label(
            f"기준 5분 득점률(절편): 우리 {intercept_for:.4f}, 상대 {intercept_ag:.4f} | ",
            f"Baseline 5-min rate (intercept): for={intercept_for:.4f}, "
            f"against={intercept_ag:.4f} | ",
        )
    note = base_info + label(
        "주의: 관측 데이터 교란(confounding)과 표본 한계로 인과적 전술 효과로 해석할 수 없음",
        "Note: Observational confounding & sparse cells prevent causal interpretation",
    )
    fig.text(0.5, 0.01, note, ha="center", va="bottom", fontsize=8.4, color="#4A5568")
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    return fig


def extract_test_log_likelihood(
    table: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> dict[str, float]:
    """Normalize model-fit inputs (params dict, dict[model, float], or row list) to test LL."""
    if isinstance(table, Mapping):
        meta = table.get("metadata")
        if isinstance(meta, Mapping) and isinstance(meta.get("test_goal_ll"), Mapping):
            raw = meta["test_goal_ll"]
            return {str(k): float(v) for k, v in raw.items()}
        if isinstance(table.get("test_goal_ll"), Mapping):
            raw = table["test_goal_ll"]
            return {str(k): float(v) for k, v in raw.items()}
        result: dict[str, float] = {}
        for k, v in table.items():
            if isinstance(v, Mapping):
                if "test" in v:
                    result[str(k)] = float(v["test"])
                elif "test_ll" in v:
                    result[str(k)] = float(v["test_ll"])
            else:
                result[str(k)] = float(v)
        return result

    result = {}
    for row in table:
        name = str(row.get("model") or row.get("Model") or row.get("name"))
        val = row.get("test") if "test" in row else row.get("Test", row.get("test_ll"))
        if val is None:
            raise ValueError(f"Row missing test log-likelihood value: {row}")
        result[name] = float(val)
    return result


def plot_model_fit(
    table: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    models: Sequence[str] | None = None,
    title: str = "",
) -> Figure:
    """Plot test goal log-likelihood comparison bars (constant / toy / data)."""
    configure_style()
    scores = extract_test_log_likelihood(table)
    if not scores:
        raise ValueError("Model fit table is empty")

    if models is not None:
        ordered = [m for m in models if m in scores]
    else:
        ordered = [m for m in MODEL_ORDER if m in scores]
        ordered.extend(m for m in scores if m not in ordered)

    vals = [scores[m] for m in ordered]
    x = np.arange(len(ordered))
    colors = [
        "#2B6CB0" if m == "data" else "#718096" if m == "constant" else "#A0AEC0" for m in ordered
    ]

    lo = min(vals)
    hi = max(vals)
    span = max(hi - lo, 0.002)
    bottom = lo - span * 0.45
    top = hi + span * 0.50

    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    heights = [v - bottom for v in vals]
    bars = ax.bar(
        x,
        heights,
        bottom=bottom,
        width=0.52,
        color=colors,
        edgecolor="#2D3748",
        linewidth=0.8,
    )
    ax.set_ylim(bottom, top)

    if "constant" in scores:
        ax.axhline(
            scores["constant"],
            color="#C53030",
            linestyle="--",
            linewidth=1.2,
            label=label(
                f"상수 모델 기준선 ({scores['constant']:.5f})",
                f"Constant baseline ({scores['constant']:.5f})",
            ),
        )

    for bar, m, v in zip(bars, ordered, vals, strict=True):
        delta_txt = ""
        if "constant" in scores and m != "constant":
            delta = v - scores["constant"]
            delta_txt = f"\n(Δ={delta:+.5f})"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + span * 0.05,
            f"{v:.5f}{delta_txt}",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold" if m in ("constant", "data") else "normal",
            color="#1A202C",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([_model_label(m) for m in ordered], fontsize=9.5)
    ax.set_ylabel(
        label(
            "Test 평균 득점 로그우도 (높을수록 우수)",
            "Test Mean Goal Log-Likelihood (higher=better)",
        ),
        fontsize=9.6,
    )
    ax.set_title(
        title
        or label(
            "테스트셋(35경기) 득점 로그우도 비교 (6강 ML p.33: Held-Out / Test 평가)",
            "Test-Set (35 Matches) Goal Log-Likelihood Comparison (Lec 6 ML p.33)",
        ),
        fontsize=11.4,
        fontweight="bold",
        pad=10,
    )
    if "constant" in scores:
        ax.legend(frameon=False, loc="lower right", fontsize=8.8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    note = label(
        "데이터 모델(-0.47876)과 상수 모델(-0.47806)의 차이는 -0.00071로 예측력이 거의 비슷하다.",
        "Data model (-0.47876) is nearly tied with constant (-0.47806); diff = -0.00071.",
    )
    if "data" in scores and "constant" in scores:
        d_ll = scores["data"]
        c_ll = scores["constant"]
        diff = d_ll - c_ll
        note = label(
            f"데이터 모델({d_ll:.5f})과 상수 모델({c_ll:.5f})의 차이는 "
            f"{diff:+.5f}로 예측력이 거의 비슷하다.",
            f"Data ({d_ll:.5f}) vs constant ({c_ll:.5f}): "
            f"diff = {diff:+.5f} (near-tied predictive fit).",
        )
    fig.text(0.5, 0.01, note, ha="center", va="bottom", fontsize=8.5, color="#4A5568")
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 1.0))
    return fig


def _parse_cross_eval_csv(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    """Read cross-evaluation CSV in either long format or matrix format."""
    with path.open("r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"Empty cross_eval CSV: {path}")

    fieldnames = list(rows[0].keys())
    lower_map = {k.lower(): k for k in fieldnames}

    solve_candidates = ("solved_on", "solve_model", "policy_model", "policy", "solver")
    eval_candidates = ("evaluated_on", "eval_model", "env_model", "environment", "model")
    val_candidates = ("expected_points", "expected_reward", "value", "points", "reward")

    solve_col = next((lower_map[c] for c in solve_candidates if c in lower_map), None)
    eval_col = next((lower_map[c] for c in eval_candidates if c in lower_map), None)
    val_col = next((lower_map[c] for c in val_candidates if c in lower_map), None)

    if solve_col and eval_col and val_col:
        solvers = list(dict.fromkeys(r[solve_col] for r in rows))
        evals = list(dict.fromkeys(r[eval_col] for r in rows))
        grid = np.full((len(solvers), len(evals)), np.nan, dtype=float)
        s_idx = {s: i for i, s in enumerate(solvers)}
        e_idx = {e: j for j, e in enumerate(evals)}
        for r in rows:
            grid[s_idx[r[solve_col]], e_idx[r[eval_col]]] = float(r[val_col])
        return solvers, evals, grid

    # Wide matrix format: first column = solved-on model, rest = evaluated-on models.
    row_col = fieldnames[0]
    evals = fieldnames[1:]
    solvers = [r[row_col] for r in rows]
    grid = np.array([[float(r[e]) for e in evals] for r in rows], dtype=float)
    return solvers, evals, grid


def plot_cross_eval(
    csv_path: Path | str = DEFAULT_CROSS_EVAL_CSV,
    *,
    title: str = "",
) -> Figure | None:
    """Plot 'solved model x evaluated model' expected points heatmap if CSV exists.

    If `csv_path` does not exist, prints a message and returns `None` without raising.
    """
    path = Path(csv_path)
    if not path.exists():
        print(f"[optional] {path} not found — skipping cross-evaluation figure")
        return None

    configure_style()
    solvers, evals, grid = _parse_cross_eval_csv(path)

    fig, ax = plt.subplots(
        figsize=(max(6.2, 2.2 * len(evals) + 2.2), max(4.2, 1.2 * len(solvers) + 1.8))
    )
    im = ax.imshow(grid, cmap="YlGnBu", aspect="auto")

    finite = grid[np.isfinite(grid)]
    mid = float(0.5 * (finite.min() + finite.max())) if finite.size else 0.0
    for i in range(len(solvers)):
        for j in range(len(evals)):
            v = grid[i, j]
            if np.isfinite(v):
                ax.text(
                    j,
                    i,
                    f"{v:.3f}",
                    ha="center",
                    va="center",
                    color="#FFFFFF" if v >= mid else "#1A202C",
                    fontsize=10.5,
                    fontweight="bold",
                )

    ax.set_xticks(np.arange(len(evals)))
    ax.set_xticklabels(evals, fontsize=9.8)
    ax.set_yticks(np.arange(len(solvers)))
    ax.set_yticklabels(solvers, fontsize=9.8)
    ax.set_xlabel(label("평가 모델 (Evaluated On)", "Evaluated On Model"), fontsize=10)
    ax.set_ylabel(label("정책을 푼 모델 (Solved On)", "Policy Solved On Model"), fontsize=10)
    ax.set_title(
        title
        or label(
            "교차 평가: 푼 모델 × 평가 모델 기대 승점 (5강 MDP: 모델 민감도)",
            "Cross-Evaluation: Solved Model × Evaluated Model Expected Points",
        ),
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    cbar = fig.colorbar(im, ax=ax, shrink=0.88)
    cbar.set_label(label("기대 승점 V^π(s0)", "Expected Points V^π(s0)"), fontsize=9.5)
    fig.tight_layout()
    return fig


def plot_data_vs_toy_policy(
    pi_toy: Policy,
    pi_data: Policy,
    *,
    sub_cost: float = 0.02,
    title: str = "",
) -> Figure:
    """Side-by-side optimal policy heatmaps for Toy vs StatsBomb Data model."""
    return plot_policy_comparison(
        {
            label("Toy 모델 (수동 파라미터)", "Toy Model (Hand-Tuned)"): pi_toy,
            label("StatsBomb 데이터 모델 (MLE)", "StatsBomb Data Model (MLE)"): pi_data,
        },
        title=title
        or label(
            f"Toy vs StatsBomb 데이터 모델 최적 정책 비교 (리그, sub_cost={sub_cost}) "
            "— 5강 MDP / 6강 MLE",
            f"Toy vs StatsBomb Data Model Policy (League, sub_cost={sub_cost}) "
            "— Lec 5 MDP / Lec 6 MLE",
        ),
    )


def generate_data_model_figures(
    *,
    params_path: Path = DEFAULT_PARAMS,
    cross_eval_csv: Path = DEFAULT_CROSS_EVAL_CSV,
    sub_cost: float = 0.02,
    out_dir: Path | None = None,
) -> list[Path]:
    """Generate all data-model PNG figures into `docs/presentation/figures/`."""
    params = load_params(params_path)
    paths: list[Path] = []

    paths.append(save(plot_coefficients(params), "data_coefficients", out_dir=out_dir, close=True))
    paths.append(save(plot_model_fit(params), "data_model_fit", out_dir=out_dir, close=True))

    data_model = DataTransitionModel.load(params_path)
    _, pi_toy = solve(ToyTransitionModel(), RewardScheme.LEAGUE, sub_cost=sub_cost)
    _, pi_data = solve(data_model, RewardScheme.LEAGUE, sub_cost=sub_cost)
    paths.append(
        save(
            plot_data_vs_toy_policy(pi_toy, pi_data, sub_cost=sub_cost),
            "data_vs_toy_policy",
            out_dir=out_dir,
            close=True,
        )
    )

    cross_fig = plot_cross_eval(cross_eval_csv)
    if cross_fig is not None:
        paths.append(save(cross_fig, "data_cross_eval", out_dir=out_dir, close=True))

    return paths


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate data-estimated transition model figures (data_*.png)."
    )
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS, help="Path to params.json.")
    parser.add_argument(
        "--cross-eval-csv",
        type=Path,
        default=DEFAULT_CROSS_EVAL_CSV,
        help="Optional cross-evaluation CSV path.",
    )
    parser.add_argument("--sub-cost", type=float, default=0.02, help="Substitution cost.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for PNGs.")
    args = parser.parse_args(argv)

    paths = generate_data_model_figures(
        params_path=args.params,
        cross_eval_csv=args.cross_eval_csv,
        sub_cost=args.sub_cost,
        out_dir=args.out_dir,
    )
    for p in paths:
        print(f"saved: {p}")


if __name__ == "__main__":
    main()
