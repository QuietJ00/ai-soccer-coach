"""Learning curves and coach comparison figures for final presentation (Stage 3).

Owner: antigravity.
Usage:
    python -m soccer_coach.viz.learning --compute   # run training/eval, save CSVs + PNGs
    python -m soccer_coach.viz.learning             # plot PNGs from existing CSVs (fast)

All plot_* functions are pure functions taking loaded table rows and returning matplotlib Figures.
"""

from __future__ import annotations

import argparse
import functools
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import Policy, Stance
from soccer_coach.mdp.toy_model import ToyTransitionModel
from soccer_coach.solver.value_iteration import solve
from soccer_coach.viz.data_model import plot_data_vs_toy_policy
from soccer_coach.viz.learning_compute import (
    CHOICE_REF_LABELS,
    SUB_COSTS,
    compute_all_data,
    compute_online_data,
)
from soccer_coach.viz.style import (
    DATA_DIR,
    configure_style,
    label,
    read_csv_rows,
    save,
    write_csv_rows,
)

Row = dict[str, str]
__all__ = [
    "CHOICE_REF_LABELS",
    "SUB_COSTS",
    "Row",
    "compute_all_data",
    "compute_online_data",
    "generate_learning_figures",
    "main",
    "plot_belief_probs",
    "plot_choice_probs",
    "plot_data_vs_toy_if_available",
    "plot_model_vs_dqn",
    "plot_online_learning",
    "plot_opponent_performance",
    "plot_overfitting_curve",
    "plot_sub_cost_sensitivity",
    "read_csv",
    "write_csv",
]


def write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, object]]) -> Path:
    return write_csv_rows(path, fieldnames, rows)


def read_csv(path: Path) -> list[Row]:
    return read_csv_rows(path)


# ---------------------------------------------------------------------------
# Pure plotting functions (read rows, return Figure)
# ---------------------------------------------------------------------------


def _ref_map(rows: Sequence[Row]) -> dict[str, float]:
    return {r["metric"]: float(r["value"]) for r in rows}


def plot_model_vs_dqn(
    rows: Sequence[Row],
    refs: Mapping[str, float],
    *,
    title: str = "",
) -> Figure:
    """Plot model-based vs DQN learning curves (expected points & optimal agreement)."""
    configure_style()
    fig, (ax_val, ax_agr) = plt.subplots(1, 2, figsize=(13.2, 4.9))

    series_style = {
        "model_based": ("#2B6CB0", "o", label("Model-Based (신경망 전이모델 + VI)", "Model-Based")),
        "dqn": ("#C53030", "s", label("DQN (Model-Free Q-Network)", "DQN (Model-Free)")),
    }

    for method, (color, marker, lbl) in series_style.items():
        pts = [r for r in rows if r["method"] == method]
        if not pts:
            continue
        eps = [int(r["episodes"]) for r in pts]
        vals = [float(r["value"]) for r in pts]
        agrs = [float(r["agreement"]) * 100.0 for r in pts]
        ax_val.plot(eps, vals, color=color, marker=marker, linewidth=2.2, markersize=5.5, label=lbl)
        ax_agr.plot(eps, agrs, color=color, marker=marker, linewidth=2.2, markersize=5.5, label=lbl)

    if "optimal_league" in refs:
        ax_val.axhline(
            refs["optimal_league"],
            color="#2F855A",
            linestyle="--",
            linewidth=1.5,
            label=label(
                f"MDP 최적 ({refs['optimal_league']:.3f})",
                f"MDP Optimal ({refs['optimal_league']:.3f})",
            ),
        )
    if "best_baseline_league" in refs:
        ax_val.axhline(
            refs["best_baseline_league"],
            color="#718096",
            linestyle=":",
            linewidth=1.5,
            label=label(
                f"최고 베이스라인 ({refs['best_baseline_league']:.3f})",
                f"Best Baseline ({refs['best_baseline_league']:.3f})",
            ),
        )

    ax_val.set_xlabel(label("누적 학습 경기 수", "Training Matches"), fontsize=10)
    ax_val.set_ylabel(label("정확 기대 승점 V^π(s0)", "Exact Expected Points V^π(s0)"), fontsize=10)
    ax_val.set_title(
        label("기대 승점 학습 곡선", "Expected Points Learning Curve"),
        fontsize=11,
        fontweight="bold",
    )
    ax_val.legend(frameon=False, loc="lower right", fontsize=8.8)
    ax_val.grid(linestyle=":", alpha=0.5)
    ax_val.spines["top"].set_visible(False)
    ax_val.spines["right"].set_visible(False)

    ax_agr.set_xlabel(label("누적 학습 경기 수", "Training Matches"), fontsize=10)
    ax_agr.set_ylabel(label("최적 정책 일치율 (%)", "Optimal Policy Agreement (%)"), fontsize=10)
    ax_agr.set_ylim(0, 102)
    ax_agr.set_title(
        label("최적 정책(π*)과의 결정 일치 비율", "Agreement with Optimal Policy π*"),
        fontsize=11,
        fontweight="bold",
    )
    ax_agr.legend(frameon=False, loc="lower right", fontsize=8.8)
    ax_agr.grid(linestyle=":", alpha=0.5)
    ax_agr.spines["top"].set_visible(False)
    ax_agr.spines["right"].set_visible(False)

    fig.suptitle(
        title
        or label(
            "Model-Based vs DQN 학습 곡선 비교 (7강 Deep Learning p.43–45)",
            "Model-Based vs DQN Learning Curves (Lec 7 Deep Learning p.43-45)",
        ),
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    note = label(
        "5분마다 상태 전이 라벨이 생기는 model-based가 최종 승점만 받는 DQN보다 "
        "훨씬 적은 경기로 최적에 수렴한다.",
        "Model-based gets a label every 5 minutes and converges much faster than model-free DQN.",
    )
    fig.text(0.5, 0.01, note, ha="center", va="bottom", fontsize=8.8, color="#4A5568")
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.93))
    return fig


def plot_online_learning(
    rows: Sequence[Row],
    refs: Mapping[str, float],
    *,
    title: str = "",
) -> Figure:
    """Plot OnlineCoach held-out 40-team benchmark value vs matches played."""
    configure_style()
    fig, ax = plt.subplots(figsize=(10.6, 5.4))

    matches = [int(r["matches"]) for r in rows]
    scratch_vals = [float(r["heldout_value"]) for r in rows]
    has_prior_wrong = bool(rows) and "prior_wrong_value" in rows[0]
    has_prior_correct = bool(rows) and "prior_correct_value" in rows[0]

    if has_prior_wrong:
        pw_vals = [float(r["prior_wrong_value"]) for r in rows]
        ax.plot(
            matches,
            pw_vals,
            color="#2B6CB0",
            marker="o",
            linewidth=2.3,
            markersize=5,
            label=label(
                "사전지식(오차) + 보정 (OnlineCoach.with_prior)",
                "Prior (wrong) + correction",
            ),
        )
    if has_prior_correct:
        pc_vals = [float(r["prior_correct_value"]) for r in rows]
        ax.plot(
            matches,
            pc_vals,
            color="#319795",
            marker="^",
            linestyle="--",
            linewidth=1.7,
            markersize=4.2,
            label=label(
                "사전지식(정확 Toy) + 보정 (참고)",
                "Prior (correct Toy) + correction (ref)",
            ),
        )

    ax.plot(
        matches,
        scratch_vals,
        color="#C53030" if has_prior_wrong else "#2B6CB0",
        marker="s" if has_prior_wrong else "o",
        linewidth=2.1,
        markersize=4.8,
        label=label(
            "무지 출발 (OnlineCoach, 사전지식 없음)",
            "From scratch (OnlineCoach, no prior)",
        ),
    )

    ref_lines = [
        ("bench_oracle", "#2F855A", "--", label("상대를 다 아는 최적 (Oracle)", "Oracle")),
        ("bench_nominal", "#4A5568", "-.", label("기본 상대용 MDP (Nominal)", "Nominal MDP")),
        (
            "bench_fixed_rule",
            "#B7791F",
            ":",
            label("고정 규칙 (지면 공격, 이기면 수비)", "Fixed rule"),
        ),
        (
            "bench_untrained",
            "#718096",
            ":",
            label("학습 안 된 코치 (= 무변화)", "Untrained (= never change)"),
        ),
    ]
    for key, color, ls, lbl in ref_lines:
        if key in refs:
            v = refs[key]
            ax.axhline(v, color=color, linestyle=ls, linewidth=1.4, label=f"{lbl} ({v:.3f})")

    ax.set_xlabel(
        label("누적 경기 수 (랜덤 상대)", "Matches Played (Random Opponents)"), fontsize=10
    )
    ax.set_ylabel(
        label("처음 보는 상대 40팀 평균 기대 승점", "Mean Expected Points (40 Held-Out Opponents)"),
        fontsize=10,
    )
    fig.suptitle(
        title
        or label(
            "온라인 학습 코치 비교: 무지 출발 vs 사전지식+보정 (6강 ML p.33: Held-Out 평가)",
            "OnlineCoach: From Scratch vs Prior + Correction (Lec 6 ML p.33: Held-Out Eval)",
        ),
        fontsize=11.8,
        fontweight="bold",
        y=0.98,
    )
    handles, leg_labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        fontsize=8.3,
        ncol=2 if has_prior_wrong else 2,
    )
    ax.grid(linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    note = label(
        "무지 출발은 1.126(무변화)에서 시작해 400경기 안에 개선되지 않으며, "
        "오차가 있는 사전지식에서 보정을 학습하면 일반화 실력이 크게 오른다.",
        "From-scratch starts at 1.126 (never_change) and does not improve in 400 matches; "
        "prior + correction improves steadily with experience.",
    )
    fig.text(0.5, 0.01, note, ha="center", va="bottom", fontsize=8.6, color="#4A5568")
    top_margin = 0.77 if has_prior_wrong else 0.82
    fig.tight_layout(rect=(0.0, 0.06, 1.0, top_margin))
    return fig


def plot_overfitting_curve(rows: Sequence[Row], *, title: str = "") -> Figure:
    """Plot random-opponent training vs same-seed repetition overfitting curve (Lec 6 p.58)."""
    configure_style()
    fig, ax = plt.subplots(figsize=(10.2, 5.0))

    matches = [int(r["matches"]) for r in rows]
    rand_ho = [float(r["random_heldout"]) for r in rows]
    same_ho = [float(r["same_heldout"]) for r in rows]
    same_tr = [float(r["same_train_opp"]) for r in rows]

    has_scratch = bool(rows) and "scratch_random_heldout" in rows[0]
    prefix_ko = "사전지식(오차)+보정 · " if has_scratch else ""
    prefix_en = "Prior(wrong)+corr · " if has_scratch else ""

    ax.plot(
        matches,
        rand_ho,
        color="#2B6CB0",
        marker="o",
        linewidth=2.3,
        markersize=4.8,
        label=label(
            f"{prefix_ko}랜덤 상대 학습 → 처음 보는 40팀 평가 (일반화)",
            f"{prefix_en}Random opponents → Held-out 40",
        ),
    )
    ax.plot(
        matches,
        same_ho,
        color="#C53030",
        marker="s",
        linewidth=2.3,
        markersize=4.8,
        label=label(
            f"{prefix_ko}같은 상대·seed 반복 → 처음 보는 40팀 평가 (과적합)",
            f"{prefix_en}Same seed → Held-out 40",
        ),
    )
    ax.plot(
        matches,
        same_tr,
        color="#C53030",
        linestyle="--",
        linewidth=1.7,
        alpha=0.8,
        label=label(
            f"{prefix_ko}같은 상대·seed 반복 → 훈련 상대 평가 (훈련 성적)",
            f"{prefix_en}Same seed → Training opp",
        ),
    )

    ax.set_xlabel(label("누적 경기 수", "Matches Played"), fontsize=10)
    ax.set_ylabel(label("기대 승점", "Expected Points"), fontsize=10)
    ax.set_title(
        title
        or label(
            "과적합(Overfitting) 곡선: 랜덤 상대 vs 같은 seed 반복 (6강 ML p.33, 58)",
            "Overfitting Curve: Random Opponents vs Same-Seed Replay (Lec 6 ML p.33, 58)",
        ),
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax.legend(frameon=False, loc="best", fontsize=8.8)
    ax.grid(linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    note = label(
        "같은 상대·seed만 반복하면 단일 경기 궤적에 과적합되어 처음 보는 40팀에 대한 "
        "일반화 실력이 정체되는 반면, 랜덤 상대 학습은 일반화 실력이 상승한다.",
        "Replaying one seed overfits to a single trajectory and stalls held-out generalization, "
        "whereas training against random opponents improves it.",
    )
    fig.text(0.5, 0.01, note, ha="center", va="bottom", fontsize=8.8, color="#4A5568")
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 1.0))
    return fig


def plot_belief_probs(rows: Sequence[Row], *, title: str = "") -> Figure:
    """Plot softmax belief evolution P(score), P(concede) across learning stages (Lec 6 p.72-74)."""
    configure_style()
    state_labels = list(dict.fromkeys(r["state_label"] for r in rows))
    n = len(state_labels)
    ncols = min(3, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.8 * nrows), sharey=True)
    axes_flat: list[Axes] = list(np.ravel(axes))

    for ax, st_lbl in zip(axes_flat, state_labels, strict=False):
        sub = sorted([r for r in rows if r["state_label"] == st_lbl], key=lambda x: int(x["stage"]))
        stages = [int(r["stage"]) for r in sub]
        p_sc = [float(r["p_score"]) * 100.0 for r in sub]
        p_co = [float(r["p_concede"]) * 100.0 for r in sub]
        true_sc = float(sub[0]["true_p_score"]) * 100.0
        true_co = float(sub[0]["true_p_concede"]) * 100.0

        x = np.arange(len(stages))
        w = 0.35
        ax.bar(
            x - w / 2,
            p_sc,
            w,
            color="#2B6CB0",
            label=label("예측 득점 확률", "Predicted P(score)"),
        )
        ax.bar(
            x + w / 2,
            p_co,
            w,
            color="#C53030",
            label=label("예측 실점 확률", "Predicted P(concede)"),
        )
        ax.axhline(
            true_sc,
            color="#2B6CB0",
            linestyle="--",
            linewidth=1.3,
            label=label("실제 Toy 득점률", "True Toy P(score)"),
        )
        ax.axhline(
            true_co,
            color="#C53030",
            linestyle="--",
            linewidth=1.3,
            label=label("실제 Toy 실점률", "True Toy P(concede)"),
        )
        ax.set_xticks(x)
        ax.set_xticklabels(
            [label("학습 전", "0") if s == 0 else label(f"{s}경기", f"{s}") for s in stages],
            fontsize=8.5,
        )
        ax.set_title(st_lbl, fontsize=10.5, fontweight="bold")
        ax.set_ylim(0, 42)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for ax in axes_flat[n:]:
        ax.axis("off")

    axes_flat[0].set_ylabel(label("다음 5분 확률 (%)", "Next 5-min Probability (%)"), fontsize=9.5)
    if nrows > 1 and ncols < len(axes_flat):
        axes_flat[ncols].set_ylabel(
            label("다음 5분 확률 (%)", "Next 5-min Probability (%)"), fontsize=9.5
        )

    handles, labels_leg = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels_leg,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=4,
        frameon=False,
        fontsize=8.8,
    )
    fig.suptitle(
        title
        or label(
            "코치가 믿는 5분 득점·실점 확률의 변화 (6강 ML p.72–74: Softmax 출력)",
            "Evolution of Coach Belief Probabilities (Lec 6 ML p.72-74: Softmax Output)",
        ),
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.87))
    return fig


def plot_choice_probs(rows: Sequence[Row], *, title: str = "") -> Figure:
    """Stacked area chart showing 12-action choice probabilities concentrating over matches."""
    configure_style()
    state_labels = list(dict.fromkeys(r["state_label"] for r in rows))
    n = len(state_labels)
    fig, axes = plt.subplots(1, n, figsize=(6.8 * n, 4.8), sharey=True)
    axes_list: list[Axes] = [axes] if n == 1 else list(axes)

    # Distinct tints per stance group (4 actions per stance)
    palette_by_stance = {
        Stance.DEFENSIVE: ["#1A365D", "#2B6CB0", "#63B3ED", "#BEE3F8"],
        Stance.BALANCED: ["#4A5568", "#718096", "#A0AEC0", "#E2E8F0"],
        Stance.ATTACKING: ["#742A2A", "#C53030", "#FC8181", "#FED7D7"],
    }

    for idx, (ax, st_lbl) in enumerate(zip(axes_list, state_labels, strict=True)):
        sub = [r for r in rows if r["state_label"] == st_lbl]
        matches = sorted({int(r["matches"]) for r in sub})
        action_ids = sorted({int(r["action_idx"]) for r in sub})
        lookup = {(int(r["action_idx"]), int(r["matches"])): float(r["probability"]) for r in sub}
        meta = {int(r["action_idx"]): (r["action_short"], Stance(int(r["stance"]))) for r in sub}

        # Sort actions by final-match probability descending so the winning action is at the bottom
        last_m = matches[-1]
        action_ids.sort(key=lambda aid: -lookup.get((aid, last_m), 0.0))

        ys = [np.array([lookup.get((aid, m), 0.0) * 100.0 for m in matches]) for aid in action_ids]
        stance_counts = {Stance.DEFENSIVE: 0, Stance.BALANCED: 0, Stance.ATTACKING: 0}
        colors = []
        leg_labels = []
        for rank, aid in enumerate(action_ids):
            ashort, st = meta[aid]
            c_idx = min(3, stance_counts[st])
            stance_counts[st] += 1
            colors.append(palette_by_stance[st][c_idx])
            leg_labels.append(f"{ashort} ({ys[rank][-1]:.0f}%)" if rank < 4 else "_nolegend_")

        ax.stackplot(
            matches,
            ys,
            labels=leg_labels,
            colors=colors,
            alpha=0.92,
            edgecolor="white",
            linewidth=0.3,
        )
        ax.set_xlim(matches[0], matches[-1])
        ax.set_ylim(0, 100)
        ax.set_xlabel(label("누적 경기 수", "Matches Played"), fontsize=9.5)
        if idx == 0:
            ax.set_ylabel(
                label("행동 선택 확률 (%)", "Action Selection Probability (%)"), fontsize=9.5
            )
        ax.set_title(st_lbl, fontsize=10.8, fontweight="bold")
        ax.legend(
            loc="upper right",
            frameon=True,
            facecolor="white",
            framealpha=0.88,
            fontsize=8.3,
            title=label("최종 상위 행동", "Top final actions"),
            title_fontsize=8.3,
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        title
        or label(
            "경기 수에 따른 12개 결정 선택 확률 변화 (5강 MDP p.109–111 · 6강 ML 탐색→활용)",
            "Action Selection Probability Convergence Across 12 Actions "
            "(Lec 5 MDP p.109-111 · Lec 6 ML)",
        ),
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.93))
    return fig


def plot_opponent_performance(rows: Sequence[Row], *, title: str = "") -> Figure:
    """Bar chart of (Oracle - Coach) gap across 40 held-out benchmark teams."""
    configure_style()
    sorted_rows = sorted(rows, key=lambda r: float(r["gap_online"]), reverse=True)
    x = np.arange(len(sorted_rows))
    gap_onl = np.array([float(r["gap_online"]) for r in sorted_rows])
    gap_fix = np.array([float(r["gap_fixed_rule"]) for r in sorted_rows])
    gap_nom = np.array([float(r["gap_nominal"]) for r in sorted_rows])
    has_scratch = bool(sorted_rows) and "gap_online_scratch" in sorted_rows[0]

    fig, ax = plt.subplots(figsize=(12.5, 4.9))
    w = 0.36
    ax.bar(
        x - w / 2,
        gap_fix,
        w,
        color="#CBD5E0",
        edgecolor="#718096",
        linewidth=0.4,
        label=label(
            f"고정 규칙 격차 (평균 {gap_fix.mean():.3f})",
            f"Fixed Rule gap (mean {gap_fix.mean():.3f})",
        ),
    )
    onl_name_ko = "OnlineCoach(사전지식+보정)" if has_scratch else "OnlineCoach"
    onl_name_en = "OnlineCoach (prior+corr)" if has_scratch else "OnlineCoach"
    ax.bar(
        x + w / 2,
        gap_onl,
        w,
        color="#2B6CB0",
        label=label(
            f"{onl_name_ko} 격차 (평균 {gap_onl.mean():.3f})",
            f"{onl_name_en} gap (mean {gap_onl.mean():.3f})",
        ),
    )
    if has_scratch:
        gap_scr = np.array([float(r["gap_online_scratch"]) for r in sorted_rows])
        ax.plot(
            x,
            gap_scr,
            color="#C53030",
            linestyle="--",
            marker="x",
            markersize=4.0,
            linewidth=1.3,
            alpha=0.85,
            label=label(
                f"무지 출발 격차 (평균 {gap_scr.mean():.3f})",
                f"From-scratch gap (mean {gap_scr.mean():.3f})",
            ),
        )
    ax.plot(
        x,
        gap_nom,
        color="#2F855A",
        marker="o",
        markersize=3.5,
        linewidth=1.5,
        label=label(
            f"기본 MDP 격차 (평균 {gap_nom.mean():.3f})",
            f"Nominal MDP gap (mean {gap_nom.mean():.3f})",
        ),
    )

    ax.set_xticks(x[::2])
    ax.set_xticklabels(
        [f"T{sorted_rows[i]['opponent_id']}" for i in range(0, len(sorted_rows), 2)], fontsize=8
    )
    ax.set_xlabel(
        label(
            "처음 보는 벤치마크 상대 40팀 (OnlineCoach 격차 큰 순 정렬)",
            "40 Held-Out Opponents (sorted by OnlineCoach gap)",
        ),
        fontsize=9.5,
    )
    ax.set_ylabel(
        label("최적(Oracle) 대비 손실 (기대 승점)", "Gap vs Oracle (Expected Points)"), fontsize=9.5
    )
    ax.set_title(
        title
        or label(
            "상대별 성능 분석: 40개 벤치마크 팀별 (Oracle − 코치) 격차 "
            "(6강 ML p.33, 38: Held-Out 오차 분석)",
            "Per-Opponent Gap vs Oracle Across 40 Benchmark Teams "
            "(Lec 6 ML p.33, 38: Error Analysis)",
        ),
        fontsize=11.8,
        fontweight="bold",
        pad=10,
    )
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if sorted_rows:
        worst = sorted_rows[0]
        note = label(
            f"가장 어려운 상대 T{worst['opponent_id']}: {worst['description']}",
            f"Hardest opponent T{worst['opponent_id']} (gap {float(worst['gap_online']):.3f})",
        )
        fig.text(0.5, 0.01, note, ha="center", va="bottom", fontsize=8.4, color="#4A5568")
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 1.0))
    return fig


def plot_sub_cost_sensitivity(rows: Sequence[Row], *, title: str = "") -> Figure:
    """Two-panel sensitivity plot of sub_cost vs average substitutions and expected points."""
    configure_style()
    costs = [float(r["sub_cost"]) for r in rows]
    pts = [float(r["expected_points"]) for r in rows]
    subs = [float(r["avg_subs"]) for r in rows]

    fig, (ax_sub, ax_pt) = plt.subplots(1, 2, figsize=(11.8, 4.5))

    ax_sub.plot(costs, subs, color="#2B6CB0", marker="o", linewidth=2.3, markersize=6.5)
    for c, s in zip(costs, subs, strict=True):
        ax_sub.text(
            c, s + 0.12, f"{s:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold"
        )
    ax_sub.set_xlabel(label("교체 비용 (sub_cost)", "Substitution Cost (sub_cost)"), fontsize=10)
    ax_sub.set_ylabel(
        label("경기당 평균 교체 횟수", "Average Substitutions per Match"), fontsize=10
    )
    ax_sub.set_ylim(0, max(subs) + 0.7)
    ax_sub.set_title(
        label("교체 비용에 따른 평균 교체 횟수 변화", "Avg Substitutions vs sub_cost"),
        fontsize=10.8,
        fontweight="bold",
    )
    ax_sub.grid(linestyle=":", alpha=0.5)
    ax_sub.spines["top"].set_visible(False)
    ax_sub.spines["right"].set_visible(False)

    ax_pt.plot(costs, pts, color="#C53030", marker="s", linewidth=2.3, markersize=6.5)
    span = max(max(pts) - min(pts), 0.02)
    for c, p in zip(costs, pts, strict=True):
        ax_pt.text(
            c, p + span * 0.08, f"{p:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold"
        )
    ax_pt.set_xlabel(label("교체 비용 (sub_cost)", "Substitution Cost (sub_cost)"), fontsize=10)
    ax_pt.set_ylabel(label("최적 기대 승점 V*(s0)", "Optimal Expected Points V*(s0)"), fontsize=10)
    ax_pt.set_ylim(min(pts) - span * 0.25, max(pts) + span * 0.35)
    ax_pt.set_title(
        label("교체 비용에 따른 기대 승점 변화", "Expected Points vs sub_cost"),
        fontsize=10.8,
        fontweight="bold",
    )
    ax_pt.grid(linestyle=":", alpha=0.5)
    ax_pt.spines["top"].set_visible(False)
    ax_pt.spines["right"].set_visible(False)

    fig.suptitle(
        title
        or label(
            "교체 비용(sub_cost) 민감도 분석 (5강 MDP p.32 Living Reward · 6강 ML p.36)",
            "Substitution Cost (sub_cost) Sensitivity "
            "(Lec 5 MDP p.32 Living Reward · Lec 6 ML p.36)",
        ),
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.92))
    return fig


@functools.lru_cache(maxsize=4)
def _cached_toy_and_data_policies(sub_cost: float) -> tuple[Policy, Policy] | None:
    try:
        from soccer_coach.data.transition_model import DataTransitionModel

        data_model = DataTransitionModel.load()
    except (ImportError, FileNotFoundError, AttributeError):
        return None
    _, pi_toy = solve(ToyTransitionModel(), RewardScheme.LEAGUE, sub_cost=sub_cost)
    _, pi_data = solve(data_model, RewardScheme.LEAGUE, sub_cost=sub_cost)
    return pi_toy, pi_data


def plot_data_vs_toy_if_available(
    *,
    sub_cost: float = 0.02,
    out_dir: Path | None = None,
) -> Path | None:
    """Optionally compare DataTransitionModel vs ToyTransitionModel when Codex's model is merged."""
    solved = _cached_toy_and_data_policies(sub_cost)
    if solved is None:
        print("[optional] DataTransitionModel not available yet — skipping data_vs_toy_policy.png")
        return None

    pi_toy, pi_data = solved
    fig = plot_data_vs_toy_policy(pi_toy, pi_data, sub_cost=sub_cost)
    return save(fig, "data_vs_toy_policy", out_dir=out_dir, close=True)


def generate_learning_figures(
    *,
    data_dir: Path | None = None,
    out_dir: Path | None = None,
    sub_cost: float = 0.02,
) -> list[Path]:
    """Read CSVs from `data_dir` and render all Stage 3 PNG figures into `out_dir`."""
    d_dir = data_dir if data_dir is not None else DATA_DIR
    refs = _ref_map(read_csv(d_dir / "references.csv"))
    paths: list[Path] = []

    paths.append(
        save(
            plot_model_vs_dqn(read_csv(d_dir / "model_vs_dqn.csv"), refs),
            "learning_model_vs_dqn",
            out_dir=out_dir,
            close=True,
        )
    )
    paths.append(
        save(
            plot_online_learning(read_csv(d_dir / "online_learning.csv"), refs),
            "online_learning_curve",
            out_dir=out_dir,
            close=True,
        )
    )
    paths.append(
        save(
            plot_overfitting_curve(read_csv(d_dir / "overfitting.csv")),
            "overfitting_curve",
            out_dir=out_dir,
            close=True,
        )
    )
    paths.append(
        save(
            plot_belief_probs(read_csv(d_dir / "belief_probs.csv")),
            "belief_probs_evolution",
            out_dir=out_dir,
            close=True,
        )
    )
    paths.append(
        save(
            plot_choice_probs(read_csv(d_dir / "choice_probs.csv")),
            "choice_probs_evolution",
            out_dir=out_dir,
            close=True,
        )
    )
    paths.append(
        save(
            plot_opponent_performance(read_csv(d_dir / "opponent_performance.csv")),
            "opponent_performance",
            out_dir=out_dir,
            close=True,
        )
    )
    paths.append(
        save(
            plot_sub_cost_sensitivity(read_csv(d_dir / "sub_cost_sensitivity.csv")),
            "sub_cost_sensitivity",
            out_dir=out_dir,
            close=True,
        )
    )

    opt_path = plot_data_vs_toy_if_available(sub_cost=sub_cost, out_dir=out_dir)
    if opt_path is not None:
        paths.append(opt_path)
    return paths


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Compute learning-curve CSVs and render final presentation figures."
    )
    parser.add_argument(
        "--compute",
        action="store_true",
        help="Recompute all CSV data (takes a few minutes) before plotting.",
    )
    parser.add_argument(
        "--online-only",
        action="store_true",
        help="Recompute only OnlineCoach + reference CSVs before plotting.",
    )
    parser.add_argument(
        "--online-matches",
        type=int,
        default=400,
        help="Number of matches for OnlineCoach (default: 400, optional: 2000).",
    )
    parser.add_argument("--sub-cost", type=float, default=0.02)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    if args.compute:
        compute_all_data(
            data_dir=args.data_dir,
            sub_cost=args.sub_cost,
            online_matches=args.online_matches,
        )
    elif args.online_only:
        compute_online_data(
            data_dir=args.data_dir,
            sub_cost=args.sub_cost,
            online_matches=args.online_matches,
        )
    paths = generate_learning_figures(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        sub_cost=args.sub_cost,
    )
    for p in paths:
        print(f"saved: {p}")
    print(f"total elapsed: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
