"""Interim report visualization functions and CLI (`python -m soccer_coach.viz.report --interim`).

Owner: antigravity.
All plot functions are pure functions returning `matplotlib.figure.Figure`; saving is handled
separately via `soccer_coach.viz.style.save`.
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from soccer_coach.mdp.reward import RewardScheme, terminal_reward
from soccer_coach.mdp.spaces import (
    N_STEPS,
    STEP_MINUTES,
    Action,
    Fatigue,
    Policy,
    Stance,
    State,
    Values,
    all_states,
    initial_state,
    legal_actions,
)
from soccer_coach.mdp.toy_model import ToyParams, ToyTransitionModel
from soccer_coach.mdp.transition import TransitionModel
from soccer_coach.sim.baselines import BASELINES
from soccer_coach.sim.demo import BASELINE_KO, describe, short
from soccer_coach.sim.simulate import MatchStats, evaluate_mc
from soccer_coach.solver.value_iteration import evaluate_policy, q_value, solve
from soccer_coach.viz.diagrams import plot_mdp_diagram
from soccer_coach.viz.policy_heatmap import (
    MINUTES,
    SCORE_DIFFS,
    plot_policy_comparison,
    plot_values,
    value_grid,
)
from soccer_coach.viz.style import (
    STANCE_COLORS,
    CachedTransitionModel,
    configure_style,
    fixed_vars_caption,
    label,
    save,
    stance_name,
)

BASELINE_EN: dict[str, str] = {
    "never_change": "Never change",
    "habitual_subs": "Habitual subs (60/70/80')",
    "chase_or_protect": "Chase behind / protect lead",
}


def plot_toy_stance_rates(params: ToyParams | None = None, title: str = "") -> Figure:
    """Bar chart of ToyParams stance multipliers (ours vs opponent goal rate)."""
    configure_style()
    p = params or ToyParams()
    stances = [Stance.DEFENSIVE, Stance.BALANCED, Stance.ATTACKING]
    us = [p.stance_us[s] for s in stances]
    them = [p.stance_them[s] for s in stances]
    x = np.arange(len(stances))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    bars_us = ax.bar(
        x - width / 2,
        us,
        width,
        color="#2B6CB0",
        edgecolor="#1A365D",
        label=label("우리 득점률 배수 (λ_us)", "Our goal-rate multiplier (λ_us)"),
    )
    bars_them = ax.bar(
        x + width / 2,
        them,
        width,
        color="#C53030",
        edgecolor="#742A2A",
        label=label("상대 득점률 배수 (λ_them)", "Opponent goal-rate multiplier (λ_them)"),
    )
    ax.axhline(1.0, color="#718096", linestyle="--", linewidth=1.0, zorder=1)

    for bars in (bars_us, bars_them):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.03,
                f"×{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([stance_name(s) for s in stances], fontsize=10.5)
    ax.set_ylim(0, max(max(us), max(them)) + 0.32)
    ax.set_ylabel(label("기본 득점률 대비 배수", "Multiplier vs base rate"), fontsize=10)
    ax.set_title(
        title
        or label(
            "Toy 전이모델: 전술별 득점·실점률 배수 (5강 MDP p.29, 36: Transition Model)",
            "Toy Transition Model: Goal-Rate Multipliers by Stance (Lec 5 MDP p.29, 36)",
        ),
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    goals_per_90 = p.base_rate * N_STEPS
    note = label(
        f"기본 5분 기대 득점 λ_base = {p.base_rate:.3f} (90분 약 {goals_per_90:.2f}골) | "
        "균형이 순득실 최대, 수비/공격은 점수·시간에 따라 유리",
        f"Base 5-min rate λ_base = {p.base_rate:.3f} (~{goals_per_90:.2f} goals/90') | "
        "Balanced maximizes net goal diff",
    )
    fig.text(0.5, 0.01, note, ha="center", va="bottom", fontsize=8.5, color="#4A5568")
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 1.0))
    return fig


def backward_snapshots(
    model: TransitionModel,
    scheme: RewardScheme,
    *,
    sub_cost: float = 0.02,
    snapshot_steps: Sequence[int] = (17, 12, 6, 0),
) -> list[tuple[int, Values]]:
    """Run backward induction and capture partial V_k dictionaries at selected time steps."""
    by_t: dict[int, list[State]] = defaultdict(list)
    for s in all_states():
        by_t[s.t].append(s)

    values: Values = {s: terminal_reward(s.score_diff, scheme) for s in by_t[N_STEPS]}
    wanted = set(snapshot_steps)
    captured: dict[int, Values] = {}

    for t in reversed(range(N_STEPS)):
        for s in by_t[t]:
            values[s] = max(q_value(model, values, s, a, sub_cost) for a in legal_actions(s))
        if t in wanted:
            captured[t] = dict(values)

    return [(t, captured[t]) for t in snapshot_steps if t in captured]


def plot_value_iteration_progress(
    snapshots: Sequence[tuple[int, Values]],
    *,
    subs_left: int = 3,
    man_adv: int = 0,
    fatigue: Fatigue | str = "typical",
    vmin: float = 0.0,
    vmax: float = 3.0,
    title: str = "",
) -> Figure:
    """2x2 panel showing V_k filling backwards from full time (t=17) down to kickoff (t=0)."""
    configure_style()
    n = len(snapshots)
    ncols = 2
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.2, 3.6 * nrows), sharex=True, sharey=True)
    axes_flat: list[Axes] = list(np.ravel(axes))
    cmap = plt.get_cmap("YlGnBu").with_extremes(bad="#EDF2F7")
    mid = 0.5 * (vmin + vmax)

    im = None
    for idx, (step_t, vals) in enumerate(snapshots):
        ax = axes_flat[idx]
        grid = value_grid(vals, subs_left=subs_left, man_adv=man_adv, fatigue=fatigue)
        im = ax.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower", aspect="auto")

        for r in range(grid.shape[0]):
            for c in range(grid.shape[1]):
                v = grid[r, c]
                if np.isfinite(v):
                    ax.text(
                        c,
                        r,
                        f"{v:.1f}",
                        ha="center",
                        va="center",
                        color="#FFFFFF" if v >= mid else "#1A202C",
                        fontsize=6.8,
                        fontweight="bold",
                    )

        ax.set_xticks(range(0, N_STEPS, 2))
        ax.set_xticklabels([str(MINUTES[i]) for i in range(0, N_STEPS, 2)], fontsize=8)
        ax.set_yticks(range(len(SCORE_DIFFS)))
        ax.set_yticklabels([f"{d:+d}" if d != 0 else "0" for d in SCORE_DIFFS], fontsize=8.5)
        ax.set_xlim(-0.5, N_STEPS - 0.5)
        ax.set_ylim(-0.5, len(SCORE_DIFFS) - 0.5)
        ax.set_xticks(np.arange(-0.5, N_STEPS, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(SCORE_DIFFS), 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=0.9)
        ax.tick_params(which="minor", bottom=False, left=False)

        k_steps = N_STEPS - step_t
        minute = step_t * STEP_MINUTES
        ax.set_title(
            label(
                f"{minute}분까지 역산 완료 (k = {k_steps}스텝, 회색 = 미계산)",
                f"Computed down to {minute}' (k = {k_steps} steps, gray = uncomputed)",
            ),
            fontsize=10.5,
            fontweight="bold",
            pad=6,
        )
        if idx // ncols == nrows - 1:
            ax.set_xlabel(label("경기 시간 (분)", "Match Time (min)"), fontsize=9.5)
        if idx % ncols == 0:
            ax.set_ylabel(label("점수차", "Score Diff"), fontsize=9.5)

    for ax in axes_flat[n:]:
        ax.axis("off")

    suptitle = title or label(
        "Value Iteration 역방향 계산 과정 V_k(s) (5강 MDP p.47–49: Time-Limited Value)",
        "Backward Value Iteration Progress V_k(s) (Lec 5 MDP p.47-49)",
    )
    fig.suptitle(suptitle, fontsize=12.5, fontweight="bold", y=0.99)

    if im is not None:
        cbar_ax = fig.add_axes((0.92, 0.14, 0.018, 0.74))
        cbar = fig.colorbar(im, cax=cbar_ax)
        cbar.set_label(label("기대 승점 V_k(s)", "Expected Points V_k(s)"), fontsize=9.5)

    caption = fixed_vars_caption(subs_left, man_adv, fatigue)
    fig.text(0.47, 0.01, caption, ha="center", va="bottom", fontsize=8.8, color="#4A5568")
    fig.subplots_adjust(left=0.06, right=0.89, top=0.88, bottom=0.11, wspace=0.08, hspace=0.28)
    return fig


def default_q_states() -> list[tuple[str, State]]:
    return [
        (
            label("70분 0:1 (남은 교체 3, 체력 높음)", "70' 0-1 (3 subs left, High fatigue)"),
            State(t=14, score_diff=-1, subs_left=3, man_adv=0, fatigue=Fatigue.HIGH),
        ),
        (
            label("80분 1:0 (남은 교체 2, 체력 높음)", "80' 1-0 (2 subs left, High fatigue)"),
            State(t=16, score_diff=1, subs_left=2, man_adv=0, fatigue=Fatigue.HIGH),
        ),
    ]


def _action_label(a: Action) -> str:
    return label(describe(a), f"{a.stance.name.title()} + {a.sub.name.replace('_', ' ').title()}")


def plot_q_values(
    model: TransitionModel,
    values: Values,
    states: Sequence[tuple[str, State]] | None = None,
    *,
    sub_cost: float = 0.02,
    title: str = "",
) -> Figure:
    """Horizontal bar chart of Q(s, a) for all legal actions, highlighting argmax."""
    configure_style()
    items = list(states) if states is not None else default_q_states()
    n = len(items)
    fig, axes = plt.subplots(1, n, figsize=(7.2 * n, 5.4))
    axes_list: list[Axes] = [axes] if n == 1 else list(axes)

    for ax, (sit_title, state) in zip(axes_list, items, strict=True):
        actions = legal_actions(state)
        scored = [(a, q_value(model, values, state, a, sub_cost)) for a in actions]
        scored.sort(key=lambda pair: pair[1])  # ascending so best is at top

        best_q = scored[-1][1]
        y = np.arange(len(scored))
        qs = [q for _, q in scored]
        colors = [STANCE_COLORS[a.stance] for a, _ in scored]
        edgecolors = ["#1A202C" if abs(q - best_q) < 1e-12 else "#718096" for _, q in scored]
        linewidths = [2.2 if abs(q - best_q) < 1e-12 else 0.7 for _, q in scored]

        bars = ax.barh(y, qs, color=colors, edgecolor=edgecolors, linewidth=linewidths, height=0.72)

        lo = min(qs)
        hi = max(qs)
        span = max(hi - lo, 0.02)
        ax.set_xlim(max(0.0, lo - span * 0.25), hi + span * 0.35)

        y_labels = []
        for a, q in scored:
            prefix = "★ " if abs(q - best_q) < 1e-12 else ""
            y_labels.append(f"{prefix}{_action_label(a)} ({short(a)})")
        ax.set_yticks(y)
        ax.set_yticklabels(y_labels, fontsize=8.5)

        for bar, (_, q) in zip(bars, scored, strict=True):
            is_best = abs(q - best_q) < 1e-12
            ax.text(
                q + span * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{q:.4f}" + ("  ← argmax" if is_best else ""),
                va="center",
                ha="left",
                fontsize=8.3,
                fontweight="bold" if is_best else "normal",
                color="#1A202C",
            )

        ax.set_xlabel(label("Q(s, a) 기대 승점", "Q(s, a) Expected Points"), fontsize=9.5)
        ax.set_title(sit_title, fontsize=10.8, fontweight="bold", pad=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", linestyle=":", alpha=0.5)

    handles = [
        Patch(facecolor=STANCE_COLORS[st], edgecolor="#4A5568", label=stance_name(st))
        for st in (Stance.DEFENSIVE, Stance.BALANCED, Stance.ATTACKING)
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=3,
        frameon=False,
        fontsize=9.5,
    )
    suptitle = title or label(
        "특정 경기 상황의 행동별 Q값 비교 (5강 MDP p.76–77: Policy Extraction)",
        "Action Q-Values in Key Match Situations (Lec 5 MDP p.76-77: Policy Extraction)",
    )
    fig.suptitle(suptitle, fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.87))
    return fig


@dataclass(frozen=True)
class BaselineRow:
    key: str
    name: str
    exact_value: float
    mc_stats: MatchStats
    mc_se: float


def _reward_se(stats: MatchStats, scheme: RewardScheme) -> float:
    rw, rd, rl = (3.0, 1.0, 0.0) if scheme is RewardScheme.LEAGUE else (1.0, 0.5, 0.0)
    mean = stats.win_rate * rw + stats.draw_rate * rd + stats.loss_rate * rl
    var = (
        stats.win_rate * (rw - mean) ** 2
        + stats.draw_rate * (rd - mean) ** 2
        + stats.loss_rate * (rl - mean) ** 2
    )
    return math.sqrt(max(0.0, var) / max(1, stats.n_matches))


def compute_baseline_comparison(
    model: TransitionModel,
    policy: Policy,
    values: Values,
    scheme: RewardScheme,
    *,
    sub_cost: float = 0.02,
    n_matches: int = 10_000,
    seed: int = 0,
) -> list[BaselineRow]:
    """Evaluate MDP optimal policy and all hand-written baselines (exact + Monte Carlo)."""
    cached_model = (
        model if isinstance(model, CachedTransitionModel) else CachedTransitionModel(model)
    )
    s0 = initial_state()
    entries: list[tuple[str, str, float, Policy | object]] = [
        ("mdp", label("MDP 최적 정책", "MDP Optimal"), values[s0], policy)
    ]
    for key, fn in BASELINES.items():
        exact = evaluate_policy(cached_model, fn, scheme, sub_cost)[s0]
        name = label(BASELINE_KO[key], BASELINE_EN[key])
        entries.append((key, name, exact, fn))

    rows: list[BaselineRow] = []
    for key, name, exact, pol in entries:
        stats = evaluate_mc(
            cached_model,
            pol,  # type: ignore[arg-type]
            scheme,
            n_matches=n_matches,
            seed=seed,
            sub_cost=sub_cost,
        )
        rows.append(BaselineRow(key, name, exact, stats, _reward_se(stats, scheme)))
    return rows


def plot_baseline_comparison(
    rows: Sequence[BaselineRow],
    *,
    scheme: RewardScheme = RewardScheme.LEAGUE,
    title: str = "",
) -> Figure:
    """Two-panel baseline comparison: exact+MC expected points and W/D/L stacked bar."""
    configure_style()
    fig, (ax_val, ax_wdl) = plt.subplots(1, 2, figsize=(13.5, 4.8))

    names = [r.name for r in rows]
    y = np.arange(len(rows))
    exact_vals = [r.exact_value for r in rows]
    mc_vals = [r.mc_stats.expected_reward for r in rows]
    mc_ci = [1.96 * r.mc_se for r in rows]
    bar_colors = ["#2B6CB0" if r.key == "mdp" else "#A0AEC0" for r in rows]

    # Left panel: exact expected points + MC error bar
    bars = ax_val.barh(y, exact_vals, color=bar_colors, edgecolor="#2D3748", height=0.58)
    ax_val.errorbar(
        mc_vals,
        y,
        xerr=mc_ci,
        fmt="o",
        color="#C53030",
        ecolor="#C53030",
        elinewidth=1.6,
        capsize=4,
        markersize=5,
        label=label(
            f"몬테카를로 평균 ±95% CI ({rows[0].mc_stats.n_matches:,}경기)",
            f"MC mean ±95% CI ({rows[0].mc_stats.n_matches:,} matches)",
        ),
        zorder=5,
    )
    max_v = max(exact_vals)
    ax_val.set_xlim(0, max_v * 1.24)
    for bar, r in zip(bars, rows, strict=True):
        ax_val.text(
            r.exact_value + max_v * 0.03,
            bar.get_y() + bar.get_height() / 2,
            f"{r.exact_value:.3f}",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold" if r.key == "mdp" else "normal",
        )
    ax_val.set_yticks(y)
    ax_val.set_yticklabels(names, fontsize=9.5)
    ax_val.invert_yaxis()
    unit = (
        label("기대 승점 (정확 계산)", "Expected Points (Exact)")
        if scheme is RewardScheme.LEAGUE
        else label("기대 보상 (정확 계산)", "Expected Reward (Exact)")
    )
    ax_val.set_xlabel(unit, fontsize=9.5)
    ax_val.set_title(
        label("기대 승점: 정확 계산 vs 몬테카를로", "Expected Value: Exact vs Monte Carlo"),
        fontsize=10.8,
        fontweight="bold",
    )
    ax_val.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=8.8)
    ax_val.spines["top"].set_visible(False)
    ax_val.spines["right"].set_visible(False)
    ax_val.grid(axis="x", linestyle=":", alpha=0.5)

    # Right panel: Win / Draw / Loss 100% stacked bar
    wins = np.array([r.mc_stats.win_rate * 100 for r in rows])
    draws = np.array([r.mc_stats.draw_rate * 100 for r in rows])
    losses = np.array([r.mc_stats.loss_rate * 100 for r in rows])

    ax_wdl.barh(y, wins, color="#2B6CB0", height=0.58, label=label("승 (Win)", "Win"))
    ax_wdl.barh(y, draws, left=wins, color="#CBD5E0", height=0.58, label=label("무 (Draw)", "Draw"))
    ax_wdl.barh(
        y,
        losses,
        left=wins + draws,
        color="#C53030",
        height=0.58,
        label=label("패 (Loss)", "Loss"),
    )

    for idx in range(len(rows)):
        w, d, lo = wins[idx], draws[idx], losses[idx]
        if w >= 10:
            ax_wdl.text(
                w / 2,
                idx,
                f"{w:.1f}%",
                ha="center",
                va="center",
                color="white",
                fontsize=9,
                fontweight="bold",
            )
        if d >= 10:
            ax_wdl.text(
                w + d / 2,
                idx,
                f"{d:.1f}%",
                ha="center",
                va="center",
                color="#1A202C",
                fontsize=9,
                fontweight="bold",
            )
        if lo >= 10:
            ax_wdl.text(
                w + d + lo / 2,
                idx,
                f"{lo:.1f}%",
                ha="center",
                va="center",
                color="white",
                fontsize=9,
                fontweight="bold",
            )

    ax_wdl.set_yticks(y)
    ax_wdl.set_yticklabels(
        [
            label(f"(교체 {r.mc_stats.avg_subs:.1f}회)", f"({r.mc_stats.avg_subs:.1f} subs)")
            for r in rows
        ],
        fontsize=8.5,
    )
    ax_wdl.invert_yaxis()
    ax_wdl.set_xlim(0, 100)
    ax_wdl.set_xlabel(label("승 / 무 / 패 비율 (%)", "Win / Draw / Loss (%)"), fontsize=9.5)
    ax_wdl.set_title(
        label(
            f"승/무/패 비율 ({rows[0].mc_stats.n_matches:,}경기 시뮬레이션)",
            f"W/D/L Breakdown ({rows[0].mc_stats.n_matches:,} MC matches)",
        ),
        fontsize=10.8,
        fontweight="bold",
    )
    ax_wdl.legend(
        frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=9
    )
    ax_wdl.spines["top"].set_visible(False)
    ax_wdl.spines["right"].set_visible(False)

    suptitle = title or label(
        "MDP 최적 정책 vs 사람 규칙 베이스라인 비교 (5강 MDP p.74–75: Fixed Policy Evaluation)",
        "MDP Optimal Policy vs Human Baselines (Lec 5 MDP p.74-75: Policy Evaluation)",
    )
    fig.suptitle(suptitle, fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 0.93))
    return fig


def generate_interim_figures(
    *,
    sub_cost: float = 0.02,
    n_matches: int = 10_000,
    seed: int = 0,
    out_dir: Path | None = None,
) -> list[Path]:
    """Generate all interim report figures and save them as PNGs."""
    raw_model = ToyTransitionModel()
    model = CachedTransitionModel(raw_model)
    v_league, pi_league = solve(model, RewardScheme.LEAGUE, sub_cost=sub_cost)
    _, pi_knockout = solve(model, RewardScheme.KNOCKOUT, sub_cost=sub_cost)

    paths: list[Path] = []
    paths.append(save(plot_mdp_diagram(), "mdp_diagram", out_dir=out_dir, close=True))
    paths.append(
        save(
            plot_toy_stance_rates(raw_model.params),
            "toy_stance_rates",
            out_dir=out_dir,
            close=True,
        )
    )

    snaps = backward_snapshots(model, RewardScheme.LEAGUE, sub_cost=sub_cost)
    paths.append(
        save(
            plot_value_iteration_progress(snaps),
            "value_iteration_progress",
            out_dir=out_dir,
            close=True,
        )
    )
    paths.append(
        save(
            plot_values(
                v_league,
                title=label(
                    f"리그전 상태 가치 V*(t, 점수차) (sub_cost={sub_cost}) — 5강 MDP p.47–49",
                    f"League State Value V*(t, score diff) (sub_cost={sub_cost}) "
                    "— Lec 5 MDP p.47-49",
                ),
                vmin=0.0,
                vmax=3.0,
            ),
            "values_league",
            out_dir=out_dir,
            close=True,
        )
    )
    paths.append(
        save(
            plot_policy_comparison(
                {
                    label("리그전 (승 3 / 무 1 / 패 0)", "League (3 / 1 / 0)"): pi_league,
                    label("토너먼트 (승 1 / 무 0.5 / 패 0)", "Knockout (1 / 0.5 / 0)"): pi_knockout,
                },
                title=label(
                    f"리그전 vs 토너먼트 최적 정책 비교 (sub_cost={sub_cost}) — 5강 MDP p.31–32",
                    f"League vs Knockout Optimal Policy (sub_cost={sub_cost}) — Lec 5 MDP p.31-32",
                ),
            ),
            "policy_compare",
            out_dir=out_dir,
            close=True,
        )
    )
    paths.append(
        save(
            plot_q_values(model, v_league, sub_cost=sub_cost),
            "q_values_examples",
            out_dir=out_dir,
            close=True,
        )
    )

    rows = compute_baseline_comparison(
        model,
        pi_league,
        v_league,
        RewardScheme.LEAGUE,
        sub_cost=sub_cost,
        n_matches=n_matches,
        seed=seed,
    )
    paths.append(
        save(
            plot_baseline_comparison(rows, scheme=RewardScheme.LEAGUE),
            "baseline_comparison",
            out_dir=out_dir,
            close=True,
        )
    )
    return paths


def generate_all_figures(
    *,
    sub_cost: float = 0.02,
    n_matches: int = 10_000,
    seed: int = 0,
    out_dir: Path | None = None,
) -> list[Path]:
    """Regenerate every presentation PNG cleanly across all viz modules without overlap."""
    from soccer_coach.viz.causal_graph import generate_causal_figures
    from soccer_coach.viz.data_model import generate_data_model_figures
    from soccer_coach.viz.learning import generate_learning_figures
    from soccer_coach.viz.policy_heatmap import generate_policy_figures
    from soccer_coach.viz.robustness import generate_robustness_figures

    seen: dict[Path, Path] = {}
    for batch in (
        generate_policy_figures(sub_cost=sub_cost, out_dir=out_dir),
        generate_interim_figures(
            sub_cost=sub_cost, n_matches=n_matches, seed=seed, out_dir=out_dir
        ),
        generate_data_model_figures(sub_cost=sub_cost, out_dir=out_dir),
        generate_robustness_figures(out_dir=out_dir),
        generate_causal_figures(out_dir=out_dir),
        generate_learning_figures(sub_cost=sub_cost, out_dir=out_dir),
    ):
        for p in batch:
            seen[p] = p
    return list(seen.values())


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate report figures for AI Soccer Coach.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--interim",
        action="store_true",
        help="Generate interim report figures (default when no mode flag is passed).",
    )
    group.add_argument(
        "--all",
        action="store_true",
        help="Regenerate every presentation figure across all viz modules.",
    )
    parser.add_argument("--sub-cost", type=float, default=0.02, help="Substitution cost.")
    parser.add_argument("--n-matches", type=int, default=10_000, help="MC matches for baselines.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for MC simulation.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for PNGs.")
    args = parser.parse_args(argv)

    if args.all:
        paths = generate_all_figures(
            sub_cost=args.sub_cost,
            n_matches=args.n_matches,
            seed=args.seed,
            out_dir=args.out_dir,
        )
    else:
        paths = generate_interim_figures(
            sub_cost=args.sub_cost,
            n_matches=args.n_matches,
            seed=args.seed,
            out_dir=args.out_dir,
        )
    for p in paths:
        print(f"saved: {p}")


if __name__ == "__main__":
    main()
