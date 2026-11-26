"""Policy and value heatmaps: x = match minute (0..85), y = score diff (-2..+2).

Owner: antigravity.
Lecture concept: 5. MDP (p.27-32, p.47-49) — Grid World optimal policy & value function V*(s).
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import (
    N_STEPS,
    SCORE_DIFF_MAX,
    SCORE_DIFF_MIN,
    STEP_MINUTES,
    Fatigue,
    Policy,
    Stance,
    State,
    SubType,
    Values,
)
from soccer_coach.mdp.toy_model import ToyTransitionModel
from soccer_coach.sim.demo import typical_fatigue
from soccer_coach.solver.value_iteration import solve
from soccer_coach.viz.style import (
    STANCE_COLORS,
    STANCE_SHORT,
    STANCE_TEXT_COLORS,
    SUB_SYMBOLS,
    CachedTransitionModel,
    configure_style,
    fixed_vars_caption,
    label,
    save,
    stance_name,
    sub_legend_text,
)

SCORE_DIFFS: tuple[int, ...] = tuple(range(SCORE_DIFF_MIN, SCORE_DIFF_MAX + 1))
MINUTES: tuple[int, ...] = tuple(t * STEP_MINUTES for t in range(N_STEPS))
_STANCE_CMAP = ListedColormap(
    [
        STANCE_COLORS[Stance.DEFENSIVE],
        STANCE_COLORS[Stance.BALANCED],
        STANCE_COLORS[Stance.ATTACKING],
    ]
)
_STANCE_NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], _STANCE_CMAP.N)


def _resolve_fatigue(fatigue: Fatigue | str, t: int) -> Fatigue:
    if fatigue == "typical":
        return typical_fatigue(t)
    if isinstance(fatigue, Fatigue):
        return fatigue
    return Fatigue[fatigue.upper()]


def _state_at(
    t: int, score_diff: int, subs_left: int, man_adv: int, fatigue: Fatigue | str
) -> State:
    return State(
        t=t,
        score_diff=score_diff,
        subs_left=subs_left,
        man_adv=man_adv,
        fatigue=_resolve_fatigue(fatigue, t),
    )


def policy_grid(
    policy: Policy,
    *,
    subs_left: int = 3,
    man_adv: int = 0,
    fatigue: Fatigue | str = "typical",
) -> np.ndarray:
    """Return a (5, 18) integer array of Stance values; row 0 is score_diff=-2, col t is step t."""
    grid = np.empty((len(SCORE_DIFFS), N_STEPS), dtype=int)
    for r, d in enumerate(SCORE_DIFFS):
        for t in range(N_STEPS):
            s = _state_at(t, d, subs_left, man_adv, fatigue)
            grid[r, t] = int(policy[s].stance)
    return grid


def sub_grid(
    policy: Policy,
    *,
    subs_left: int = 3,
    man_adv: int = 0,
    fatigue: Fatigue | str = "typical",
) -> np.ndarray:
    """Return a (5, 18) integer array of SubType values matching `policy_grid` orientation."""
    grid = np.empty((len(SCORE_DIFFS), N_STEPS), dtype=int)
    for r, d in enumerate(SCORE_DIFFS):
        for t in range(N_STEPS):
            s = _state_at(t, d, subs_left, man_adv, fatigue)
            grid[r, t] = int(policy[s].sub)
    return grid


def cell_labels(
    policy: Policy,
    *,
    subs_left: int = 3,
    man_adv: int = 0,
    fatigue: Fatigue | str = "typical",
) -> np.ndarray:
    """Return a (5, 18) string array of cell annotations (stance letter + substitution symbol)."""
    stances = policy_grid(policy, subs_left=subs_left, man_adv=man_adv, fatigue=fatigue)
    subs = sub_grid(policy, subs_left=subs_left, man_adv=man_adv, fatigue=fatigue)
    labels = np.empty(stances.shape, dtype=object)
    for r in range(stances.shape[0]):
        for c in range(stances.shape[1]):
            st = Stance(int(stances[r, c]))
            sb = SubType(int(subs[r, c]))
            labels[r, c] = f"{STANCE_SHORT[st]}{SUB_SYMBOLS[sb]}"
    return labels


def value_grid(
    values: Values,
    *,
    subs_left: int = 3,
    man_adv: int = 0,
    fatigue: Fatigue | str = "typical",
) -> np.ndarray:
    """Return a (5, 18) float array of state values V(s); row 0 is score_diff=-2."""
    grid = np.full((len(SCORE_DIFFS), N_STEPS), np.nan, dtype=float)
    for r, d in enumerate(SCORE_DIFFS):
        for t in range(N_STEPS):
            s = _state_at(t, d, subs_left, man_adv, fatigue)
            if s in values:
                grid[r, t] = float(values[s])
    return grid


def _style_heatmap_axes(ax: Axes, *, show_ylabel: bool = True) -> None:
    ax.set_xticks(range(N_STEPS))
    ax.set_xticklabels([str(m) for m in MINUTES], fontsize=8.5)
    ax.set_yticks(range(len(SCORE_DIFFS)))
    ax.set_yticklabels([f"{d:+d}" if d != 0 else "0" for d in SCORE_DIFFS], fontsize=9.5)
    ax.set_xlim(-0.5, N_STEPS - 0.5)
    ax.set_ylim(-0.5, len(SCORE_DIFFS) - 0.5)
    ax.set_xticks(np.arange(-0.5, N_STEPS, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(SCORE_DIFFS), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_xlabel(label("경기 시간 (분)", "Match Time (min)"), fontsize=10)
    if show_ylabel:
        ax.set_ylabel(
            label(
                "점수차 (−2 = 2골 이상 지고 있음)",
                "Score Diff (-2 = trailing by 2+)",
            ),
            fontsize=10,
        )


def _draw_policy_on_ax(
    ax: Axes,
    policy: Policy,
    *,
    subs_left: int,
    man_adv: int,
    fatigue: Fatigue | str,
    title: str,
    show_ylabel: bool = True,
    fontsize: float = 8.5,
) -> None:
    stances = policy_grid(policy, subs_left=subs_left, man_adv=man_adv, fatigue=fatigue)
    texts = cell_labels(policy, subs_left=subs_left, man_adv=man_adv, fatigue=fatigue)

    ax.imshow(stances, cmap=_STANCE_CMAP, norm=_STANCE_NORM, origin="lower", aspect="auto")
    for r in range(stances.shape[0]):
        for c in range(stances.shape[1]):
            st = Stance(int(stances[r, c]))
            ax.text(
                c,
                r,
                str(texts[r, c]),
                ha="center",
                va="center",
                color=STANCE_TEXT_COLORS[st],
                fontsize=fontsize,
                fontweight="bold",
            )
    _style_heatmap_axes(ax, show_ylabel=show_ylabel)
    if title:
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)


def _stance_legend_handles() -> list[Patch]:
    return [
        Patch(
            facecolor=STANCE_COLORS[st],
            edgecolor="#4A5568",
            linewidth=0.7,
            label=stance_name(st),
        )
        for st in (Stance.DEFENSIVE, Stance.BALANCED, Stance.ATTACKING)
    ]


def plot_policy(
    policy: Policy,
    *,
    subs_left: int = 3,
    man_adv: int = 0,
    fatigue: Fatigue | str = "typical",
    title: str = "",
) -> Figure:
    """Plot optimal policy heatmap over (time, score_diff) with stance color & sub symbol."""
    configure_style()
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    resolved_title = title or label(
        "MDP 최적 정책 히트맵 (5강 MDP: Grid World 최적 정책)",
        "MDP Optimal Policy Heatmap (Lec 5 MDP: Grid World Optimal Policy)",
    )
    _draw_policy_on_ax(
        ax,
        policy,
        subs_left=subs_left,
        man_adv=man_adv,
        fatigue=fatigue,
        title=resolved_title,
        show_ylabel=True,
    )

    fig.legend(
        handles=_stance_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=3,
        frameon=False,
        fontsize=9.5,
    )
    caption = f"{fixed_vars_caption(subs_left, man_adv, fatigue)}  |  {sub_legend_text()}"
    fig.text(0.5, 0.01, caption, ha="center", va="bottom", fontsize=8.8, color="#4A5568")
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.91))
    return fig


def plot_values(
    values: Values,
    *,
    subs_left: int = 3,
    man_adv: int = 0,
    fatigue: Fatigue | str = "typical",
    title: str = "",
    vmin: float | None = None,
    vmax: float | None = None,
    cbar_label: str = "",
) -> Figure:
    """Plot optimal state-value heatmap V*(t, score_diff) with numeric annotations."""
    configure_style()
    grid = value_grid(values, subs_left=subs_left, man_adv=man_adv, fatigue=fatigue)
    finite = grid[np.isfinite(grid)]
    lo = float(np.min(finite)) if vmin is None and finite.size else (vmin or 0.0)
    hi = float(np.max(finite)) if vmax is None and finite.size else (vmax or 1.0)

    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    cmap = plt.get_cmap("YlGnBu").with_extremes(bad="#EDF2F7")
    im = ax.imshow(grid, cmap=cmap, vmin=lo, vmax=hi, origin="lower", aspect="auto")

    mid = 0.5 * (lo + hi)
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            val = grid[r, c]
            if np.isfinite(val):
                color = "#FFFFFF" if val >= mid else "#1A202C"
                ax.text(
                    c,
                    r,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=7.8,
                    fontweight="bold",
                )

    _style_heatmap_axes(ax, show_ylabel=True)
    resolved_title = title or label(
        "MDP 상태 가치 히트맵 V*(t, 점수차) (5강 MDP: Value Iteration)",
        "MDP State Value Heatmap V*(t, score diff) (Lec 5 MDP: Value Iteration)",
    )
    ax.set_title(resolved_title, fontsize=11.5, fontweight="bold", pad=10)

    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.03)
    cbar.set_label(
        cbar_label or label("기대 승점 V*(s)", "Expected Value V*(s)"),
        fontsize=9.5,
    )

    caption = fixed_vars_caption(subs_left, man_adv, fatigue)
    fig.text(0.5, 0.01, caption, ha="center", va="bottom", fontsize=8.8, color="#4A5568")
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.98))
    return fig


def plot_policy_comparison(
    policies: Mapping[str, Policy],
    *,
    subs_left: int = 3,
    man_adv: int = 0,
    fatigue: Fatigue | str = "typical",
    title: str = "",
) -> Figure:
    """Plot multiple policies side by side (e.g. LEAGUE vs KNOCKOUT)."""
    if not policies:
        raise ValueError("policies must be a non-empty mapping")
    configure_style()
    items = list(policies.items())
    n = len(items)
    fig, axes = plt.subplots(1, n, figsize=(7.6 * n, 4.9), sharey=True)
    axes_list: list[Axes] = [axes] if n == 1 else list(axes)

    for idx, (ax, (name, pol)) in enumerate(zip(axes_list, items, strict=True)):
        _draw_policy_on_ax(
            ax,
            pol,
            subs_left=subs_left,
            man_adv=man_adv,
            fatigue=fatigue,
            title=name,
            show_ylabel=(idx == 0),
            fontsize=7.5 if n >= 2 else 8.5,
        )

    suptitle = title or label(
        "보상 체계별 최적 정책 비교 (5강 MDP: 보상에 따른 정책 변화)",
        "Optimal Policy Comparison by Reward Scheme (Lec 5 MDP: Reward Sensitivity)",
    )
    fig.suptitle(suptitle, fontsize=12.5, fontweight="bold", y=0.99)
    fig.legend(
        handles=_stance_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=3,
        frameon=False,
        fontsize=9.5,
    )
    caption = f"{fixed_vars_caption(subs_left, man_adv, fatigue)}  |  {sub_legend_text()}"
    fig.text(0.5, 0.01, caption, ha="center", va="bottom", fontsize=8.8, color="#4A5568")
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.85))
    return fig


def generate_policy_figures(
    *,
    sub_cost: float = 0.02,
    out_dir: Path | None = None,
) -> list[Path]:
    """Solve toy model for LEAGUE & KNOCKOUT and export the 4 standard heatmap PNGs."""
    model = CachedTransitionModel(ToyTransitionModel())
    v_league, pi_league = solve(model, RewardScheme.LEAGUE, sub_cost=sub_cost)
    _, pi_knockout = solve(model, RewardScheme.KNOCKOUT, sub_cost=sub_cost)

    outputs: list[Path] = []
    fig1 = plot_policy(
        pi_league,
        title=label(
            f"리그전(3/1/0) 최적 정책 히트맵 (sub_cost={sub_cost}) — 5강 MDP p.27–32",
            f"League (3/1/0) Optimal Policy Heatmap (sub_cost={sub_cost}) — Lec 5 MDP p.27-32",
        ),
    )
    outputs.append(save(fig1, "policy_league", out_dir=out_dir, close=True))

    fig2 = plot_policy(
        pi_knockout,
        title=label(
            f"토너먼트(1/0.5/0) 최적 정책 히트맵 (sub_cost={sub_cost}) — 5강 MDP p.27–32",
            f"Knockout (1/0.5/0) Optimal Policy Heatmap (sub_cost={sub_cost}) — Lec 5 MDP p.27-32",
        ),
    )
    outputs.append(save(fig2, "policy_knockout", out_dir=out_dir, close=True))

    fig3 = plot_policy_comparison(
        {
            label("리그전 (승 3 / 무 1 / 패 0)", "League (3 / 1 / 0)"): pi_league,
            label("토너먼트 (승 1 / 무 0.5 / 패 0)", "Knockout (1 / 0.5 / 0)"): pi_knockout,
        },
        title=label(
            f"리그전 vs 토너먼트 최적 정책 비교 (sub_cost={sub_cost}) — 5강 MDP p.31–32",
            f"League vs Knockout Optimal Policy (sub_cost={sub_cost}) — Lec 5 MDP p.31-32",
        ),
    )
    outputs.append(save(fig3, "policy_compare", out_dir=out_dir, close=True))

    fig4 = plot_values(
        v_league,
        title=label(
            f"리그전 상태 가치 V*(t, 점수차) (sub_cost={sub_cost}) — 5강 MDP p.47–49",
            f"League State Value V*(t, score diff) (sub_cost={sub_cost}) — Lec 5 MDP p.47-49",
        ),
        vmin=0.0,
        vmax=3.0,
    )
    outputs.append(save(fig4, "values_league", out_dir=out_dir, close=True))

    return outputs


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate MDP policy and value heatmap figures.")
    parser.add_argument("--sub-cost", type=float, default=0.02, help="Substitution living cost.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for PNGs.")
    args = parser.parse_args(argv)
    paths = generate_policy_figures(sub_cost=args.sub_cost, out_dir=args.out_dir)
    for p in paths:
        print(f"saved: {p}")


if __name__ == "__main__":
    main()
