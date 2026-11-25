"""MDP structure diagram (Decision Network) using matplotlib patches and arrows.

Owner: antigravity.
Lecture concept: 5. MDP (p.12-13) — Decision Network (State, Action, Transition, Utility/Reward).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from soccer_coach.viz.style import configure_style, label


def _draw_box(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    header: str,
    body: str,
    facecolor: str,
    edgecolor: str,
    header_bg: str,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.025",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.8,
        zorder=2,
    )
    ax.add_patch(box)

    header_h = 0.13
    header_box = FancyBboxPatch(
        (x, y + h - header_h),
        w,
        header_h,
        boxstyle="round,pad=0.02,rounding_size=0.025",
        facecolor=header_bg,
        edgecolor=edgecolor,
        linewidth=1.4,
        zorder=3,
    )
    ax.add_patch(header_box)

    ax.text(
        x + w / 2,
        y + h - header_h / 2,
        header,
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="white",
        zorder=4,
    )
    ax.text(
        x + w / 2,
        y + (h - header_h) / 2,
        body,
        ha="center",
        va="center",
        fontsize=8.8,
        color="#1A202C",
        linespacing=1.45,
        zorder=4,
    )


def _draw_arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    text: str = "",
    rad: float = 0.0,
    color: str = "#2D3748",
    text_offset: tuple[float, float] = (0.0, 0.03),
) -> None:
    arrow = FancyArrowPatch(
        start,
        end,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=8,head_width=5",
        linewidth=1.8,
        color=color,
        zorder=5,
    )
    ax.add_patch(arrow)
    if text:
        mx = 0.5 * (start[0] + end[0]) + text_offset[0]
        my = 0.5 * (start[1] + end[1]) + text_offset[1]
        ax.text(
            mx,
            my,
            text,
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=color,
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none"},
            zorder=6,
        )


def plot_mdp_diagram(title: str = "") -> Figure:
    """Draw the AI Soccer Coach MDP decision network: State -> Action -> Transition -> Reward."""
    configure_style()
    fig, ax = plt.subplots(figsize=(13.5, 5.4))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    resolved_title = title or label(
        "AI 축구 코치 MDP 구조도 (5강 MDP p.12–13: Decision Network)",
        "AI Soccer Coach MDP Structure (Lec 5 MDP p.12-13: Decision Network)",
    )
    ax.text(0.5, 0.95, resolved_title, ha="center", va="center", fontsize=13, fontweight="bold")

    y0, h = 0.30, 0.50
    w = 0.182
    xs = [0.030, 0.282, 0.534, 0.786]

    _draw_box(
        ax,
        xs[0],
        y0,
        w,
        h,
        header=label("상태 State (s_t)", "State (s_t)"),
        body=label(
            "• 시간 t ∈ {0..18} (5분)\n"
            "• 점수차 d ∈ {-2..+2}\n"
            "• 남은 교체 k ∈ {0..5}\n"
            "• 수적 우위 m ∈ {-1, 0, +1}\n"
            "• 체력 f ∈ {낮음, 중간, 높음}",
            "• Time t ∈ {0..18} (5 min)\n"
            "• Score diff d ∈ {-2..+2}\n"
            "• Subs left k ∈ {0..5}\n"
            "• Man adv m ∈ {-1, 0, +1}\n"
            "• Fatigue f ∈ {Low, Mid, High}",
        ),
        facecolor="#EBF8FF",
        edgecolor="#2B6CB0",
        header_bg="#2B6CB0",
    )

    _draw_box(
        ax,
        xs[1],
        y0,
        w,
        h,
        header=label("행동 Action (a_t)", "Action (a_t)"),
        body=label(
            "전술 Stance (3)\n"
            "• 수비 / 균형 / 공격\n\n"
            "교체 SubType (4)\n"
            "• 없음 / 동일(↔)\n"
            "• 공격수(▲) / 수비수(▼)\n"
            "→ 최대 12개 결정",
            "Stance (3)\n"
            "• Defensive / Balanced / Attacking\n\n"
            "Substitution (4)\n"
            "• None / Like-for-like (↔)\n"
            "• Attacking (▲) / Defensive (▼)\n"
            "→ up to 12 legal actions",
        ),
        facecolor="#FFF5F5",
        edgecolor="#C53030",
        header_bg="#C53030",
    )

    _draw_box(
        ax,
        xs[2],
        y0,
        w,
        h,
        header=label("전이 T(s, a, s')", "Transition T(s, a, s')"),
        body=label(
            "5분 뒤 확률적 결과\n"
            "• 우리 득점: 1 - exp(-λ_us)\n"
            "• 상대 득점: 1 - exp(-λ_them)\n"
            "• 퇴장 (확률 p_red)\n"
            "• 체력 상승 (교체 시 회복)\n"
            "• 남은 교체 k' = k - 1",
            "Next 5-min stochastic outcomes\n"
            "• Goal us: 1 - exp(-λ_us)\n"
            "• Goal them: 1 - exp(-λ_them)\n"
            "• Red card (prob p_red)\n"
            "• Fatigue rise (sub lowers)\n"
            "• Subs left k' = k - 1",
        ),
        facecolor="#F0FFF4",
        edgecolor="#2F855A",
        header_bg="#2F855A",
    )

    _draw_box(
        ax,
        xs[3],
        y0,
        w,
        h,
        header=label("보상 Reward R(s, a)", "Reward R(s, a)"),
        body=label(
            "종료 보상 (t = 18, 90분)\n"
            "• 리그전: 승 3 / 무 1 / 패 0\n"
            "• 토너먼트: 승 1 / 무 0.5 / 패 0\n\n"
            "진행 보상 (Living Reward)\n"
            "• 교체 1회당 -sub_cost (-0.02)",
            "Terminal reward (t = 18, 90')\n"
            "• League: W 3 / D 1 / L 0\n"
            "• Knockout: W 1 / D 0.5 / L 0\n\n"
            "Living reward\n"
            "• Per substitution: -sub_cost",
        ),
        facecolor="#FFFFF0",
        edgecolor="#B7791F",
        header_bg="#B7791F",
    )

    mid_y = y0 + h * 0.45
    _draw_arrow(
        ax,
        (xs[0] + w + 0.022, mid_y),
        (xs[1] - 0.022, mid_y),
        text=label("정책 π(s)", "π(s)"),
        text_offset=(0.0, 0.05),
    )
    _draw_arrow(
        ax,
        (xs[1] + w + 0.022, mid_y),
        (xs[2] - 0.022, mid_y),
        text=label("적용", "apply"),
        text_offset=(0.0, 0.05),
    )
    _draw_arrow(
        ax,
        (xs[2] + w + 0.022, mid_y),
        (xs[3] - 0.022, mid_y),
        text=label("효용", "utility"),
        text_offset=(0.0, 0.05),
    )

    # Feedback arrow from Transition back to State (next step t+1)
    _draw_arrow(
        ax,
        (xs[2] + w / 2, y0 - 0.02),
        (xs[0] + w / 2, y0 - 0.02),
        text=label(
            "다음 5분 상태 s_{t+1} (t = 18이면 경기 종료)",
            "Next 5-min state s_{t+1} (terminal at t = 18)",
        ),
        rad=-0.20,
        color="#2B6CB0",
        text_offset=(0.0, -0.115),
    )

    formula = label(
        "유한 horizon Value Iteration (γ = 1):   "
        "V*(s_t) = max_a [ R(a) + Σ_{s'} T(s_t, a, s') V*(s') ]",
        "Finite-horizon Value Iteration (γ = 1):   "
        "V*(s_t) = max_a [ R(a) + Σ_{s'} T(s_t, a, s') V*(s') ]",
    )
    ax.text(
        0.5,
        0.04,
        formula,
        ha="center",
        va="center",
        fontsize=9.5,
        color="#2D3748",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#EDF2F7", "edgecolor": "#CBD5E0"},
    )
    fig.tight_layout()
    return fig
