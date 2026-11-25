"""Learning curves and coach comparison figures for final presentation (Stage 3).

Owner: antigravity.
Usage:
    python -m soccer_coach.viz.learning --compute   # run training/eval, save CSVs + PNGs
    python -m soccer_coach.viz.learning             # plot PNGs from existing CSVs (fast)

All plot_* functions are pure functions taking loaded table rows and returning matplotlib Figures.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import Action, Stance, State, initial_state
from soccer_coach.mdp.toy_model import ToyTransitionModel
from soccer_coach.sim.baselines import BASELINES, chase_or_protect
from soccer_coach.sim.benchmark import Benchmark, policy_index_of
from soccer_coach.sim.demo import short
from soccer_coach.sim.opponents import random_opponent
from soccer_coach.sim.simulate import evaluate_mc, simulate_match
from soccer_coach.solver.dqn import ACTION_INDEX, ACTIONS, TrainConfig, train_dqn
from soccer_coach.solver.learned_model import (
    ModelBasedConfig,
    greedy_index,
    kickoff_value,
    plan_tensor,
    toy_probs,
    train_model_based,
)
from soccer_coach.solver.online import REFERENCE_STATES, OnlineCoach
from soccer_coach.solver.value_iteration import evaluate_policy, solve
from soccer_coach.viz.policy_heatmap import plot_policy_comparison
from soccer_coach.viz.style import DATA_DIR, configure_style, label, save

Row = dict[str, str]
CHOICE_REF_LABELS: tuple[str, ...] = ("60' 0:1 교체3", "75' 1:0 교체2")
SUB_COSTS: tuple[float, ...] = (0.0, 0.01, 0.02, 0.05, 0.10)


def write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def read_csv(path: Path) -> list[Row]:
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _true_outcome_probs(
    model: ToyTransitionModel, state: State, action: Action
) -> tuple[float, float]:
    lam_us, lam_them = model.goal_rates(state, action)
    p_us = 1.0 - math.exp(-lam_us)
    p_them = 1.0 - math.exp(-lam_them)
    return p_us * (1.0 - p_them), (1.0 - p_us) * p_them


# ---------------------------------------------------------------------------
# Compute pipeline (slow: saves CSVs to docs/presentation/data/)
# ---------------------------------------------------------------------------


def compute_all_data(
    *,
    data_dir: Path | None = None,
    sub_cost: float = 0.02,
    online_matches: int = 400,
    eval_every: int = 20,
    mb_rounds: int = 8,
    mb_matches_per_round: int = 2500,
    mb_fit_steps: int = 4000,
    dqn_episodes: int = 20_000,
    dqn_eval_every: int = 2_500,
    sub_cost_mc_matches: int = 5_000,
    seed: int = 0,
) -> dict[str, Path]:
    """Compute all learning curves & coach evaluations and persist them as CSV files."""
    out_dir = data_dir if data_dir is not None else DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    scheme = RewardScheme.LEAGUE
    env = ToyTransitionModel()
    s0 = initial_state()
    opt_values, optimal = solve(env, scheme, sub_cost=sub_cost)
    opt_val = opt_values[s0]
    best_baseline_val = max(
        evaluate_policy(env, fn, scheme, sub_cost=sub_cost)[s0] for fn in BASELINES.values()
    )

    saved: dict[str, Path] = {}

    # 1. Model-based vs DQN learning curve
    t0 = time.perf_counter()
    print("[1/5] Training model-based & DQN coaches...")
    mb_res = train_model_based(
        env,
        scheme,
        ModelBasedConfig(
            rounds=mb_rounds,
            matches_per_round=mb_matches_per_round,
            fit_steps=mb_fit_steps,
            sub_cost=sub_cost,
            seed=seed,
        ),
        optimal=optimal,
    )
    dqn_res = train_dqn(
        env,
        scheme,
        TrainConfig(
            episodes=dqn_episodes,
            eval_every=dqn_eval_every,
            sub_cost=sub_cost,
            seed=seed,
        ),
        optimal=optimal,
    )
    mv_rows: list[dict[str, object]] = []
    for method_name, curve in (("model_based", mb_res.curve), ("dqn", dqn_res.curve)):
        for pt in curve:
            mv_rows.append(
                {
                    "method": method_name,
                    "episodes": pt.episodes,
                    "value": f"{pt.value:.6f}",
                    "agreement": f"{pt.agreement:.6f}",
                    "loss": f"{pt.loss:.6f}",
                    "epsilon": f"{pt.epsilon:.4f}",
                }
            )
    saved["model_vs_dqn"] = write_csv(
        out_dir / "model_vs_dqn.csv",
        ["method", "episodes", "value", "agreement", "loss", "epsilon"],
        mv_rows,
    )
    print(f"    done in {time.perf_counter() - t0:.1f}s")

    # 2, 3, 4, 5. OnlineCoach (random opponents vs same-seed overfitting + beliefs + choices)
    t0 = time.perf_counter()
    print(f"[2/5] Running OnlineCoach ({online_matches} matches, random vs same-seed)...")
    bench = Benchmark(scheme, sub_cost=sub_cost, n=40, seed=2024)
    oracle_val = bench.oracle()
    nominal_val = bench.nominal()
    fixed_rule_idx = policy_index_of(chase_or_protect)
    fixed_rule_val = bench.value(fixed_rule_idx)

    rand_coach = OnlineCoach(scheme=scheme, sub_cost=sub_cost)
    same_coach = OnlineCoach(scheme=scheme, sub_cost=sub_cost)
    untrained_val = bench.value(rand_coach.policy_index())

    fixed_opp = random_opponent(random.Random(7))
    fixed_opp_model = ToyTransitionModel(fixed_opp.params())
    fixed_opp_probs = toy_probs(fixed_opp_model)

    opp_rng = random.Random(seed + 101)
    belief_stages = sorted({0, 10, min(100, online_matches), online_matches})
    belief_stage_set = set(belief_stages)
    choice_steps = sorted({0, 10, *range(0, online_matches + 1, eval_every), online_matches})
    choice_step_set = set(choice_steps)

    online_rows: list[dict[str, object]] = []
    overfit_rows: list[dict[str, object]] = []
    belief_rows: list[dict[str, object]] = []
    choice_rows: list[dict[str, object]] = []

    def _record_belief(m: int) -> None:
        for state_lbl, st in REFERENCE_STATES:
            best_a = rand_coach.choices(st)[0].action
            p_sc, p_co = rand_coach.outcome_probs(st, best_a)
            true_sc, true_co = _true_outcome_probs(env, st, optimal[st])
            belief_rows.append(
                {
                    "state_label": state_lbl,
                    "stage": m,
                    "p_score": f"{p_sc:.6f}",
                    "p_concede": f"{p_co:.6f}",
                    "true_p_score": f"{true_sc:.6f}",
                    "true_p_concede": f"{true_co:.6f}",
                }
            )

    def _record_choices(m: int) -> None:
        for state_lbl, st in REFERENCE_STATES:
            if state_lbl not in CHOICE_REF_LABELS:
                continue
            prob_by_action = {c.action: c.probability for c in rand_coach.choices(st)}
            for a in ACTIONS:
                choice_rows.append(
                    {
                        "state_label": state_lbl,
                        "matches": m,
                        "action_idx": ACTION_INDEX[a],
                        "action_short": short(a),
                        "stance": int(a.stance),
                        "probability": f"{prob_by_action.get(a, 0.0):.6f}",
                    }
                )

    def _record_eval(m: int) -> None:
        r_val = bench.value(rand_coach.policy_index())
        s_idx = same_coach.policy_index()
        s_val = bench.value(s_idx)
        s_train = kickoff_value(plan_tensor(fixed_opp_probs, scheme, sub_cost, s_idx), s_idx)
        online_rows.append(
            {
                "matches": m,
                "heldout_value": f"{r_val:.6f}",
                "epsilon": f"{rand_coach.epsilon:.4f}",
            }
        )
        overfit_rows.append(
            {
                "matches": m,
                "random_heldout": f"{r_val:.6f}",
                "same_heldout": f"{s_val:.6f}",
                "same_train_opp": f"{s_train:.6f}",
            }
        )

    _record_eval(0)
    _record_belief(0)
    _record_choices(0)

    for m in range(1, online_matches + 1):
        opp = random_opponent(opp_rng)
        rand_coach.start_match(seed + m)
        traj_r = simulate_match(
            ToyTransitionModel(opp.params()), rand_coach.act, random.Random(seed + m)
        )
        rand_coach.learn(traj_r)

        same_coach.start_match(7)
        traj_s = simulate_match(fixed_opp_model, same_coach.act, random.Random(7))
        same_coach.learn(traj_s)

        if m % eval_every == 0 or m == online_matches:
            _record_eval(m)
        if m in belief_stage_set:
            _record_belief(m)
        if m in choice_step_set:
            _record_choices(m)

    saved["online_learning"] = write_csv(
        out_dir / "online_learning.csv",
        ["matches", "heldout_value", "epsilon"],
        online_rows,
    )
    saved["overfitting"] = write_csv(
        out_dir / "overfitting.csv",
        ["matches", "random_heldout", "same_heldout", "same_train_opp"],
        overfit_rows,
    )
    saved["belief_probs"] = write_csv(
        out_dir / "belief_probs.csv",
        ["state_label", "stage", "p_score", "p_concede", "true_p_score", "true_p_concede"],
        belief_rows,
    )
    saved["choice_probs"] = write_csv(
        out_dir / "choice_probs.csv",
        ["state_label", "matches", "action_idx", "action_short", "stance", "probability"],
        choice_rows,
    )
    print(f"    done in {time.perf_counter() - t0:.1f}s")

    # 6. Per-opponent 40-team gap breakdown
    t0 = time.perf_counter()
    print("[3/5] Evaluating 40 benchmark opponents...")
    nominal_idx = greedy_index(plan_tensor(toy_probs(env), scheme, sub_cost))
    online_idx = rand_coach.policy_index()
    opp_rows: list[dict[str, object]] = []
    for idx, (opp, probs) in enumerate(zip(bench.opponents, bench.probs, strict=True)):
        v_ora = kickoff_value(plan_tensor(probs, scheme, sub_cost))
        v_nom = kickoff_value(plan_tensor(probs, scheme, sub_cost, nominal_idx), nominal_idx)
        v_onl = kickoff_value(plan_tensor(probs, scheme, sub_cost, online_idx), online_idx)
        v_fix = kickoff_value(plan_tensor(probs, scheme, sub_cost, fixed_rule_idx), fixed_rule_idx)
        opp_rows.append(
            {
                "opponent_id": idx + 1,
                "oracle": f"{v_ora:.6f}",
                "nominal": f"{v_nom:.6f}",
                "online": f"{v_onl:.6f}",
                "fixed_rule": f"{v_fix:.6f}",
                "gap_nominal": f"{v_ora - v_nom:.6f}",
                "gap_online": f"{v_ora - v_onl:.6f}",
                "gap_fixed_rule": f"{v_ora - v_fix:.6f}",
                "description": opp.describe(),
            }
        )
    saved["opponent_performance"] = write_csv(
        out_dir / "opponent_performance.csv",
        [
            "opponent_id",
            "oracle",
            "nominal",
            "online",
            "fixed_rule",
            "gap_nominal",
            "gap_online",
            "gap_fixed_rule",
            "description",
        ],
        opp_rows,
    )
    print(f"    done in {time.perf_counter() - t0:.1f}s")

    # 7. sub_cost sensitivity
    t0 = time.perf_counter()
    print("[4/5] Computing sub_cost sensitivity...")
    sc_rows: list[dict[str, object]] = []
    for c in SUB_COSTS:
        vals_c, pol_c = solve(env, scheme, sub_cost=c)
        mc_c = evaluate_mc(env, pol_c, scheme, n_matches=sub_cost_mc_matches, seed=seed, sub_cost=c)
        sc_rows.append(
            {
                "sub_cost": f"{c:.3f}",
                "expected_points": f"{vals_c[s0]:.6f}",
                "avg_subs": f"{mc_c.avg_subs:.4f}",
            }
        )
    saved["sub_cost_sensitivity"] = write_csv(
        out_dir / "sub_cost_sensitivity.csv",
        ["sub_cost", "expected_points", "avg_subs"],
        sc_rows,
    )
    print(f"    done in {time.perf_counter() - t0:.1f}s")

    # Reference metrics
    print("[5/5] Saving reference metrics...")
    ref_rows = [
        {"metric": "optimal_league", "value": f"{opt_val:.6f}"},
        {"metric": "best_baseline_league", "value": f"{best_baseline_val:.6f}"},
        {"metric": "bench_untrained", "value": f"{untrained_val:.6f}"},
        {"metric": "bench_fixed_rule", "value": f"{fixed_rule_val:.6f}"},
        {"metric": "bench_nominal", "value": f"{nominal_val:.6f}"},
        {"metric": "bench_oracle", "value": f"{oracle_val:.6f}"},
    ]
    saved["references"] = write_csv(out_dir / "references.csv", ["metric", "value"], ref_rows)
    return saved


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
            "Model-Based vs DQN 학습 곡선 비교 (7강 Deep Learning)",
            "Model-Based vs DQN Learning Curves (Lec 7 Deep Learning)",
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
    fig, ax = plt.subplots(figsize=(10.2, 5.0))

    matches = [int(r["matches"]) for r in rows]
    values = [float(r["heldout_value"]) for r in rows]
    ax.plot(
        matches,
        values,
        color="#2B6CB0",
        marker="o",
        linewidth=2.3,
        markersize=5,
        label=label("경기마다 배우는 코치 (OnlineCoach)", "OnlineCoach (random opponents)"),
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
        ("bench_untrained", "#C53030", ":", label("학습 안 된 코치 (초기)", "Untrained coach")),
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
    ax.set_title(
        title
        or label(
            "랜덤 상대와 경기마다 배우는 코치의 일반화 실력 (6강 ML: Held-Out 평가)",
            "Online Coach Generalization vs 40 Unseen Opponents (Lec 6 ML: Held-Out Eval)",
        ),
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#E2E8F0",
        loc="lower right",
        fontsize=8.8,
    )
    ax.grid(linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def plot_overfitting_curve(rows: Sequence[Row], *, title: str = "") -> Figure:
    """Plot random-opponent training vs same-seed repetition overfitting curve (Lec 6 p.58)."""
    configure_style()
    fig, ax = plt.subplots(figsize=(10.2, 5.0))

    matches = [int(r["matches"]) for r in rows]
    rand_ho = [float(r["random_heldout"]) for r in rows]
    same_ho = [float(r["same_heldout"]) for r in rows]
    same_tr = [float(r["same_train_opp"]) for r in rows]

    ax.plot(
        matches,
        rand_ho,
        color="#2B6CB0",
        marker="o",
        linewidth=2.3,
        markersize=4.8,
        label=label(
            "랜덤 상대 학습 → 처음 보는 40팀 평가 (일반화)", "Random opponents → Held-out 40"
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
            "같은 상대·seed 반복 → 처음 보는 40팀 평가 (과적합)", "Same seed → Held-out 40"
        ),
    )
    ax.plot(
        matches,
        same_tr,
        color="#C53030",
        linestyle="--",
        linewidth=1.7,
        alpha=0.8,
        label=label("같은 상대·seed 반복 → 훈련 상대 평가 (훈련 성적)", "Same seed → Training opp"),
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
        "같은 상대·seed만 반복하면 훈련 상대에 대한 성적은 오르지만 "
        "처음 보는 상대에 대한 일반 실력은 떨어진다.",
        "Replaying one seed boosts training-opponent score while hurting held-out generalization.",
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
            "경기 수에 따른 12개 결정 선택 확률 변화 (균등 탐색 → 최선 행동 집중)",
            "Action Selection Probability Convergence Across 12 Actions",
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
    ax.bar(
        x + w / 2,
        gap_onl,
        w,
        color="#2B6CB0",
        label=label(
            f"OnlineCoach 격차 (평균 {gap_onl.mean():.3f})",
            f"OnlineCoach gap (mean {gap_onl.mean():.3f})",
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
            "상대별 성능 분석: 40개 벤치마크 팀별 (Oracle − 코치) 기대 승점 격차",
            "Per-Opponent Performance Gap vs Oracle Across 40 Benchmark Teams",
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
            "교체 비용(sub_cost) 민감도 분석 (5강 Living Reward / 6강 Hyperparameter)",
            "Substitution Cost (sub_cost) Sensitivity (Lec 5 Living Reward / Lec 6 Hyperparameter)",
        ),
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.92))
    return fig


def plot_data_vs_toy_if_available(
    *,
    sub_cost: float = 0.02,
    out_dir: Path | None = None,
) -> Path | None:
    """Optionally compare DataTransitionModel vs ToyTransitionModel when Codex's model is merged."""
    try:
        from soccer_coach.data.transition_model import DataTransitionModel  # type: ignore[import-not-found]

        data_model = DataTransitionModel.load()
    except (ImportError, FileNotFoundError, AttributeError):
        print("[optional] DataTransitionModel not available yet — skipping data_vs_toy_policy.png")
        return None

    _, pi_toy = solve(ToyTransitionModel(), RewardScheme.LEAGUE, sub_cost=sub_cost)
    _, pi_data = solve(data_model, RewardScheme.LEAGUE, sub_cost=sub_cost)
    fig = plot_policy_comparison(
        {
            label("Toy 모델 (손으로 정한 파라미터)", "Toy Model"): pi_toy,
            label("StatsBomb 데이터 모델 (MLE)", "StatsBomb Data Model"): pi_data,
        },
        title=label(
            "데이터 기반 전이모델 vs Toy 모델 최적 정책 비교 (3강 Bayes Net / 6강 MLE)",
            "Data-Estimated vs Toy Transition Model Policy (Lec 3 Bayes Net / Lec 6 MLE)",
        ),
    )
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
        help="Recompute CSV data (takes a few minutes) before plotting.",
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
