"""Compute pipeline for Stage 3 learning curves and coach comparisons.

Owner: antigravity.
Extracted from `soccer_coach.viz.learning` so pure plotting stays separate from
training and evaluation loops that write `docs/presentation/data/*.csv`.
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path

from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import Action, State, initial_state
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
from soccer_coach.viz.style import DATA_DIR, CachedTransitionModel, write_csv_rows

CHOICE_REF_LABELS: tuple[str, ...] = ("60' 0:1 교체3", "75' 1:0 교체2")
SUB_COSTS: tuple[float, ...] = (0.0, 0.01, 0.02, 0.05, 0.10)


def _true_outcome_probs(
    model: ToyTransitionModel, state: State, action: Action
) -> tuple[float, float]:
    lam_us, lam_them = model.goal_rates(state, action)
    p_us = 1.0 - math.exp(-lam_us)
    p_them = 1.0 - math.exp(-lam_them)
    return p_us * (1.0 - p_them), (1.0 - p_us) * p_them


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
    cached_env = CachedTransitionModel(env)
    s0 = initial_state()
    opt_values, optimal = solve(cached_env, scheme, sub_cost=sub_cost)
    opt_val = opt_values[s0]
    best_baseline_val = max(
        evaluate_policy(cached_env, fn, scheme, sub_cost=sub_cost)[s0] for fn in BASELINES.values()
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
    saved["model_vs_dqn"] = write_csv_rows(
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

    saved["online_learning"] = write_csv_rows(
        out_dir / "online_learning.csv",
        ["matches", "heldout_value", "epsilon"],
        online_rows,
    )
    saved["overfitting"] = write_csv_rows(
        out_dir / "overfitting.csv",
        ["matches", "random_heldout", "same_heldout", "same_train_opp"],
        overfit_rows,
    )
    saved["belief_probs"] = write_csv_rows(
        out_dir / "belief_probs.csv",
        ["state_label", "stage", "p_score", "p_concede", "true_p_score", "true_p_concede"],
        belief_rows,
    )
    saved["choice_probs"] = write_csv_rows(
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
    saved["opponent_performance"] = write_csv_rows(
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
        vals_c, pol_c = solve(cached_env, scheme, sub_cost=c)
        mc_c = evaluate_mc(
            cached_env, pol_c, scheme, n_matches=sub_cost_mc_matches, seed=seed, sub_cost=c
        )
        sc_rows.append(
            {
                "sub_cost": f"{c:.3f}",
                "expected_points": f"{vals_c[s0]:.6f}",
                "avg_subs": f"{mc_c.avg_subs:.4f}",
            }
        )
    saved["sub_cost_sensitivity"] = write_csv_rows(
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
    saved["references"] = write_csv_rows(out_dir / "references.csv", ["metric", "value"], ref_rows)
    return saved
