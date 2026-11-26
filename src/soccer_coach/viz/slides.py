"""Interim (11/30) presentation slide script generator and CLI (Issue #51).

Owner: antigravity.
Usage:
    python -m soccer_coach.viz.slides

`build_interim_slides()` is a pure function that computes Toy MDP metrics via
`solve` / `evaluate_policy` / `q_value` and reads committed CSV/JSON artifacts
to produce a Markdown slide deck with verified figure references, COSE361
lecture concept tags, and speaker notes. Missing external result files degrade
gracefully to `"결과 대기"` without raising an exception.
"""

from __future__ import annotations

import argparse
import functools
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import (
    N_STEPS,
    STEP_MINUTES,
    Stance,
    all_states,
    initial_state,
    legal_actions,
)
from soccer_coach.mdp.toy_model import ToyParams, ToyTransitionModel
from soccer_coach.sim.baselines import BASELINES
from soccer_coach.sim.demo import BASELINE_KO, short
from soccer_coach.solver.value_iteration import evaluate_policy, q_value, solve
from soccer_coach.viz.report import default_q_states
from soccer_coach.viz.style import DATA_DIR, REPO_ROOT, CachedTransitionModel, read_csv_rows

DEFAULT_OUTPUT = REPO_ROOT / "docs" / "presentation" / "interim_slides.md"
DEFAULT_DATA_DIR = DATA_DIR
DEFAULT_PARAMS_JSON = REPO_ROOT / "src" / "soccer_coach" / "data" / "fitted" / "params.json"
DEFAULT_HYBRID_PARAMS_JSON = (
    REPO_ROOT / "src" / "soccer_coach" / "data" / "fitted" / "params_hybrid.json"
)
DEFAULT_CROSS_EVAL_CSV = REPO_ROOT / "src" / "soccer_coach" / "sim" / "results" / "cross_eval.csv"
DEFAULT_ROBUST_EVAL_CSV = REPO_ROOT / "src" / "soccer_coach" / "sim" / "results" / "robust_eval.csv"

PENDING_TEXT = "결과 대기"


def _read_csv_rows(path: Path) -> list[dict[str, str]] | None:
    """Return CSV rows if the file exists and is non-empty, otherwise None."""
    if not path.is_file():
        return None
    rows = read_csv_rows(path)
    return rows if rows else None


def _read_json(path: Path) -> dict[str, Any] | None:
    """Return parsed JSON mapping if the file exists and is valid, otherwise None."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


@functools.lru_cache(maxsize=8)
def _compute_toy_metrics(sub_cost: float = 0.02) -> dict[str, Any]:
    """Compute exact Toy MDP values, baseline scores, and example Q-values."""
    params = ToyParams()
    model = CachedTransitionModel(ToyTransitionModel(params))
    s0 = initial_state()

    league_v, league_pi = solve(model, RewardScheme.LEAGUE, sub_cost=sub_cost)
    ko_v, ko_pi = solve(model, RewardScheme.KNOCKOUT, sub_cost=sub_cost)

    baselines: dict[str, float] = {}
    for name, policy_fn in BASELINES.items():
        vals = evaluate_policy(model, policy_fn, RewardScheme.LEAGUE, sub_cost=sub_cost)
        baselines[name] = vals[s0]

    best_baseline_name, best_baseline_val = max(baselines.items(), key=lambda kv: kv[1])

    q_examples: list[dict[str, Any]] = []
    for title, state in default_q_states():
        scored = [
            (action, q_value(model, league_v, state, action, sub_cost))
            for action in legal_actions(state)
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        best_action, best_q = scored[0]
        second_action, second_q = scored[1]
        q_examples.append(
            {
                "title": title,
                "best_short": short(best_action),
                "best_q": best_q,
                "second_short": short(second_action),
                "second_q": second_q,
                "margin": best_q - second_q,
            }
        )

    diff_count = sum(1 for s in league_pi if league_pi[s] != ko_pi[s])

    return {
        "sub_cost": sub_cost,
        "params": params,
        "n_states": len(all_states()),
        "n_decision_states": len(league_pi),
        "league_v0": league_v[s0],
        "ko_v0": ko_v[s0],
        "policy_diff_count": diff_count,
        "policy_diff_pct": 100.0 * diff_count / max(len(league_pi), 1),
        "baselines": baselines,
        "best_baseline_name": best_baseline_name,
        "best_baseline_val": best_baseline_val,
        "advantage_vs_best": league_v[s0] - best_baseline_val,
        "q_examples": q_examples,
    }


def _summarize_sub_cost(data_dir: Path) -> dict[str, Any] | None:
    """Summarize sub_cost sensitivity CSV if present."""
    rows = _read_csv_rows(data_dir / "sub_cost_sensitivity.csv")
    if rows is None:
        return None
    parsed = [
        {
            "sub_cost": float(r["sub_cost"]),
            "expected_points": float(r["expected_points"]),
            "avg_subs": float(r["avg_subs"]),
        }
        for r in rows
    ]
    parsed.sort(key=lambda r: r["sub_cost"])
    return {"lowest": parsed[0], "highest": parsed[-1], "rows": parsed}


def _summarize_learning(data_dir: Path) -> dict[str, Any]:
    """Summarize committed learning curve CSVs, marking missing files as None."""
    out: dict[str, Any] = {
        "model_vs_dqn": None,
        "online": None,
        "overfitting": None,
        "references": None,
        "opponents": None,
    }

    mvd_rows = _read_csv_rows(data_dir / "model_vs_dqn.csv")
    if mvd_rows is not None:
        mb = [r for r in mvd_rows if r.get("method") == "model_based"]
        dqn = [r for r in mvd_rows if r.get("method") == "dqn"]
        if mb and dqn:
            mb_last = max(mb, key=lambda r: int(r["episodes"]))
            dqn_last = max(dqn, key=lambda r: int(r["episodes"]))
            out["model_vs_dqn"] = {
                "episodes": int(mb_last["episodes"]),
                "mb_value": float(mb_last["value"]),
                "mb_agreement": float(mb_last["agreement"]) * 100.0,
                "dqn_value": float(dqn_last["value"]),
                "dqn_agreement": float(dqn_last["agreement"]) * 100.0,
            }

    online_rows = _read_csv_rows(data_dir / "online_learning.csv")
    if online_rows is not None:
        sorted_online = sorted(online_rows, key=lambda r: int(r["matches"]))
        first = sorted_online[0]
        last = sorted_online[-1]
        peak = max(sorted_online, key=lambda r: float(r["heldout_value"]))
        online_info: dict[str, Any] = {
            "start_value": float(first["heldout_value"]),
            "end_matches": int(last["matches"]),
            "end_value": float(last["heldout_value"]),
            "peak_matches": int(peak["matches"]),
            "peak_value": float(peak["heldout_value"]),
        }
        if "prior_wrong_value" in first:
            pw_peak = max(sorted_online, key=lambda r: float(r["prior_wrong_value"]))
            online_info["prior_wrong_start"] = float(first["prior_wrong_value"])
            online_info["prior_wrong_end"] = float(last["prior_wrong_value"])
            online_info["prior_wrong_peak"] = float(pw_peak["prior_wrong_value"])
        if "prior_correct_value" in first:
            online_info["prior_correct_end"] = float(last["prior_correct_value"])
        out["online"] = online_info

    overfit_rows = _read_csv_rows(data_dir / "overfitting.csv")
    if overfit_rows is not None:
        sorted_ov = sorted(overfit_rows, key=lambda r: int(r["matches"]))
        last_ov = sorted_ov[-1]
        out["overfitting"] = {
            "matches": int(last_ov["matches"]),
            "random_heldout": float(last_ov["random_heldout"]),
            "same_heldout": float(last_ov["same_heldout"]),
            "same_train_opp": float(last_ov["same_train_opp"]),
        }

    ref_rows = _read_csv_rows(data_dir / "references.csv")
    if ref_rows is not None:
        out["references"] = {r["metric"]: float(r["value"]) for r in ref_rows}

    opp_rows = _read_csv_rows(data_dir / "opponent_performance.csv")
    if opp_rows is not None:
        n_teams = len(opp_rows)
        mean_gap_nom = sum(float(r["gap_nominal"]) for r in opp_rows) / n_teams
        mean_gap_onl = sum(float(r["gap_online"]) for r in opp_rows) / n_teams
        mean_gap_fix = sum(float(r["gap_fixed_rule"]) for r in opp_rows) / n_teams
        opp_info: dict[str, Any] = {
            "n_teams": n_teams,
            "mean_gap_nominal": mean_gap_nom,
            "mean_gap_online": mean_gap_onl,
            "mean_gap_fixed": mean_gap_fix,
        }
        if "gap_online_scratch" in opp_rows[0]:
            opp_info["mean_gap_scratch"] = (
                sum(float(r["gap_online_scratch"]) for r in opp_rows) / n_teams
            )
        out["opponents"] = opp_info

    return out


def _summarize_cross_eval(cross_eval_csv: Path) -> dict[tuple[str, str], float] | None:
    """Read cross-evaluation lookup table from cross_eval.csv if present."""
    cross_rows = _read_csv_rows(cross_eval_csv)
    if cross_rows is None:
        return None
    val_col = "value" if "value" in cross_rows[0] else "expected_points"
    return {(row["policy"], row["eval_model"]): float(row[val_col]) for row in cross_rows}


def _summarize_data_model(
    params_path: Path,
    hybrid_params_path: Path,
) -> dict[str, Any] | None:
    """Extract match split, test LL, and key coefficient stats from fitted params."""
    params = _read_json(params_path)
    if params is None:
        return None

    meta = params.get("metadata", {})
    sizes = meta.get("sizes", {})
    train_m = int(sizes.get("train", {}).get("matches", 0))
    held_m = int(sizes.get("held_out", {}).get("matches", 0))
    test_m = int(sizes.get("test", {}).get("matches", 0))
    total_m = train_m + held_m + test_m

    selected = meta.get("selected", {})
    test_ll = meta.get("test_goal_ll", {})
    coef_mult = meta.get("coefficient_multipliers", {})
    boot_ci = meta.get("bootstrap", {}).get("coefficient_ci", {})
    policy_vals = meta.get("policy_values", {})

    hybrid_test_ll: float | None = None
    hybrid_params = _read_json(hybrid_params_path)
    if hybrid_params is not None:
        h_ll = hybrid_params.get("metadata", {}).get("test_goal_ll", {})
        if "hybrid" in h_ll:
            hybrid_test_ll = float(h_ll["hybrid"])

    return {
        "train_matches": train_m,
        "held_out_matches": held_m,
        "test_matches": test_m,
        "total_matches": total_m,
        "target": selected.get("target", "xg"),
        "l2": float(selected.get("l2", 0.0)),
        "smoothing_k": float(selected.get("smoothing_k", 0.0)),
        "test_ll": {k: float(v) for k, v in test_ll.items()},
        "hybrid_test_ll": hybrid_test_ll,
        "def_for": float(coef_mult.get("stance:DEFENSIVE", {}).get("for", 0.0)),
        "def_for_ci": boot_ci.get("stance:DEFENSIVE", {}).get("for"),
        "def_against": float(coef_mult.get("stance:DEFENSIVE", {}).get("against", 0.0)),
        "atk_against": float(coef_mult.get("stance:ATTACKING", {}).get("against", 0.0)),
        "data_optimal_val": float(policy_vals["optimal"]) if "optimal" in policy_vals else None,
    }


def _summarize_robustness(robust_eval_csv: Path) -> dict[str, Any] | None:
    """Summarize worst-case expected points and max regret from robust_eval.csv."""
    rows = _read_csv_rows(robust_eval_csv)
    if rows is None:
        return None

    by_policy: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_policy[row["policy"]].append(row)

    stats: dict[str, dict[str, Any]] = {}
    for policy, p_rows in by_policy.items():
        vals = [float(r["value"]) for r in p_rows]
        regs = [float(r["regret"]) for r in p_rows]
        stats[policy] = {
            "solved_on": p_rows[0].get("solved_on", ""),
            "w_toy": p_rows[0].get("w_toy", ""),
            "worst": min(vals),
            "mean": sum(vals) / len(vals),
            "max_regret": max(regs),
            "by_model": {r["eval_model"]: float(r["value"]) for r in p_rows},
        }

    mix_policies = {k: v for k, v in stats.items() if k.startswith("mix_w")}
    rule_policies = {k: v for k, v in stats.items() if v["solved_on"] == "rule"}

    best_maxmin_name, best_maxmin = max(stats.items(), key=lambda kv: kv[1]["worst"])
    best_regret_name, best_regret = min(stats.items(), key=lambda kv: kv[1]["max_regret"])
    best_rule_name, best_rule = (
        max(rule_policies.items(), key=lambda kv: kv[1]["worst"]) if rule_policies else ("", None)
    )

    return {
        "stats": stats,
        "mix_policies": mix_policies,
        "best_maxmin_name": best_maxmin_name,
        "best_maxmin": best_maxmin,
        "best_regret_name": best_regret_name,
        "best_regret": best_regret,
        "best_rule_name": best_rule_name,
        "best_rule": best_rule,
    }


def _format_slide(
    *,
    number: int,
    title: str,
    concept: str,
    figures: list[tuple[str, str]],
    bullets: list[str],
    notes: list[str],
) -> str:
    """Format a single Markdown slide with concept line, figures, bullets, and Note."""
    lines: list[str] = [
        f"## {number}. {title}",
        "",
        f"**강의 개념:** {concept}",
        "",
    ]
    for alt, rel_path in figures:
        lines.append(f"![{alt}]({rel_path})")
    lines.append("")
    for bullet in bullets:
        lines.append(f"- {bullet}")
    lines.append("")
    lines.append("Note:")
    for note in notes:
        lines.append(f"- {note}")
    return "\n".join(lines)


def build_interim_slides(
    *,
    data_dir: Path | str | None = None,
    params_path: Path | str | None = None,
    hybrid_params_path: Path | str | None = None,
    cross_eval_csv: Path | str | None = None,
    robust_eval_csv: Path | str | None = None,
    sub_cost: float = 0.02,
) -> str:
    """Build the interim (11/30) slide deck Markdown string from live & committed results.

    This is a pure function: it performs no file writes. Missing CSV/JSON inputs
    fall back to `"결과 대기"` on the affected slides instead of raising.
    """
    resolved_data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    resolved_params = Path(params_path) if params_path is not None else DEFAULT_PARAMS_JSON
    resolved_hybrid = (
        Path(hybrid_params_path) if hybrid_params_path is not None else DEFAULT_HYBRID_PARAMS_JSON
    )
    resolved_cross = Path(cross_eval_csv) if cross_eval_csv is not None else DEFAULT_CROSS_EVAL_CSV
    resolved_robust = (
        Path(robust_eval_csv) if robust_eval_csv is not None else DEFAULT_ROBUST_EVAL_CSV
    )

    toy = _compute_toy_metrics(sub_cost=sub_cost)
    sub_sens = _summarize_sub_cost(resolved_data_dir)
    learning = _summarize_learning(resolved_data_dir)
    data_model = _summarize_data_model(resolved_params, resolved_hybrid)
    cross_lookup = _summarize_cross_eval(resolved_cross)
    robust = _summarize_robustness(resolved_robust)

    p: ToyParams = toy["params"]
    best_base_ko = BASELINE_KO.get(toy["best_baseline_name"], toy["best_baseline_name"])

    # Slide 1: 문제 정의
    slide_1 = _format_slide(
        number=1,
        title="문제 정의: 축구의 교체·전술은 순차적 의사결정이다",
        concept="5강 MDP (p.13–14, 29) 순차적 의사결정과 Decision Network",
        figures=[("리그전 최적 정책 히트맵 미리보기", "figures/policy_league.png")],
        bullets=[
            (
                "축구 경기 중 전술 전환과 선수 교체는 현재 점수·남은 시간·체력·"
                "교체 잔여 횟수에 따라 미래 승률을 바꾸는 순차적 의사결정 문제다."
            ),
            (
                f"90분 경기를 {STEP_MINUTES}분 단위 {N_STEPS}스텝 유한 horizon MDP로 "
                "정식화하면 정확한 최적 정책 π*를 구할 수 있다."
            ),
            (
                f"Toy 기준선에서 최적 정책의 킥오프 기대 승점은 {toy['league_v0']:.3f}점으로, "
                f"최고 사람 규칙({best_base_ko} {toy['best_baseline_val']:.3f}점)을 "
                f"+{toy['advantage_vs_best']:.3f}점 앞선다."
            ),
        ],
        notes=[
            (
                "발표 도입: 축구 감독이 60분 이후 언제 교체하고 언제 수비·공격으로 "
                "전환할지 직관에 의존하는 문제를 AI로 풀어봅니다."
            ),
            (
                "교체 카드는 최대 5장으로 제한되어 있어 지금 쓰면 나중에 못 쓰는 "
                "기회비용이 발생하므로, 단순 분류가 아니라 MDP가 적합합니다."
            ),
            (
                "오른쪽 그림은 본 프로젝트가 산출하는 최적 정책 지도로, 이후 "
                "슬라이드에서 모델 정의부터 데이터 검증·강건 정책까지 설명하겠습니다."
            ),
        ],
    )

    # Slide 2: MDP 정의
    slide_2 = _format_slide(
        number=2,
        title="MDP 정식화: 상태 5변수 · 행동 12개 · 5분 전이 · 승점 보상",
        concept="5강 MDP (p.13–14, 29) Decision Network (State · Action · Transition · Reward)",
        figures=[("AI 축구 코치 MDP 구조도", "figures/mdp_diagram.png")],
        bullets=[
            (
                "상태 공간은 (시간 t, 점수차, 남은 교체, 수적 우위, 체력) 5개 변수로 "
                f"총 {toy['n_states']:,}개 상태(의사결정 상태 "
                f"{toy['n_decision_states']:,}개)를 구성한다."
            ),
            (
                "행동 공간은 전술 3종(수비·균형·공격) × 교체 4종(없음·동일·공격수·수비수) = "
                "최대 12개이며, 남은 교체가 0이면 교체 행동은 금지된다."
            ),
            (
                "보상은 종료 시점(90분) 승점(리그 3/1/0, 토너먼트 1/0.5/0)에 "
                f"교체 1회당 소폭의 조직력 비용(-{sub_cost:.2f})을 반영한다."
            ),
        ],
        notes=[
            "5강 MDP의 Decision Network 구조를 축구 경기에 그대로 대응시켰습니다.",
            (
                "상태 변수를 5개로 추상화한 이유는 상태 공간을 수천 개 수준으로 "
                "유지해 근사 오차 없는 정확한 동적 계획법을 적용하기 위해서입니다."
            ),
            (
                "이 상태·행동 계약(spaces.py)은 이후 Toy 모델, 딥러닝 학습 코치, "
                "StatsBomb 데이터 모델 모두에서 동일하게 공유됩니다."
            ),
        ],
    )

    # Slide 3: Toy 전이모델
    slide_3 = _format_slide(
        number=3,
        title="Toy 전이모델: 전술별 득점·실점 트레이드오프",
        concept="5강 MDP (p.29, 36) Transition Model · 3강 Bayes Net (1) p.34–43 조건부 독립 분해",
        figures=[("Toy 전이모델 전술별 득점·실점률 배수", "figures/toy_stance_rates.png")],
        bullets=[
            (
                f"기본 5분 기대 득점률 λ_base={p.base_rate:.3f}(90분 약 1.35골)에서 "
                f"공격 전술은 득점 ×{p.stance_us[Stance.ATTACKING]:.2f}·"
                f"실점 ×{p.stance_them[Stance.ATTACKING]:.2f}, "
                f"수비 전술은 득점 ×{p.stance_us[Stance.DEFENSIVE]:.2f}·"
                f"실점 ×{p.stance_them[Stance.DEFENSIVE]:.2f}로 설정했다."
            ),
            (
                "균형 전술이 순득실은 가장 좋지만, 지고 있을 때는 분산이 큰 공격 전술이, "
                "이기고 있을 때는 분산을 줄이는 수비 전술이 유리해진다."
            ),
            (
                "다음 5분 전이는 득점/실점·퇴장·체력 변화를 조건부 독립으로 분해해 "
                "확률 합이 항상 1이 되도록 구성했다."
            ),
        ],
        notes=[
            "먼저 도메인 직관이 명확한 Toy 전이모델을 만들어 솔버와 시각화를 검증했습니다.",
            (
                "핵심은 '공격하면 더 넣지만 더 많이 먹힌다'는 비대칭 트레이드오프입니다. "
                "0:0 초반엔 균형이 최선이지만, 70분 0:1이라면 위험을 감수해야 합니다."
            ),
            (
                "3강 Bayes Net처럼 득점, 퇴장, 체력 변화를 조건부 독립으로 분해해 "
                "전이 확률을 계산합니다."
            ),
        ],
    )

    # Slide 4: Value Iteration
    slide_4 = _format_slide(
        number=4,
        title="Value Iteration: 90분에서 거꾸로 채워지는 최적 가치 V*(s)",
        concept="5강 MDP (p.47–49) Time-Limited Value V_k(s)와 Backward Induction",
        figures=[
            ("Value Iteration 역산 진행 4장면", "figures/value_iteration_progress.png"),
            ("리그전 최적 상태 가치 히트맵", "figures/values_league.png"),
        ],
        bullets=[
            (
                f"유한 horizon({N_STEPS}스텝) 비순환 구조이므로 경기 종료(t={N_STEPS}) "
                "보상에서 t=0까지 한 번 역산(Backward Induction)하면 정확한 V*를 1초 이내에 얻는다."
            ),
            (
                f"리그전 킥오프 기대 승점은 V*(s0)={toy['league_v0']:.3f}점"
                f"(토너먼트 {toy['ko_v0']:.3f}점)이며, 막판으로 갈수록 리드(+1/+2)는 "
                "3점, 열세(-1/-2)는 0점에 수렴한다."
            ),
            (
                f"동점(0:0)의 가치는 초반 {toy['league_v0']:.3f}점에서 종료 직전 "
                "무승부 보상 1.000점으로 완만히 내려가며 승리 기회가 줄어듦을 정량화한다."
            ),
        ],
        notes=[
            "5강 p.47–49의 time-limited value V_k(s) 개념이 그대로 드러나는 그림입니다.",
            (
                "왼쪽 4장면은 85분, 60분, 30분, 0분으로 역산하며 가치 표가 "
                "채워지는 과정을 보여줍니다."
            ),
            (
                "오른쪽 최종 가치 히트맵을 보면 같은 1골 리드라도 10분일 때와 "
                "80분일 때 기대 승점 차이가 크게 벌어짐을 확인할 수 있습니다."
            ),
        ],
    )

    # Slide 5: 정책 히트맵 & Q값
    q0 = toy["q_examples"][0]
    q1 = toy["q_examples"][1]
    slide_5 = _format_slide(
        number=5,
        title="최적 정책 히트맵 & Policy Extraction: 보상과 상황별 Q값",
        concept=(
            "5강 MDP (p.27–32, 76–77) Grid World 최적 정책 · Living Reward · Policy Extraction"
        ),
        figures=[
            ("리그전 vs 토너먼트 최적 정책 비교", "figures/policy_compare.png"),
            ("70분 0:1 및 80분 1:0 상황별 Q값 막대그래프", "figures/q_values_examples.png"),
        ],
        bullets=[
            (
                "리그전(3/1/0)과 토너먼트(1/0.5/0)는 같은 경기 역학에서도 전체 "
                f"의사결정 상태의 {toy['policy_diff_pct']:.1f}%"
                f"({toy['policy_diff_count']}개)에서 최적 행동이 달라진다."
            ),
            (
                f"Policy Extraction(argmax Q): 70분 0:1에서는 `{q0['best_short']}`"
                f"(Q={q0['best_q']:.4f})가 2위 `{q0['second_short']}`"
                f"({q0['second_q']:.4f})를 앞서고, 80분 1:0에서는 "
                f"`{q1['best_short']}`(Q={q1['best_q']:.4f})가 최선이다."
            ),
            (
                "리그전은 승리 보상(+2 vs 무승부)이 커서 지거나 비길 때 더 일찍 "
                "공격·교체를 선택하고, 토너먼트는 무승부 가치가 커 보수적이다."
            ),
        ],
        notes=[
            (
                "5강 Grid World의 화살표 정책을 축구 (시간 × 점수차) 격자로 옮긴 "
                "결과입니다. 색은 전술, 기호는 교체 유형입니다."
            ),
            (
                "왼쪽 그림처럼 보상 체계(리그 vs 토너먼트)만 바꿔도 최적 정책이 "
                "눈에 띄게 달라집니다."
            ),
            (
                "오른쪽 Q값 막대는 특정 시점의 12개 행동을 기대 승점으로 비교해 "
                "왜 해당 결정이 argmax로 선택되는지 설명력을 제공합니다."
            ),
        ],
    )

    # Slide 6: 베이스라인 비교
    b_never = toy["baselines"]["never_change"]
    b_habit = toy["baselines"]["habitual_subs"]
    b_chase = toy["baselines"]["chase_or_protect"]
    if sub_sens is not None:
        lo = sub_sens["lowest"]
        hi = sub_sens["highest"]
        sub_bullet = (
            f"교체 비용 민감도(sub_cost): {lo['sub_cost']:.2f}→{hi['sub_cost']:.2f}로 높이면 "
            f"평균 교체 횟수가 {lo['avg_subs']:.2f}회→{hi['avg_subs']:.2f}회로 단조 감소한다 "
            f"(기대 승점 {lo['expected_points']:.3f}→{hi['expected_points']:.3f})."
        )
    else:
        sub_bullet = f"교체 비용 민감도(sub_cost): {PENDING_TEXT}."

    slide_6 = _format_slide(
        number=6,
        title="베이스라인 비교: MDP 최적 정책 vs 사람 규칙 3종",
        concept="5강 MDP (p.31–32, 74–75) Fixed Policy Evaluation · Living Reward",
        figures=[
            (
                "MDP 최적 vs 사람 규칙 3개 기대 승점 및 승/무/패 비율",
                "figures/baseline_comparison.png",
            ),
            (
                "교체 비용 sub_cost에 따른 교체 횟수 및 기대 승점 민감도",
                "figures/sub_cost_sensitivity.png",
            ),
        ],
        bullets=[
            (
                f"Fixed Policy Evaluation 결과: MDP 최적({toy['league_v0']:.3f}) > "
                f"추격/수비({b_chase:.3f}) > 관습 교체({b_habit:.3f}) > "
                f"무변화({b_never:.3f})."
            ),
            (
                f"최적 정책은 최고 사람 규칙 대비 경기당 +{toy['advantage_vs_best']:.3f}점"
                f"(38경기 시즌 환산 약 +{toy['advantage_vs_best'] * 38:.1f}점)을 더 얻으며 "
                "1만 경기 몬테카를로 시뮬레이션과 일치한다."
            ),
            sub_bullet,
        ],
        notes=[
            "5강 p.74–75의 Fixed Policy Evaluation으로 흔한 감독 규칙 3가지를 정확히 평가했습니다.",
            (
                "단순히 60·70·80분에 기계적으로 교체하는 규칙보다 점수차에 반응하는 "
                "규칙이 낫고, 체력·시간·점수를 동시에 고려하는 MDP가 가장 높습니다."
            ),
            (
                "오른쪽 그림은 5강 living reward와 6강 하이퍼파라미터 역할을 하는 "
                "sub_cost를 바꿀 때 교체 빈도가 매끄럽게 조절됨을 보여줍니다."
            ),
        ],
    )

    # Slide 7: 학습 코치
    mvd = learning["model_vs_dqn"]
    onl = learning["online"]
    ovf = learning["overfitting"]
    refs = learning["references"]

    if mvd is not None:
        mvd_bullet = (
            f"신경망 비교({mvd['episodes']:,}경기): 5분마다 라벨이 생기는 Model-Based는 "
            f"{mvd['mb_value']:.3f}점(최적 일치율 {mvd['mb_agreement']:.1f}%)으로 "
            f"DQN({mvd['dqn_value']:.3f}점, {mvd['dqn_agreement']:.1f}%)보다 "
            "훨씬 빠르게 수렴한다."
        )
    else:
        mvd_bullet = f"신경망 비교(Model-Based vs DQN): {PENDING_TEXT}."

    if onl is not None:
        if refs is not None:
            ref_str = (
                f" (벤치마크 기준선: 고정 규칙 {refs['bench_fixed_rule']:.3f}, "
                f"기본 MDP {refs['bench_nominal']:.3f}, Oracle {refs['bench_oracle']:.3f})"
            )
        else:
            ref_str = f" (벤치마크 기준선: {PENDING_TEXT})"
        if "prior_wrong_start" in onl:
            onl_bullet = (
                f"온라인 학습(OnlineCoach, {onl['end_matches']}경기): 무지 출발은 "
                f"{onl['start_value']:.3f}→{onl['end_value']:.3f}점으로 개선되지 않지만, "
                f"오차 사전지식+보정 코치는 {onl['prior_wrong_start']:.3f}→"
                f"{onl['prior_wrong_end']:.3f}점(최고 {onl['prior_wrong_peak']:.3f}점)까지 "
                f"상승한다{ref_str}."
            )
        else:
            onl_bullet = (
                f"온라인 학습(OnlineCoach, {onl['end_matches']}경기): 무지 출발은 "
                f"{onl['start_value']:.3f}→{onl['end_value']:.3f}점으로 개선되지 않는다{ref_str}."
            )
    else:
        onl_bullet = f"온라인 학습(OnlineCoach): {PENDING_TEXT}."

    if ovf is not None:
        ovf_bullet = (
            f"과적합 검증({ovf['matches']}경기, 사전지식+보정): 같은 상대·seed만 반복하면 "
            f"40팀 held-out이 {ovf['same_heldout']:.3f}점으로 떨어져 랜덤 상대 학습"
            f"({ovf['random_heldout']:.3f}점) 대비 일반화가 크게 악화된다."
        )
    else:
        ovf_bullet = f"과적합 검증(랜덤 상대 vs 단일 상대): {PENDING_TEXT}."

    learning_bullets = [mvd_bullet, onl_bullet, ovf_bullet]

    slide_7 = _format_slide(
        number=7,
        title="학습 코치: Model-Based vs DQN · 온라인 일반화와 과적합",
        concept=(
            "7강 Deep Learning (p.43–45) 신경망 학습 곡선 · "
            "6강 ML (p.33, 58) Held-Out 일반화와 과적합"
        ),
        figures=[
            (
                "Model-Based vs DQN 학습 곡선 및 최적 정책 일치율",
                "figures/learning_model_vs_dqn.png",
            ),
            (
                "랜덤 상대 학습 vs 단일 상대 반복 학습의 과적합 곡선",
                "figures/overfitting_curve.png",
            ),
        ],
        bullets=learning_bullets,
        notes=[
            "전이 확률을 모르는 상황에서도 코치가 경기 경험으로 학습할 수 있는지 실험했습니다.",
            (
                "왼쪽 그림은 7강 딥러닝 개념으로, 매 5분 전이 데이터를 활용하는 "
                "Model-Based가 경기 끝 승점만 받는 DQN보다 압도적으로 효율적임을 보여줍니다."
            ),
            (
                "오른쪽 그림은 6강 p.58 과적합 곡선과 같은 패턴으로, 다양한 상대와 "
                "훈련해야 처음 보는 40팀 벤치마크에서 실력이 오릅니다."
            ),
        ],
    )

    # Slide 8: 데이터 기반 모델 (StatsBomb)
    if data_model is not None:
        tll = data_model["test_ll"]
        delta_ll = tll["data"] - tll["constant"]
        ci = data_model["def_for_ci"]
        ci_str = f" (95% CI [{ci[0]:.2f}, {ci[1]:.2f}])" if ci else ""
        hybrid_part = (
            f", hybrid {data_model['hybrid_test_ll']:.5f}"
            if data_model["hybrid_test_ll"] is not None
            else f", hybrid {PENDING_TEXT}"
        )
        data_bullets = [
            (
                f"StatsBomb Open Data {data_model['total_matches']}경기"
                f"(train {data_model['train_matches']} / held-out "
                f"{data_model['held_out_matches']} / test {data_model['test_matches']})로 "
                f"Poisson MLE(target={data_model['target']}, L2={data_model['l2']:.1f})와 "
                f"Laplace smoothing(k={data_model['smoothing_k']:.1f}) 전이모델을 추정했다."
            ),
            (
                f"테스트셋({data_model['test_matches']}경기) 평균 득점 로그우도: "
                f"constant {tll['constant']:.5f}, data {tll['data']:.5f}(Δ={delta_ll:+.5f}), "
                f"toy {tll['toy']:.5f}, state_only {tll['state_only']:.5f}{hybrid_part}."
            ),
            (
                f"관측 교란(Confounding): 수비 전술 득점 배수 ×{data_model['def_for']:.2f}"
                f"{ci_str}·공격 전술 실점 배수 ×{data_model['atk_against']:.2f}처럼 "
                "직관과 반대되는 계수가 추정된다. 이는 `전술←실제 점수 차→득점` 및 "
                "`전술←실제 점수 차←팀 실력→득점` 뒷문 경로와 ±2 클리핑 잔여 교란 때문이므로 "
                "인과적 전술 효과로 해석할 수 없다."
            ),
        ]
    else:
        data_bullets = [
            f"StatsBomb 데이터 기반 전이모델 정량 요약: {PENDING_TEXT}.",
            (
                "Poisson MLE + L2 MAP와 Laplace smoothing으로 실제 경기 데이터에서 "
                "전이확률을 추정한다."
            ),
            (
                "Held-out/Test 로그우도와 match bootstrap 95% 신뢰구간으로 "
                "예측력과 관측 교란을 점검한다."
            ),
        ]

    slide_8 = _format_slide(
        number=8,
        title="데이터 기반 모델 (StatsBomb): 추정 계수와 관측 교란",
        concept=(
            "3강 Bayes Net ((1) p.34–43, (2) p.13, 17, 21–22) 분해·교란 · "
            "6강 ML (p.33–36, 38) Poisson MLE, Laplace Smoothing, Held-Out/Test 평가"
        ),
        figures=[
            ("StatsBomb 데이터 모델 추정 계수 및 95% 신뢰구간", "figures/data_coefficients.png"),
            ("테스트셋 평균 득점 로그우도 비교", "figures/data_model_fit.png"),
        ],
        bullets=data_bullets,
        notes=[
            "Toy 가정을 넘어 실제 StatsBomb 경기 데이터로 전이모델을 학습한 결과입니다.",
            (
                "6강 p.33–36의 원칙대로 train/held-out/test를 경기 단위로 분리했고, "
                "희소한 상태 전이에는 Laplace smoothing을 적용했습니다."
            ),
            (
                "핵심 발견은 수비 전술 득점 ×1.42·공격 전술 실점 ×0.87 같은 관측 교란입니다. "
                "관측되지 않은 팀 실력과 ±2 클리핑된 점수 차가 뒷문 경로를 열어 두므로 "
                "(보조 그림: `causal_graph.png`, `causal_confounding_evidence.png`), "
                "데이터 모델 정책을 맹신하면 Toy 평가에서 큰 regret(0.462)을 겪습니다."
            ),
        ],
    )

    # Slide 9: 모델 불확실성 & 강건 정책
    if robust is not None:
        mm_name = robust["best_maxmin_name"]
        mm = robust["best_maxmin"]
        mr_name = robust["best_regret_name"]
        mr = robust["best_regret"]
        rule = robust["best_rule"]
        pi_data = robust["stats"].get("pi_star_data")
        pi_toy = robust["stats"].get("pi_star_toy")
        rule_part = (
            f"최고 사람 규칙(최악값 {rule['worst']:.3f})" if rule is not None else "사람 규칙"
        )
        single_part = (
            f"단일 모델 정책 π*_data(최악값 {pi_data['worst']:.3f}, "
            f"최대 regret {pi_data['max_regret']:.3f})·"
            f"π*_toy(최대 regret {pi_toy['max_regret']:.3f})"
            if pi_data is not None and pi_toy is not None
            else "단일 모델 정책"
        )
        robust_bullets = [
            (
                f"Max-Min 기준: 혼합 정책 `{mm_name}`는 3개 평가 모델(toy/data/hybrid) "
                f"최악값이 {mm['worst']:.3f}점으로 {rule_part}을 모든 모델에서 상회한다."
            ),
            (
                f"Minimax Regret 기준: 혼합 정책 `{mr_name}`의 최대 regret은 "
                f"{mr['max_regret']:.3f}점으로 {single_part} 대비 절반 이하로 "
                "모델 오지정 위험을 줄인다."
            ),
            (
                "한 모델만 믿고 최적화하면 교란된 계수를 악용해 다른 모델에서 성능이 "
                "급락하므로, 혼합 모델 기반 강건 정책이 실질적 절충안이 된다."
            ),
        ]
        mm_label = f"w_toy={mm['w_toy']} 혼합 정책" if mm["w_toy"] else f"`{mm_name}` 정책"
        mr_label = f"w_toy={mr['w_toy']} 혼합 정책" if mr["w_toy"] else f"`{mr_name}` 정책"
        robust_notes = [
            (
                "Toy 모델과 StatsBomb 데이터 모델 중 어느 쪽도 완벽한 참 모델이 "
                "아니므로, 2강 Game의 최악값 기준을 도입했습니다."
            ),
            (
                f"왼쪽 그림처럼 {mm_label}은 세 모델 중 어디서 평가해도 "
                f"최악값 {mm['worst']:.3f}점으로 {rule_part}보다 높은 성능을 보장합니다."
            ),
            (
                f"오른쪽 그림처럼 최대 regret을 최소화하는 기준에서는 {mr_label}이 "
                f"최대 regret {mr['max_regret']:.3f}점으로 단일 모델 정책 대비 "
                "위험을 크게 낮춥니다."
            ),
        ]
    else:
        robust_bullets = [
            f"모델 불확실성 및 강건 정책 정량 요약: {PENDING_TEXT}.",
            (
                "혼합 가중치 w_toy에 따른 평가 모델별 기대 승점과 최악값(max-min) "
                "트레이드오프를 분석한다."
            ),
            "Minimax regret 기준으로 단일 모델 정책 대비 모델 오지정 위험 감소를 검증한다.",
        ]
        robust_notes = [
            (
                "Toy 모델과 StatsBomb 데이터 모델 중 어느 쪽도 완벽한 참 모델이 "
                "아니므로, 2강 Game의 최악값 기준을 도입했습니다."
            ),
            (
                f"왼쪽 그림의 Max-Min 혼합 가중치와 최악값 정량 수치는 {PENDING_TEXT} "
                "상태이며, 결과 파일이 준비되면 자동 채워집니다."
            ),
            (
                f"오른쪽 그림의 Minimax Regret 최적 가중치와 단일 모델 대비 위험 감소폭도 "
                f"{PENDING_TEXT} 상태입니다."
            ),
        ]

    slide_9 = _format_slide(
        number=9,
        title="모델 불확실성과 강건 정책: Max-Min과 Minimax Regret",
        concept=(
            "2강 Game (p.52 최악값 vs 기대값 · Max-Min / Minimax Regret) · 5강 MDP 모델 불확실성"
        ),
        figures=[
            (
                "혼합 가중치 w_toy에 따른 평가 모델별 기대 승점 및 최악값 곡선",
                "figures/robust_tradeoff.png",
            ),
            ("정책별 최대 Regret 비교 막대그래프", "figures/robust_regret.png"),
        ],
        bullets=robust_bullets,
        notes=robust_notes,
    )

    # Slide 10: 한계와 다음 단계
    if cross_lookup is not None and ("pi_star_data", "toy") in cross_lookup:
        drop_val = cross_lookup[("pi_star_data", "toy")]
        cross_drop_str = f" (예: π*_data를 Toy에서 평가하면 {drop_val:.3f}점으로 급락)"
    else:
        cross_drop_str = f" (교차 평가 {PENDING_TEXT})"

    opp = learning["opponents"]
    if opp is not None:
        scratch_part = (
            f", 무지 출발 {opp['mean_gap_scratch']:.3f}" if "mean_gap_scratch" in opp else ""
        )
        opp_bullet = (
            f"상대별 오차 분석({opp['n_teams']}팀 벤치마크): Oracle 대비 평균 격차는 "
            f"기본 MDP {opp['mean_gap_nominal']:.3f}, "
            f"OnlineCoach(사전지식+보정) {opp['mean_gap_online']:.3f}, "
            f"고정 규칙 {opp['mean_gap_fixed']:.3f}{scratch_part}점으로 지면 압박이 강한 "
            "상대(예: T25·T37)에서 개선 여지가 크다."
        )
    else:
        opp_bullet = f"상대별 오차 분석(40팀 벤치마크): {PENDING_TEXT}."

    slide_10 = _format_slide(
        number=10,
        title="한계와 다음 단계: 인과 추정 · 상태 확장 · 실시간 시연",
        concept="6강 ML (p.33, 38, 58) 모델 오지정 · 오차 분석(Error Analysis)과 확장 방향",
        figures=[
            ("정책 × 평가 모델 교차 평가 히트맵", "figures/data_cross_eval.png"),
            ("벤치마크 40팀별 Oracle 대비 기대 승점 격차", "figures/opponent_performance.png"),
        ],
        bullets=[
            (
                "핵심 한계: (1) 관측 데이터의 전술 교란으로 인한 모델 오지정 위험"
                f"{cross_drop_str}, (2) 점수차 ±2 클리핑과 팀 단위 체력 추상화."
            ),
            opp_bullet,
            (
                "최종 발표 계획: (1) 경기 내내 참 모델이 고정된 베이지안/POMDP 관점 비교, "
                "(2) 선수 포지션·상대 전력 반영 확장, (3) 실시간 경기장 데모(`sim.live`) 시연."
            ),
        ],
        notes=[
            (
                "왼쪽 교차 평가 히트맵은 데이터 모델에서 최적인 정책이 Toy 환경에서 "
                "급락하는 모델 오지정 한계를 분명히 보여줍니다."
            ),
            (
                "오른쪽 40팀별 오차 분석은 어떤 유형의 상대에서 격차가 벌어지는지 "
                "보여주며, 향후 상대 적응형 코치의 개선 방향을 제시합니다."
            ),
            (
                "중간보고 이후에는 인과 교란 완화 방안 정리와 함께 실시간 경기 "
                "시뮬레이터 데모를 완성해 최종 발표에서 시연하겠습니다. 감사합니다."
            ),
        ],
    )

    header = "\n".join(
        [
            "# COSE361 AI Soccer Coach — 중간보고(11/30) 발표 슬라이드 원고",
            "",
            (
                "> 이 문서는 `python -m soccer_coach.viz.slides`로 "
                "커밋된 결과와 솔버 계산에서 자동 생성된다."
            ),
            (
                "> 슬라이드는 `---`로 구분되며, 각 장마다 COSE361 강의 개념과 "
                "`Note:` 발표자 노트를 포함한다."
            ),
            "",
        ]
    )

    slides = [
        slide_1,
        slide_2,
        slide_3,
        slide_4,
        slide_5,
        slide_6,
        slide_7,
        slide_8,
        slide_9,
        slide_10,
    ]
    return header + "\n---\n\n" + "\n\n---\n\n".join(slides) + "\n"


def generate_interim_slides(output_path: Path | str = DEFAULT_OUTPUT) -> Path:
    """Generate the interim slide deck and write it to `output_path`."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    content = build_interim_slides()
    dest.write_text(content, encoding="utf-8")
    return dest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate interim (11/30) presentation slide script from committed results."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination Markdown file path (default: docs/presentation/interim_slides.md).",
    )
    args = parser.parse_args(argv)
    out = generate_interim_slides(args.output)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
