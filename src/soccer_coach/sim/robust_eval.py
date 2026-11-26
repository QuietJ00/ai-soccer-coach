"""Robust planning under model uncertainty: mixture-of-models policies vs single-model pi*.

    python -m soccer_coach.sim.robust_eval     # league, sub_cost 0.02 -> table + committed CSVs

We do not know whether the toy or the data transition model is the real world (#36 showed
pi*(data) collapses on toy). So we also plan on the mixture T_w = w*T_toy + (1-w)*T_data for
w_toy in {0, .25, .5, .75, 1} (solver/mixture.py; a proper MDP, same value iteration).

Every policy -- the five mixture policies, pi*(toy), pi*(data), pi*(hybrid) and the three
hand-written rules -- is then evaluated EXACTLY (fixed-policy evaluation, lecture 5 p.74-75)
on every model {toy, data, hybrid}. Per policy we report
  * mean   -- expected value when each model is equally likely (expectimax view, lecture 2),
  * worst  -- min over models; the max-min ("minimax") robust choice maximises it,
  * regret -- V*_m(s0) - V^pi_m(s0) per model and its maximum (minimax regret).

Results are written to ``src/soccer_coach/sim/results/`` (committed, small) so that viz/
can draw them without re-running the solver:
  robust_eval.csv  every policy x every model
  cross_eval.csv   the subset of single-model pi* and rules (the #36 table incl. hybrid)
  robust_eval.md   the same table + takeaways in Markdown
CSV columns: policy, solved_on, w_toy, eval_model, value, regret. ``solved_on`` is a model
name, "mix(toy,data)" for mixture policies or "rule" for the hand-written baselines;
``w_toy`` is empty unless the row is a mixture policy.
"""

from __future__ import annotations

import argparse
import csv
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import initial_state
from soccer_coach.mdp.transition import TransitionModel
from soccer_coach.sim.baselines import BASELINES
from soccer_coach.sim.demo import BASELINE_KO, pad
from soccer_coach.sim.models import MODEL_NAMES, load_model
from soccer_coach.solver.mixture import MixtureModel
from soccer_coach.solver.value_iteration import (
    PolicyLike,
    compile_model,
    evaluate_policy,
    solve,
)

RESULTS_DIR = Path(__file__).with_name("results")
ROBUST_CSV = "robust_eval.csv"
CROSS_CSV = "cross_eval.csv"
SUMMARY_MD = "robust_eval.md"
CSV_FIELDS = ("policy", "solved_on", "w_toy", "eval_model", "value", "regret")
W_TOYS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
MIX_SOURCE = "mix(toy,data)"  # solved_on label of the mixture policies
RULE_SOURCE = "rule"  # solved_on label of the hand-written baselines (not solved on a model)


@dataclass(frozen=True)
class PolicyInfo:
    name: str
    solved_on: str  # model name, MIX_SOURCE or RULE_SOURCE
    w_toy: float | None  # mixture weight on the toy model (None unless a mixture policy)
    policy: PolicyLike


@dataclass(frozen=True)
class RobustRow:
    policy: str
    solved_on: str
    w_toy: float | None
    eval_model: str
    value: float  # V^pi(initial_state) under eval_model
    regret: float  # V*_eval_model(initial_state) - value (>= 0)


@dataclass(frozen=True)
class PolicySummary:
    policy: str
    mean: float  # average value over the evaluation models (uniform prior)
    worst: float  # min value over the evaluation models
    max_regret: float


@dataclass(frozen=True)
class RobustEval:
    rows: list[RobustRow]
    policies: dict[str, PolicyInfo]
    optimal: dict[str, float]  # eval_model -> V*(initial_state)

    def value(self, policy: str, eval_model: str) -> float:
        for r in self.rows:
            if r.policy == policy and r.eval_model == eval_model:
                return r.value
        raise KeyError((policy, eval_model))

    def summary(self) -> list[PolicySummary]:
        cached = self.__dict__.get("_summary")  # rows never change after construction
        if cached is None:
            cached = self.__dict__["_summary"] = self._summary()
        return cached

    def _summary(self) -> list[PolicySummary]:
        out = []
        for name in self.policies:
            rows = [r for r in self.rows if r.policy == name]
            out.append(
                PolicySummary(
                    policy=name,
                    mean=sum(r.value for r in rows) / len(rows),
                    worst=min(r.value for r in rows),
                    max_regret=max(r.regret for r in rows),
                )
            )
        return out


def mix_name(w_toy: float) -> str:
    return f"mix_w{w_toy:.2f}"


def star_name(model: str) -> str:
    return f"pi_star_{model}"


def robust_evaluate(
    scheme: RewardScheme = RewardScheme.LEAGUE,
    sub_cost: float = 0.02,
    models: Mapping[str, TransitionModel] | None = None,
    w_toys: Sequence[float] = W_TOYS,
) -> RobustEval:
    """Solve every policy source and evaluate it on every model at kick-off.

    ``models`` must contain "toy" and "data" when ``w_toys`` is non-empty (the mixtures are
    built from those two); every model in it is both a pi* source and an evaluation model.
    """
    models = dict(models) if models is not None else {n: load_model(n) for n in MODEL_NAMES}
    if w_toys and not {"toy", "data"} <= models.keys():
        raise ValueError("mixture policies need both a 'toy' and a 'data' model")
    s0 = initial_state()
    # every model is solved once and evaluated many times: enumerate its outcomes once
    compiled = {name: compile_model(m) for name, m in models.items()}

    optimal: dict[str, float] = {}
    stars: dict[str, PolicyInfo] = {}
    for name, model in compiled.items():
        values, policy = solve(model, scheme, sub_cost=sub_cost)
        stars[star_name(name)] = PolicyInfo(star_name(name), name, None, policy)
        optimal[name] = values[s0]
    policies: dict[str, PolicyInfo] = {}
    for w in w_toys:
        if w in (0.0, 1.0):  # a one-component mixture is that model exactly: reuse its pi*
            policy = stars[star_name("toy" if w == 1.0 else "data")].policy
        else:
            mix = MixtureModel([models["toy"], models["data"]], [w, 1.0 - w])
            _, policy = solve(mix, scheme, sub_cost=sub_cost)
        policies[mix_name(w)] = PolicyInfo(mix_name(w), MIX_SOURCE, float(w), policy)
    policies |= stars
    for name, rule in BASELINES.items():
        policies[name] = PolicyInfo(name, RULE_SOURCE, None, rule)

    rows = []
    done: dict[tuple[int, str], float] = {}  # (policy object, eval model) -> value
    for info in policies.values():
        for ename, model in compiled.items():
            key = (id(info.policy), ename)
            if info.solved_on == ename:  # pi*_m on m is V*_m
                done[key] = optimal[ename]
            if key not in done:
                done[key] = evaluate_policy(model, info.policy, scheme, sub_cost)[s0]
            v = done[key]
            rows.append(
                RobustRow(info.name, info.solved_on, info.w_toy, ename, v, optimal[ename] - v)
            )
    return RobustEval(rows, policies, optimal)


def cross_rows(result: RobustEval) -> list[RobustRow]:
    """The #36 cross-evaluation subset: single-model pi* and the rules (no mixtures)."""
    return [r for r in result.rows if r.solved_on != MIX_SOURCE]


def write_csv(rows: Sequence[RobustRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(CSV_FIELDS)
        for r in rows:
            w.writerow(
                [
                    r.policy,
                    r.solved_on,
                    "" if r.w_toy is None else f"{r.w_toy:.2f}",
                    r.eval_model,
                    f"{r.value:.6f}",
                    f"{r.regret:.6f}",
                ]
            )


def label(info: PolicyInfo) -> str:
    if info.solved_on == MIX_SOURCE:
        return f"혼합 π* (w_toy={info.w_toy:.2f})"
    if info.solved_on == RULE_SOURCE:
        return "규칙: " + BASELINE_KO.get(info.name, info.name)
    return f"π* ({info.solved_on}로 계획)"


def format_table(result: RobustEval) -> str:
    models = list(result.optimal)
    summary = {s.policy: s for s in result.summary()}
    best_mean = max(summary.values(), key=lambda s: s.mean).policy
    best_worst = max(summary.values(), key=lambda s: s.worst).policy
    best_regret = min(summary.values(), key=lambda s: s.max_regret).policy
    width = 30
    head = (
        pad("정책 \\ 평가 모델", width)
        + "".join(pad(m, 17, right=True) for m in models)
        + pad("평균", 9, right=True)
        + pad("최악", 9, right=True)
        + pad("최대 regret", 13, right=True)
    )
    lines = [head, "-" * (width + 17 * len(models) + 31)]
    for name, info in result.policies.items():
        s = summary[name]
        cells = ""
        for m in models:
            v = result.value(name, m)
            cells += pad(f"{v:.3f} ({v - result.optimal[m]:+.3f})", 17, right=True)
        marks = "".join(
            mark
            for mark, best in (("M", best_mean), ("W", best_worst), ("R", best_regret))
            if best == name
        )
        lines.append(
            pad(label(info), width)
            + cells
            + pad(f"{s.mean:.3f}", 9, right=True)
            + pad(f"{s.worst:.3f}", 9, right=True)
            + pad(f"{s.max_regret:.3f}", 13, right=True)
            + (f"  ← {marks}" if marks else "")
        )
    lines.append("V*(시작): " + ", ".join(f"{m} {v:.3f}" for m, v in result.optimal.items()))
    lines.append(
        "괄호 = 그 모델의 최적값 대비 차이(-regret). "
        "M = 평균 최고(기대값), W = 최악값 최고(max-min), R = 최대 regret 최소(minimax regret)"
    )
    return "\n".join(lines)


def interpret(result: RobustEval) -> list[str]:
    """Plain-language takeaways (Korean), derived from the numbers."""
    models = list(result.optimal)
    summary = {s.policy: s for s in result.summary()}
    rules = [n for n, i in result.policies.items() if i.solved_on == RULE_SOURCE]
    mixes = [n for n, i in result.policies.items() if i.solved_on == MIX_SOURCE]
    lines = []

    mid = mix_name(0.5)
    if mid in result.policies and rules:
        better = [
            m for m in models if result.value(mid, m) > max(result.value(r, m) for r in rules)
        ]
        verdict = (
            "모든 모델에서"
            if len(better) == len(models)
            else (f"{', '.join(better)}에서만" if better else "어느 모델에서도 못하게")
        )
        lines.append(
            f"w=0.5 혼합 정책은 최고 규칙보다 {verdict} 높다 "
            f"(최악값 {summary[mid].worst:.3f} vs 규칙 최고 최악값 "
            f"{max(summary[r].worst for r in rules):.3f})."
        )
    if rules:
        dominant = [
            label(info)
            for n, info in result.policies.items()
            if info.solved_on != RULE_SOURCE
            and all(result.value(n, m) > max(result.value(r, m) for r in rules) for m in models)
        ]
        lines.append(
            "모든 모델에서 최고 규칙을 이기는 정책: "
            + (", ".join(dominant) if dominant else "없음")
            + "."
        )

    robust = max(summary.values(), key=lambda s: s.worst)
    stars = [n for n, i in result.policies.items() if i.solved_on in models]
    worst_star = min((summary[n] for n in stars), key=lambda s: s.worst)
    lines.append(
        f"max-min 기준 최강은 {label(result.policies[robust.policy])} "
        f"(최악값 {robust.worst:.3f}, 최대 regret {robust.max_regret:.3f}); "
        f"단일 모델 π* 중 가장 취약한 {label(result.policies[worst_star.policy])}는 "
        f"최악값 {worst_star.worst:.3f}, 최대 regret {worst_star.max_regret:.3f}."
    )

    if mixes:
        regrets = ", ".join(
            f"{result.policies[n].w_toy:.2f}→{summary[n].max_regret:.3f}" for n in mixes
        )
        best_mix = min((summary[n] for n in mixes), key=lambda s: s.max_regret)
        lines.append(
            f"w_toy별 최대 regret: {regrets}. 양 끝(한 모델만 믿기)보다 "
            f"{'중간 혼합' if result.policies[best_mix.policy].w_toy not in (0.0, 1.0) else '끝점'}"
            f"(w={result.policies[best_mix.policy].w_toy:.2f})이 regret을 가장 줄인다; "
            "단, 혼합은 매 스텝 모델을 다시 뽑는 MDP라 '한 모델이 경기 내내 참'인 상황의 "
            "베이지안 최적과는 다르다."
        )
    return lines


def format_markdown(result: RobustEval, scheme: RewardScheme, sub_cost: float) -> str:
    """Markdown version of the table + takeaways (committed next to the CSVs, for the PR/report)."""
    models = list(result.optimal)
    summary = {s.policy: s for s in result.summary()}
    lines = [
        "# Robust policy evaluation (generated by `python -m soccer_coach.sim.robust_eval`)",
        "",
        f"Reward `{scheme.value}`, substitution cost {sub_cost}, value at kick-off. "
        "Cell = V^π (regret vs that model's V*).",
        "",
        "| policy | solved on | " + " | ".join(models) + " | mean | worst | max regret |",
        "|---|---|" + "---:|" * (len(models) + 3),
    ]
    for name, info in result.policies.items():
        s = summary[name]
        solved = (
            f"{info.solved_on} w_toy={info.w_toy:.2f}" if info.w_toy is not None else info.solved_on
        )
        cells = " | ".join(
            f"{result.value(name, m):.3f} ({result.optimal[m] - result.value(name, m):.3f})"
            for m in models
        )
        lines.append(
            f"| `{name}` | {solved} | {cells} | {s.mean:.3f} | {s.worst:.3f} | {s.max_regret:.3f} |"
        )
    lines += ["", "V*(s0): " + ", ".join(f"{m} {v:.3f}" for m, v in result.optimal.items()), ""]
    lines += ["## 해석", ""] + [f"- {line}" for line in interpret(result)]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="모델 불확실성 하의 강건 정책: 혼합 모델 π* 평가")
    parser.add_argument("--scheme", choices=[s.value for s in RewardScheme], default="league")
    parser.add_argument("--sub-cost", type=float, default=0.02)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR, help="CSV 저장 폴더")
    args = parser.parse_args(argv)

    scheme = RewardScheme(args.scheme)
    start = time.perf_counter()
    result = robust_evaluate(scheme, args.sub_cost)
    elapsed = time.perf_counter() - start
    print(
        f"강건 정책 평가 | 보상: {scheme.value} | 교체 비용 {args.sub_cost} | "
        f"평가 모델 {', '.join(result.optimal)} | 시작 시점 기대값\n"
    )
    print(format_table(result), end="\n\n")
    print("해석")
    for line in interpret(result):
        print("- " + line)
    write_csv(result.rows, args.out_dir / ROBUST_CSV)
    write_csv(cross_rows(result), args.out_dir / CROSS_CSV)
    (args.out_dir / SUMMARY_MD).write_text(
        format_markdown(result, scheme, args.sub_cost), encoding="utf-8"
    )
    print(f"\n저장: {args.out_dir} ({ROBUST_CSV}, {CROSS_CSV}, {SUMMARY_MD})")
    print(
        f"계산 시간: {elapsed:.1f}초 (풀이 {len(W_TOYS) + len(result.optimal)}회 + 정확 평가 "
        f"{len(result.rows)}회)"
    )


if __name__ == "__main__":
    main()
