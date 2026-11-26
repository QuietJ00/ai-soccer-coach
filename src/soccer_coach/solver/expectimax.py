"""Depth-limited expectimax with an evaluation function (lecture 2), checked against
backward induction (lecture 5).

    python -m soccer_coach.solver.expectimax    # toy, league, sub_cost 0.02 -> table + results

The coach's decision is a **max node** (``legal_actions``), the next 5 minutes are a **chance
node** (``model.outcomes(s, a)``). Search stops at full time (terminal reward) or when the depth
budget runs out, where an evaluation function ``leaf_value(state)`` stands in for the future:

* ``v_star_leaf(V*)``  -- the exact optimal value; then a depth-1 search is just the Bellman
  backup max_a Q*(s, a), so expectimax picks pi*(s) at every depth.
* ``score_leaf(scheme)`` -- "what if the match ended at the current score" (the terminal reward
  of the current score difference), the classic hand-made evaluation function.

The (state, depth) transposition table turns the tree into a DAG: with depth = steps left it is
exactly backward induction, i.e. value iteration = memoised full-depth expectimax.

Results (committed, small) go to ``src/soccer_coach/sim/results/``:
  expectimax_depth.csv / .md   pi*-agreement and mean regret per depth x evaluation function
  expectimax_tree_70m.json     the depth-1 tree at 70', 0:1, 3 subs left (for the lecture-2 figure)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from soccer_coach.mdp.reward import RewardScheme, step_reward, terminal_reward
from soccer_coach.mdp.spaces import (
    N_STEPS,
    STEP_MINUTES,
    Action,
    Fatigue,
    Policy,
    State,
    Values,
    all_states,
    legal_actions,
)
from soccer_coach.mdp.toy_model import ToyTransitionModel
from soccer_coach.mdp.transition import TransitionModel
from soccer_coach.solver.value_iteration import _EPS, action_preference, q_value, solve

LeafValue = Callable[[State], float]
Table = dict[tuple[State, int], tuple[float, Action | None]]

RESULTS_DIR = Path(__file__).resolve().parents[1] / "sim" / "results"
DEPTH_CSV = "expectimax_depth.csv"
DEPTH_MD = "expectimax_depth.md"
TREE_JSON = "expectimax_tree_70m.json"
CSV_FIELDS = ("leaf", "depth", "n_states", "match_rate", "mean_regret", "max_regret")
DEPTHS: tuple[int, ...] = (1, 2, 3)
N_SAMPLES = 200
SEED = 0
LEAF_KO = {"v_star": "V* (정확한 값)", "score": "현재 점수로 종료 (휴리스틱)"}


def v_star_leaf(values: Values) -> LeafValue:
    """Evaluation function = the exact optimal value V*(s) from value iteration."""
    return values.__getitem__


def score_leaf(scheme: RewardScheme | str) -> LeafValue:
    """Evaluation function = terminal reward if the match ended now at the current score."""
    scheme = RewardScheme(scheme)
    return lambda s: terminal_reward(s.score_diff, scheme)


def expectimax(
    model: TransitionModel,
    state: State,
    depth: int,
    leaf_value: LeafValue,
    scheme: RewardScheme | str,
    sub_cost: float = 0.0,
    table: Table | None = None,
) -> tuple[float, Action | None]:
    """Value and best action of a depth-limited expectimax search from ``state``.

    ``depth`` = number of coach decisions (max-node layers) to expand. Terminal states return
    the terminal reward (action None); at depth 0 the evaluation ``leaf_value`` is used (action
    None). The substitution cost is a step reward, exactly as in ``value_iteration.q_value``,
    and ties are broken the same way as ``solve`` (BALANCED, no substitution first).

    ``table`` is an optional transposition table keyed by (state, depth); share it between
    calls only while ``model``, ``leaf_value``, ``scheme`` and ``sub_cost`` stay the same.
    """
    if depth < 0:
        raise ValueError("depth must be >= 0")
    scheme = RewardScheme(scheme)
    memo: Table = {} if table is None else table

    def search(s: State, d: int) -> tuple[float, Action | None]:
        if s.is_terminal:
            return terminal_reward(s.score_diff, scheme), None
        if d == 0:
            return leaf_value(s), None
        d = min(d, N_STEPS - s.t)  # deeper than full time is the same search: share the entry
        key = (s, d)
        if key in memo:
            return memo[key]
        best_q, best_a = float("-inf"), None
        for a in sorted(legal_actions(s), key=action_preference):  # max node
            q = step_reward(a, sub_cost) + sum(  # chance node
                p * search(nxt, d - 1)[0] for nxt, p in model.outcomes(s, a)
            )
            if q > best_q + _EPS:
                best_q, best_a = q, a
        memo[key] = (best_q, best_a)
        return best_q, best_a

    return search(state, depth)


def sample_states(n: int = N_SAMPLES, seed: int = SEED) -> list[State]:
    """Fixed-seed sample of non-terminal states (sorted for a stable order)."""
    pool = [s for s in all_states() if not s.is_terminal]
    return sorted(random.Random(seed).sample(pool, min(n, len(pool))))


@dataclass(frozen=True)
class DepthRow:
    leaf: str  # "v_star" | "score"
    depth: int
    n_states: int
    match_rate: float  # fraction of states where the expectimax action == pi*(s)
    mean_regret: float  # mean of Q*(s, pi*(s)) - Q*(s, a_expectimax)
    max_regret: float


def depth_study(
    model: TransitionModel,
    scheme: RewardScheme | str = RewardScheme.LEAGUE,
    sub_cost: float = 0.02,
    states: Sequence[State] | None = None,
    depths: Sequence[int] = DEPTHS,
    solution: tuple[Values, Policy] | None = None,
) -> list[DepthRow]:
    """pi*-agreement and regret of depth-limited expectimax for every (leaf, depth)."""
    scheme = RewardScheme(scheme)
    if any(d < 1 for d in depths):
        raise ValueError("depth_study needs depths >= 1 (depth 0 returns no action)")
    states = list(states) if states is not None else sample_states()
    if not states:
        raise ValueError("depth_study needs at least one state")
    if any(s.is_terminal for s in states):
        raise ValueError("depth_study states must be non-terminal")
    values, policy = solution if solution is not None else solve(model, scheme, sub_cost)
    leaves = {"v_star": v_star_leaf(values), "score": score_leaf(scheme)}
    rows = []
    for name, leaf in leaves.items():
        table: Table = {}
        for depth in depths:
            regrets, matches = [], 0
            for s in states:
                _, a = expectimax(model, s, depth, leaf, scheme, sub_cost, table)
                matches += a == policy[s]
                best = q_value(model, values, s, policy[s], sub_cost)
                regrets.append(max(0.0, best - q_value(model, values, s, a, sub_cost)))
            rows.append(
                DepthRow(
                    name,
                    depth,
                    len(states),
                    matches / len(states),
                    sum(regrets) / len(regrets),
                    max(regrets),
                )
            )
    return rows


def representative_state() -> State:
    """70', down 0:1, 3 subs left, even numbers, tired legs (as in the demo's policy table)."""
    return State(t=70 // STEP_MINUTES, score_diff=-1, subs_left=3, man_adv=0, fatigue=Fatigue.HIGH)


def _state_dict(s: State) -> dict:
    return {
        "t": s.t,
        "minute": s.t * STEP_MINUTES,
        "score_diff": s.score_diff,
        "subs_left": s.subs_left,
        "man_adv": s.man_adv,
        "fatigue": s.fatigue.name,
    }


def _action_dict(a: Action | None) -> dict | None:
    return None if a is None else {"stance": a.stance.name, "sub": a.sub.name}


def depth1_tree(
    model: TransitionModel,
    state: State,
    values: Values,
    scheme: RewardScheme | str,
    sub_cost: float,
) -> dict:
    """Depth-1 expectimax tree at ``state``: every action x every outcome (prob, values).

    Each outcome carries both leaf evaluations (``v_star`` and ``score``); each action its
    step reward and the chance-node value under both (``q_v_star`` = Q*(s, a)).
    """
    scheme = RewardScheme(scheme)
    v_leaf, s_leaf = v_star_leaf(values), score_leaf(scheme)

    def leaf(nxt: State, f: LeafValue) -> float:
        return terminal_reward(nxt.score_diff, scheme) if nxt.is_terminal else f(nxt)

    actions = []
    best: dict[str, tuple[float, Action | None]] = {
        "v_star": (float("-inf"), None),
        "score": (float("-inf"), None),
    }
    for a in sorted(legal_actions(state), key=action_preference):
        r = step_reward(a, sub_cost)
        raw = model.outcomes(state, a)  # once per action; same sums as expectimax(depth=1)
        for name, f in (("v_star", v_leaf), ("score", s_leaf)):
            q = r + sum(p * leaf(nxt, f) for nxt, p in raw)
            if q > best[name][0] + _EPS:
                best[name] = (q, a)
        outs = sorted(raw, key=lambda o: -o[1])
        children = [
            {
                "state": _state_dict(nxt),
                "prob": p,
                "v_star": leaf(nxt, v_leaf),
                "score": leaf(nxt, s_leaf),
            }
            for nxt, p in outs
        ]
        actions.append(
            {
                "action": _action_dict(a),
                "step_reward": r,
                "q_v_star": r + sum(c["prob"] * c["v_star"] for c in children),
                "q_score": r + sum(c["prob"] * c["score"] for c in children),
                "outcomes": children,
            }
        )
    return {
        "state": _state_dict(state),
        "scheme": scheme.value,
        "sub_cost": sub_cost,
        "depth": 1,
        "best": {k: {"value": v, "action": _action_dict(a)} for k, (v, a) in best.items()},
        "v_star": values[state],
        "actions": actions,
    }


def write_csv(rows: Sequence[DepthRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(CSV_FIELDS)
        for r in rows:
            w.writerow(
                [
                    r.leaf,
                    r.depth,
                    r.n_states,
                    f"{r.match_rate:.4f}",
                    f"{r.mean_regret:.6f}",
                    f"{r.max_regret:.6f}",
                ]
            )


def format_table(rows: Sequence[DepthRow]) -> str:
    """Markdown table (also printed to the terminal)."""
    lines = [
        "| 평가 함수 | 깊이 | 상태 수 | π* 일치율 | 평균 regret | 최대 regret |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {LEAF_KO[r.leaf]} | {r.depth} | {r.n_states} | {r.match_rate:.1%} | "
            f"{r.mean_regret:.5f} | {r.max_regret:.5f} |"
        )
    return "\n".join(lines)


def interpret(rows: Sequence[DepthRow]) -> list[str]:
    v_rows = [r for r in rows if r.leaf == "v_star"]
    s_rows = [r for r in rows if r.leaf == "score"]
    lines = []
    if v_rows:
        exact = all(r.match_rate == 1.0 and r.max_regret < 1e-9 for r in v_rows)
        lines.append(
            "잎을 V*로 평가하면 깊이와 상관없이 "
            + ("항상 π*와 같은 행동을 고른다 (regret 0)." if exact else "π*와 다른 행동이 나왔다.")
        )
    if s_rows:
        trend = ", ".join(
            f"깊이 {r.depth}: 일치 {r.match_rate:.1%} / regret {r.mean_regret:.4f}" for r in s_rows
        )
        lines.append(f"'현재 점수로 종료' 휴리스틱: {trend}.")
    lines.append(
        "backward induction = 메모이제이션한 전체 깊이 expectimax: 깊이가 남은 스텝 수에 "
        "닿으면 평가 함수가 쓰이지 않아 어떤 휴리스틱이든 V*와 같아진다."
    )
    return lines


def format_markdown(
    rows: Sequence[DepthRow], tree: dict, scheme: RewardScheme, sub_cost: float, seed: int
) -> str:
    n = rows[0].n_states if rows else 0
    best = tree["best"]
    lines = [
        "# Depth-limited expectimax vs backward induction "
        "(generated by `python -m soccer_coach.solver.expectimax`)",
        "",
        f"toy model, reward `{scheme.value}`, substitution cost {sub_cost}, "
        f"{n} non-terminal states sampled with seed {seed}. "
        "regret = Q*(s, π*(s)) − Q*(s, a_expectimax).",
        "",
        format_table(rows),
        "",
        "## 해석",
        "",
    ]
    lines += [f"- {line}" for line in interpret(rows)]
    st = tree["state"]
    lines += [
        "",
        f"## 대표 상황 ({st['minute']}분, 점수차 {st['score_diff']}, 교체 {st['subs_left']}장, "
        f"피로 {st['fatigue']}) — 깊이 1 트리는 `{TREE_JSON}`",
        "",
        "| 행동 (stance / sub) | Q* (V* 잎) | Q (점수 잎) |",
        "|---|---:|---:|",
    ]
    for a in tree["actions"]:
        lines.append(
            f"| {a['action']['stance']} / {a['action']['sub']} | "
            f"{a['q_v_star']:.4f} | {a['q_score']:.4f} |"
        )
    lines += [
        "",
        "선택: V* 잎 → "
        + f"{best['v_star']['action']['stance']} / {best['v_star']['action']['sub']}, "
        + "점수 잎 → "
        + f"{best['score']['action']['stance']} / {best['score']['action']['sub']}.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="깊이 제한 expectimax vs backward induction")
    parser.add_argument("--scheme", choices=[s.value for s in RewardScheme], default="league")
    parser.add_argument("--sub-cost", type=float, default=0.02)
    parser.add_argument("--n", type=int, default=N_SAMPLES, help="표본 상태 수")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    scheme = RewardScheme(args.scheme)
    model = ToyTransitionModel()
    start = time.perf_counter()
    solution = solve(model, scheme, args.sub_cost)
    rows = depth_study(
        model, scheme, args.sub_cost, sample_states(args.n, args.seed), solution=solution
    )
    tree = depth1_tree(model, representative_state(), solution[0], scheme, args.sub_cost)
    elapsed = time.perf_counter() - start

    print(f"깊이 제한 expectimax | toy | 보상 {scheme.value} | 교체 비용 {args.sub_cost}\n")
    print(format_table(rows), end="\n\n")
    for line in interpret(rows):
        print("- " + line)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.out_dir / DEPTH_CSV)
    (args.out_dir / DEPTH_MD).write_text(
        format_markdown(rows, tree, scheme, args.sub_cost, args.seed), encoding="utf-8"
    )
    (args.out_dir / TREE_JSON).write_text(
        json.dumps(tree, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(f"\n저장: {args.out_dir} ({DEPTH_CSV}, {DEPTH_MD}, {TREE_JSON})")
    print(f"계산 시간: {elapsed:.1f}초")


if __name__ == "__main__":
    main()
