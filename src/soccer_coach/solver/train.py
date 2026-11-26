"""Train a learning coach from played matches and print its learning curve.

    python -m soccer_coach.solver.train                          # model-based (default)
    python -m soccer_coach.solver.train --method dqn             # model-free deep Q-learning
    python -m soccer_coach.solver.train --resume                 # continue, more matches

Every match the learner plays is appended to runs/matches.jsonl, together with matches
recorded from the live view (`--record`), and every run learns from that whole history:
the coach keeps improving from its previous matches. The learner only sees match
outcomes; the exact optimum from value iteration (which knows the true model) is printed
next to it as the target, never used for training.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import Action, Policy, State, legal_actions
from soccer_coach.mdp.toy_model import ToyTransitionModel
from soccer_coach.sim.baselines import BASELINES
from soccer_coach.sim.benchmark import policy_index_of
from soccer_coach.sim.history import DEFAULT_PATH, load_matches, record_matches, to_transitions
from soccer_coach.sim.ui import pad, reward_unit
from soccer_coach.solver import dqn
from soccer_coach.solver.encoding import ACTION_INDEX, CurvePoint
from soccer_coach.solver.learned_model import (
    ModelBasedConfig,
    NeuralTransitionModel,
    greedy_index,
    kickoff_value,
    plan_tensor,
    policy_from_index,
    q_of,
    q_tensor,
    toy_probs,
    train_model_based,
)
from soccer_coach.solver.nn import MLP

METHODS = {
    "model": "model-based: 신경망이 5분 뒤 상황을 예측하도록 학습 → value iteration으로 계획",
    "dqn": "model-free: 신경망 Q(s,a)를 경기 결과로 직접 학습 (Deep Q-Network)",
}
DEFAULT_MATCHES = {"model": 20_000, "dqn": 40_000}
Options = Callable[[State], tuple[tuple[Action, float], ...]]


def default_weights(method: str, scheme: RewardScheme | str) -> Path:
    return Path("runs") / f"coach_{method}_{RewardScheme(scheme).value}.npz"


@dataclass
class LoadedCoach:
    method: str
    policy: Policy
    options: Options
    meta: dict[str, str | float]


def _same_sub_cost(meta: dict, sub_cost: float) -> bool:
    """True when the saved weights record no sub_cost or the same one."""
    saved = meta.get("sub_cost")
    return saved is None or abs(float(saved) - sub_cost) < 1e-12


def load_coach(path: str | Path, scheme: RewardScheme, sub_cost: float) -> LoadedCoach:
    """Weights saved by this CLI -> policy plus the coach's own Q estimates."""
    net, meta = MLP.load(path)
    method = str(meta.get("method", ""))
    if str(meta.get("scheme")) != scheme.value:
        raise ValueError(f"{path} was trained for {meta.get('scheme')}, not {scheme.value}")
    if method == "dqn":
        # DQN's Q values already include the substitution cost it was trained with
        if not _same_sub_cost(meta, sub_cost):
            raise ValueError(
                f"{path} was trained with sub_cost {meta.get('sub_cost')}, not {sub_cost}"
            )
        qnet, _ = dqn.QNetwork.load(path)
        return LoadedCoach(method, dqn.greedy_policy(qnet), dqn.advisor(qnet), meta)
    if method == "model":
        model = NeuralTransitionModel(net)
        q = q_tensor(model, scheme, sub_cost)
        policy = policy_from_index(greedy_index(q))

        def options(s: State) -> tuple[tuple[Action, float], ...]:
            row = q_of(q, s)
            qs = [(a, float(row[ACTION_INDEX[a]])) for a in legal_actions(s)]
            return tuple(sorted(qs, key=lambda x: -x[1]))

        return LoadedCoach(method, policy, options, meta)
    raise ValueError(f"{path}: unknown method {method!r}")


def main(argv: Sequence[str] | None = None, out: TextIO = sys.stdout) -> None:
    parser = argparse.ArgumentParser(description="경기 경험으로 코치를 학습한다 (toy 환경)")
    parser.add_argument("--method", choices=list(METHODS), default="model")
    parser.add_argument("--scheme", choices=[s.value for s in RewardScheme], default="league")
    parser.add_argument("--sub-cost", type=float, default=0.02)
    parser.add_argument("--matches", type=int, help="학습에 쓸 경기 수 (model 20000, dqn 40000)")
    parser.add_argument("--rounds", type=int, default=8, help="model: 경기→재학습→재계획 반복 수")
    parser.add_argument(
        "--history", type=Path, default=DEFAULT_PATH, help="이전 경기 기록 (읽고, 새 경기를 추가)"
    )
    parser.add_argument("--no-history", action="store_true", help="이전 경기 기록을 쓰지 않음")
    parser.add_argument("--out", type=Path, help="가중치 저장 경로")
    parser.add_argument("--resume", action="store_true", help="저장된 가중치에서 이어서 학습")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fit-steps", type=int, default=6000, help=argparse.SUPPRESS)
    parser.add_argument("--warmup", type=int, default=2000, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.rounds < 1:
        parser.error("--rounds must be >= 1")
    if args.matches is not None and args.matches < 1:
        parser.error("--matches must be >= 1")
    scheme = RewardScheme(args.scheme)
    method = args.method
    matches = args.matches or DEFAULT_MATCHES[method]
    path = args.out or default_weights(method, scheme)
    env = ToyTransitionModel()
    env_probs = toy_probs(env)
    opt_q = plan_tensor(env_probs, scheme, args.sub_cost)
    optimal = policy_from_index(greedy_index(opt_q))
    opt_value = kickoff_value(opt_q)

    def rule_value(fn: Callable[[State], Action]) -> float:
        idx = policy_index_of(fn)
        return kickoff_value(plan_tensor(env_probs, scheme, args.sub_cost, idx), idx)

    best_name, best_value = max(
        ((n, rule_value(fn)) for n, fn in BASELINES.items()), key=lambda x: x[1]
    )
    use_history = not args.no_history
    past = load_matches(args.history) if use_history and args.history.exists() else []
    history = to_transitions(past, scheme, args.sub_cost)
    start_net: MLP | None = None
    done_before = 0
    if args.resume and path.exists():
        loader = dqn.QNetwork if method == "dqn" else MLP
        start_net, meta = loader.load(path)
        if meta.get("method") != method or meta.get("scheme") != scheme.value:
            parser.error(f"{path} is a {meta.get('method')}/{meta.get('scheme')} coach")
        if method == "dqn" and not _same_sub_cost(meta, args.sub_cost):
            parser.error(
                f"{path} was trained with sub_cost {meta.get('sub_cost')}, not {args.sub_cost}"
            )
        done_before = int(meta.get("matches", 0))

    unit = reward_unit(scheme)
    w = out.write
    w(f"학습 코치 | {METHODS[method]}\n")
    w(f"보상 {scheme.value} | 새로 둘 경기 {matches} | 이전 경기 기록 {len(past)}경기")
    w(" | 이전 가중치에서 이어서 학습\n" if start_net else "\n")
    w(f"목표: MDP 최적 {opt_value:.3f} (모델을 다 아는 경우), ")
    w(f"최고 베이스라인 {best_value:.3f} ({best_name})\n\n")
    cols = (("누적 경기", 10), (unit, 11), ("최적 대비", 12), ("π*와 같은 결정", 16))
    w("".join(pad(name, width, right=True) for name, width in cols) + "\n")

    def report(p: CurvePoint) -> None:
        share = p.value / opt_value
        n = len(past) + p.episodes
        w(f"{n:>10}{p.value:>11.3f}{share:>12.1%}{p.agreement:>16.0%}\n")
        out.flush()

    if method == "model":
        cfg = ModelBasedConfig(
            rounds=args.rounds,
            matches_per_round=max(1, matches // args.rounds),
            fit_steps=args.fit_steps,
            sub_cost=args.sub_cost,
            seed=args.seed,
        )
        result = train_model_based(
            env, scheme, cfg, history=history, net=start_net, optimal=optimal, on_eval=report
        )
        net, final, played = result.model.net, result.curve[-1], result.matches
    else:
        cfg_d = dqn.TrainConfig(
            episodes=matches,
            warmup=args.warmup,
            eval_every=max(1, matches // 10),
            sub_cost=args.sub_cost,
            seed=args.seed,
        )
        qnet = start_net if isinstance(start_net, dqn.QNetwork) else None
        if qnet is not None:
            cfg_d.eps_start = cfg_d.eps_end  # already trained: little exploration
        played = []
        result_d = dqn.train_dqn(
            env,
            scheme,
            cfg_d,
            net=qnet,
            history=history,
            optimal=optimal,
            on_eval=report,
            played=played,
        )
        net, final = result_d.net, result_d.curve[-1]

    net.save(
        path,
        method=method,
        scheme=scheme.value,
        sub_cost=args.sub_cost,
        matches=len(past) + len(played) if use_history else done_before + matches,
        value=final.value,
    )
    if use_history:
        record_matches(args.history, played, coach=f"train-{method}")
        w(f"\n경기 기록 {len(past) + len(played)}경기: {args.history}")
    coach = "learned" if method == "model" else "dqn"
    w(f"\n저장: {path}\n경기 화면: python -m soccer_coach.sim.live --coach {coach}\n")


if __name__ == "__main__":
    main()
