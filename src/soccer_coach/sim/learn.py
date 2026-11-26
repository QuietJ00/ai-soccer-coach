"""Watch a coach learn, match by match, against random opponents it knows nothing about.

    python -m soccer_coach.sim.learn --fresh                  # toy-model prior, 3 matches
    python -m soccer_coach.sim.learn --fresh --prior none     # knows nothing at the start
    python -m soccer_coach.sim.learn --matches 5 --speed 3    # continue, 5 more matches
    python -m soccer_coach.sim.learn --practice 100           # + 100 quick matches in between
    python -m soccer_coach.sim.learn --same-seed              # replay one match and opponent

Each match: a new opponent is drawn at random (attack strength, counter-attacks, pressing
when behind, how fast we tire...) and kept hidden from the coach. Every 5 minutes the coach
takes the decision with the highest expected points according to what it has learned so
far (sometimes it explores another one). When the match ends, its outcome probabilities are
updated from what happened, the coach re-plans, and the next match begins. After each match
the opponent is revealed to the viewer, with how the coach's probabilities changed and how
good the coach now is against 40 opponents it has never played.

By default the coach starts from prior knowledge (the toy model, `--prior`) and learns only
a correction to it: with few matches it plays like the prior, and its own experience takes
over as matches accumulate. `--prior none` starts from nothing, which with a few hundred
matches learns too little to beat "never change anything" (see #61).

The coach is kept in runs/online/, so the next run continues where this one stopped
(including its prior; `--prior` only applies to a new coach).
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import (
    MAX_SUBS,
    N_STEPS,
    STEP_MINUTES,
    Action,
    State,
    SubType,
    clip_score_diff,
)
from soccer_coach.mdp.toy_model import ToyTransitionModel
from soccer_coach.sim.baselines import chase_or_protect
from soccer_coach.sim.benchmark import Benchmark, policy_index_of
from soccer_coach.sim.demo import pad, typical_fatigue
from soccer_coach.sim.live import SIDE_LAYOUT_MIN_WIDTH, parse_score, play
from soccer_coach.sim.models import MODEL_KO, MODEL_NAMES, load_model
from soccer_coach.sim.opponents import Opponent, random_opponent
from soccer_coach.sim.pitch import MatchEngine
from soccer_coach.sim.simulate import simulate_match
from soccer_coach.solver.online import DEFAULT_DIR, REFERENCE_STATES, OnlineCoach

STANCE_SHORT = {"DEFENSIVE": "수비", "BALANCED": "균형", "ATTACKING": "공격"}
SUB_SHORT = {
    SubType.NONE: "",
    SubType.LIKE_FOR_LIKE: "+교체",
    SubType.ATTACKING: "+공격수",
    SubType.DEFENSIVE: "+수비수",
}
COL = 15


def short(a: Action) -> str:
    return STANCE_SHORT[a.stance.name] + SUB_SHORT[a.sub]


def result_text(gf: int, ga: int) -> str:
    return f"{gf}:{ga} " + ("승" if gf > ga else "무" if gf == ga else "패")


Belief = dict[str, tuple[Action, float, float, float]]  # best action, Q, P(score), P(concede)


def beliefs(coach: OnlineCoach) -> Belief:
    """The coach's best decision in each reference situation and what it expects from it."""
    out: Belief = {}
    for label, s in REFERENCE_STATES:
        best = coach.choices(s)[0]
        p_for, p_against = coach.outcome_probs(s, best.action)
        out[label] = (best.action, best.q, p_for, p_against)
    return out


def match_summary(
    n: int,
    score: tuple[int, int],
    opponent: Opponent,
    decisions: Sequence[tuple[State, Action, bool]],
    before: Belief,
    after: Belief,
    level: tuple[float, float],
    refs: tuple[float, float],
    practice: int,
    learned: int,
) -> str:
    lines = [
        f"━━ {n}번째 경기 끝: 우리 {result_text(*score)} ━━",
        f"상대 공개 (코치는 몰랐음): {opponent.describe()}",
        "코치의 결정 (* = 탐색으로 다른 선택을 시도)",
    ]
    cells = [f"{s.t * STEP_MINUTES:>2}' {short(a)}{'*' if x else ''}" for s, a, x in decisions]
    for i in range(0, len(cells), 6):
        lines.append("  " + " | ".join(cells[i : i + 6]))
    extra = f" + 연습 {practice}경기" if practice else ""
    lines += [
        f"학습: 이 경기{extra} 결과로 확률 수정 (지금까지 {learned}경기) → 재계획",
        "코치가 믿는 확률 (최선의 결정 기준, 다음 5분 득점 / 실점)",
    ]
    for label, (a, _, pf, pa) in after.items():
        a0, _, pf0, pa0 = before[label]
        change = f"{short(a0)} → {short(a)}" if a0 != a else short(a)
        probs = f"득점 {pf0:.1%}→{pf:.1%}  실점 {pa0:.1%}→{pa:.1%}"
        lines.append("  " + pad(label, 14) + pad(change, 18) + probs)
    oracle, rule = refs
    lines.append(
        f"코치 실력 (처음 보는 상대 40팀 평균 기대승점): {level[0]:.3f} → {level[1]:.3f}"
        f"   [고정 규칙 {rule:.3f} / 상대를 다 아는 최적 {oracle:.3f}]"
    )
    return "\n".join(lines) + "\n"


def progress_table(rows: Sequence[tuple[str, str, str, float]]) -> str:
    head = pad("", 10) + pad("결과", 10) + pad("코치 실력", 12) + "상대"
    lines = ["[경기별 학습 기록]", head, "-" * 72]
    for name, res, opp, level in rows:
        lines.append(pad(name, 10) + pad(res, 10) + pad(f"{level:.3f}", 12) + opp)
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None, out: TextIO = sys.stdout) -> None:
    parser = argparse.ArgumentParser(description="랜덤 상대와 경기하며 경기마다 학습하는 코치")
    parser.add_argument("--matches", type=int, default=3, help="화면으로 볼 경기 수")
    parser.add_argument("--practice", type=int, default=0, help="경기 사이 빠른 연습 경기 수")
    parser.add_argument("--seed", type=int, default=7, help="상대·경기 생성 시드")
    parser.add_argument("--same-seed", action="store_true", help="같은 상대·같은 seed 반복")
    parser.add_argument("--fresh", action="store_true", help="저장된 코치를 지우고 처음부터")
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="코치 저장 위치")
    parser.add_argument("--explore", type=float, default=0.1, help="경험이 쌓인 뒤 탐색 비율")
    parser.add_argument(
        "--prior",
        choices=["none", *MODEL_NAMES],
        default="toy",
        help="새 코치의 사전지식 (none = 아무것도 모르는 상태에서 시작)",
    )
    parser.add_argument("--scheme", choices=[s.value for s in RewardScheme], default="league")
    parser.add_argument("--sub-cost", type=float, default=0.02)
    parser.add_argument("--minute", type=int, default=0)
    parser.add_argument("--score", type=parse_score, default=(0, 0))
    parser.add_argument("--subs", type=int, default=MAX_SUBS)
    parser.add_argument("--speed", type=float, default=2.0)
    parser.add_argument("--pause", type=float, default=10.0, help="경기 사이 요약을 보여줄 초")
    parser.add_argument("--no-anim", action="store_true")
    parser.add_argument("--no-color", action="store_true")
    parser.add_argument("--layout", choices=["auto", "side", "stack"], default="auto")
    args = parser.parse_args(argv)
    if args.minute % STEP_MINUTES or not 0 <= args.minute < N_STEPS * STEP_MINUTES:
        parser.error(f"--minute must be a multiple of {STEP_MINUTES} in [0, 85]")
    if not 0 <= args.subs <= MAX_SUBS:
        parser.error(f"--subs must be in [0, {MAX_SUBS}]")

    scheme = RewardScheme(args.scheme)
    settings = {"explore": args.explore, "sub_cost": args.sub_cost}
    if args.fresh and args.dir.exists():
        shutil.rmtree(args.dir)
    coach = None
    if (args.dir / "coach.npz").exists():
        try:
            coach = OnlineCoach.load(args.dir, scheme, **settings)
            out.write(f"저장된 코치를 이어서 씀: {args.dir} ({len(coach.matches)}경기 학습함)\n")
        except ValueError as e:
            old = args.dir.with_name(args.dir.name + ".old")
            shutil.rmtree(old, ignore_errors=True)
            args.dir.rename(old)
            out.write(f"저장된 코치를 쓸 수 없음 ({e}). {old}로 옮기고 새로 시작\n")
    if coach is None:
        if args.prior == "none":
            coach = OnlineCoach(scheme, **settings)
            out.write("학습 안 된 코치로 시작: 어떤 결정이든 결과가 같다고 믿는 상태\n")
        else:
            coach = OnlineCoach.with_prior(scheme, load_model(args.prior), **settings)
            out.write(f"사전지식({MODEL_KO[args.prior]})에서 시작: 경기마다 그 예측을 보정함\n")
    bench = Benchmark(scheme, args.sub_cost)
    refs = (bench.oracle(), bench.value(policy_index_of(chase_or_protect)))

    tty = out.isatty()
    animate, color = tty and not args.no_anim, tty and not args.no_color
    layout = args.layout
    if layout == "auto":
        wide = shutil.get_terminal_size().columns >= SIDE_LAYOUT_MIN_WIDTH
        layout = "side" if wide or not tty else "stack"
    t = args.minute // STEP_MINUTES
    gf, ga = args.score
    start = State(t, clip_score_diff(gf - ga), args.subs, 0, typical_fatigue(t))
    unit = "승점" if scheme is RewardScheme.LEAGUE else "보상"
    level = bench.value(coach.policy_index())
    rows = [("학습 전" if not coach.matches else f"{len(coach.matches)}경기", "", "", level)]
    opp_rng = random.Random(f"opponents-{args.seed}-{len(coach.matches)}")
    fixed_opponent = random_opponent(opp_rng)

    for i in range(args.matches):
        opponent = fixed_opponent if args.same_seed else random_opponent(opp_rng)
        env = ToyTransitionModel(opponent.params())
        match_seed = args.seed if args.same_seed else args.seed * 100_003 + len(coach.matches)
        decisions: list[tuple[State, Action, bool]] = []

        def act(s: State, decisions=decisions) -> Action:
            a, explored = coach.decide(s)
            decisions.append((s, a, explored))  # ties between best decisions are not '*'
            return a

        coach.start_match(match_seed)
        engine = MatchEngine(
            env,
            act,
            seed=match_seed,
            start=start,
            goals=(gf, ga),
            sub_cost=args.sub_cost,
            advisor=coach.advisor,
        )
        learned = len(coach.matches)
        play(
            engine.frames() if animate else list(engine.frames()),
            scheme,
            f"학습 코치 · {i + 1}번째 경기 (상대 비공개)",
            animate=animate,
            color=color,
            layout=layout,
            speed=args.speed,
            note=f"선택확률 · 기대{unit}, {learned}경기 학습함",
            out=out,
        )
        score = (engine.goals_for, engine.goals_against)
        before = beliefs(coach)
        coach.learn(engine.trajectory)
        for _ in range(args.practice):
            seed = 7_000_000 + 1000 * args.seed + len(coach.matches)
            practice_env = ToyTransitionModel(random_opponent(opp_rng).params())
            coach.start_match(seed)
            coach.learn(simulate_match(practice_env, coach.act, random.Random(seed)))
        coach.save(args.dir)
        new_level = bench.value(coach.policy_index())
        out.write(
            "\n"
            + match_summary(
                i + 1,
                score,
                opponent,
                decisions,
                before,
                beliefs(coach),
                (level, new_level),
                refs,
                args.practice,
                len(coach.matches),
            )
        )
        attack = f"공격 x{opponent.attack_them:.2f}"
        rows.append((f"{i + 1}번째", result_text(*score), attack, new_level))
        level = new_level
        out.flush()
        if animate and i < args.matches - 1:
            time.sleep(args.pause)
    out.write("\n" + progress_table(rows))
    out.write(f"코치 저장: {args.dir} (다음에 실행하면 이어서 학습, --fresh로 초기화)\n")


if __name__ == "__main__":
    main()
