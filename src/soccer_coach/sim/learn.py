"""Watch a coach learn: the same-seed match is replayed, with a learning update after each.

    python -m soccer_coach.sim.learn                       # 3 matches, seed 7, starts untrained
    python -m soccer_coach.sim.learn --matches 5 --speed 3
    python -m soccer_coach.sim.learn --practice 50         # + 50 quick matches between replays
    python -m soccer_coach.sim.learn --fresh               # forget everything, start untrained

Each match: the coach draws every decision from its choice probabilities -> the match
ends -> the network is updated with that match -> the coach re-plans -> the same seed is
played again with the new probabilities. The coach is kept in runs/online/, so the next
run continues where this one stopped.

Replaying only one seed teaches the coach the luck of that one match. `--practice K` adds
K quick matches with other seeds after each replay, so what it learns carries over.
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
    initial_state,
)
from soccer_coach.mdp.toy_model import ToyTransitionModel
from soccer_coach.sim.demo import pad, typical_fatigue
from soccer_coach.sim.live import SIDE_LAYOUT_MIN_WIDTH, parse_score, play
from soccer_coach.sim.pitch import MatchEngine
from soccer_coach.sim.simulate import simulate_match
from soccer_coach.solver.online import (
    DEFAULT_DIR,
    Choice,
    OnlineCoach,
    probability_table,
)
from soccer_coach.solver.value_iteration import evaluate_policy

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


def strength(coach: OnlineCoach, env: ToyTransitionModel) -> float:
    """True expected points of the coach's most likely decisions. Only the toy world can
    tell us this; the coach itself never sees it."""
    values = evaluate_policy(env, coach.greedy_policy(), coach.scheme, coach.sub_cost)
    return values[initial_state()]


def result_text(gf: int, ga: int) -> str:
    return f"{gf}:{ga} " + ("승" if gf > ga else "무" if gf == ga else "패")


def match_summary(
    n: int,
    score: tuple[int, int],
    decisions: Sequence[tuple[State, Action, float]],
    before: dict[str, tuple[Choice, ...]],
    after: dict[str, tuple[Choice, ...]],
    strength_before: float,
    strength_after: float,
    practice: int,
    learned_from: int,
) -> str:
    lines = [f"━━ 같은 seed {n}번째 경기 끝: 우리 {result_text(*score)} ━━"]
    lines.append("이 경기의 결정 (그때의 선택 확률)")
    cells = [f"{s.t * STEP_MINUTES:>2}' {short(a)} {p:.0%}" for s, a, p in decisions]
    for i in range(0, len(cells), 6):
        lines.append("  " + " | ".join(cells[i : i + 6]))
    extra = f" + 연습 {practice}경기" if practice else ""
    lines += [
        f"학습: 이 경기{extra} → 지금까지 {learned_from}경기로 신경망 업데이트 → 재계획",
        "같은 상황에서의 선택 확률 (학습 전 → 후)",
    ]
    for label, choices in after.items():
        old = {c.action: c.probability for c in before[label]}
        parts = [f"{short(c.action)} {old[c.action]:.0%}→{c.probability:.0%}" for c in choices[:3]]
        lines.append("  " + pad(label, 14) + ", ".join(parts))
    lines.append(
        f"코치 실력 (참값 기대승점, 코치는 모름): {strength_before:.3f} → {strength_after:.3f}"
    )
    return "\n".join(lines) + "\n"


def comparison_table(
    columns: Sequence[tuple[str, dict[str, tuple[Choice, ...]], float, str]],
) -> str:
    shown = list(columns) if len(columns) <= 6 else [columns[0], *columns[-5:]]
    head = pad("상황", 14) + "".join(pad(name, COL) for name, _, _, _ in shown)
    lines = ["[같은 seed 경기마다 바뀐 선택] 가장 확률이 높은 결정", head, "-" * len(head)]
    for label in shown[0][1]:
        row = [f"{short(t[label][0].action)} {t[label][0].probability:.0%}" for _, t, _, _ in shown]
        lines.append(pad(label, 14) + "".join(pad(c, COL) for c in row))
    lines.append(pad("실력(참값)", 14) + "".join(pad(f"{v:.3f}", COL) for _, _, v, _ in shown))
    lines.append(pad("그 경기 결과", 14) + "".join(pad(r, COL) for _, _, _, r in shown))
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None, out: TextIO = sys.stdout) -> None:
    parser = argparse.ArgumentParser(description="같은 seed 경기를 반복하며 경기마다 학습하는 코치")
    parser.add_argument("--matches", type=int, default=3, help="같은 seed로 볼 경기 수")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--practice", type=int, default=0, help="경기 사이 다른 seed 연습 경기 수")
    parser.add_argument("--fresh", action="store_true", help="저장된 코치를 지우고 처음부터")
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="코치 저장 위치")
    parser.add_argument("--temperature", type=float, default=0.02, help="낮을수록 확신 있게 고름")
    parser.add_argument("--scheme", choices=[s.value for s in RewardScheme], default="league")
    parser.add_argument("--sub-cost", type=float, default=0.02)
    parser.add_argument("--minute", type=int, default=0)
    parser.add_argument("--score", type=parse_score, default=(0, 0))
    parser.add_argument("--subs", type=int, default=MAX_SUBS)
    parser.add_argument("--speed", type=float, default=2.0)
    parser.add_argument("--pause", type=float, default=8.0, help="경기 사이 요약을 보여줄 초")
    parser.add_argument("--no-anim", action="store_true")
    parser.add_argument("--no-color", action="store_true")
    parser.add_argument("--layout", choices=["auto", "side", "stack"], default="auto")
    args = parser.parse_args(argv)
    if args.minute % STEP_MINUTES or not 0 <= args.minute < N_STEPS * STEP_MINUTES:
        parser.error(f"--minute must be a multiple of {STEP_MINUTES} in [0, 85]")

    scheme = RewardScheme(args.scheme)
    env = ToyTransitionModel()
    settings = {"temperature": args.temperature, "sub_cost": args.sub_cost}
    if args.fresh and args.dir.exists():
        shutil.rmtree(args.dir)
    if (args.dir / "coach.npz").exists():
        coach = OnlineCoach.load(args.dir, scheme, **settings)
        out.write(f"저장된 코치를 이어서 씀: {args.dir} ({len(coach.matches)}경기 학습함)\n")
    else:
        coach = OnlineCoach(scheme, **settings)
        out.write("학습 안 된 코치로 시작: 모든 결정이 같은 결과를 낸다고 믿는 상태\n")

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

    first_label = "학습 전" if not coach.matches else f"{len(coach.matches)}경기 후"
    columns = [(first_label, probability_table(coach), strength(coach, env), "")]
    for i in range(args.matches):
        learned = len(coach.matches)
        decisions: list[tuple[State, Action, float]] = []

        def act(s: State, decisions=decisions) -> Action:
            options = coach.choices(s)
            a = coach.act(s)
            decisions.append((s, a, next(c.probability for c in options if c.action == a)))
            return a

        coach.start_match(args.seed)
        engine = MatchEngine(
            env,
            act,
            seed=args.seed,
            start=start,
            goals=(gf, ga),
            sub_cost=args.sub_cost,
            advisor=coach.advisor,
        )
        frames = list(engine.frames()) if not animate else engine.frames()
        play(
            frames,
            scheme,
            f"학습 코치 · 같은 seed {i + 1}번째",
            animate=animate,
            color=color,
            layout=layout,
            speed=args.speed,
            note=f"선택확률 · 기대{unit}, {learned}경기 학습함",
            out=out,
        )
        score = (engine.goals_for, engine.goals_against)
        before = columns[-1][1]
        coach.learn(engine.trajectory)
        for k in range(args.practice):
            seed = 1_000_000 + 1000 * args.seed + len(coach.matches) + k
            coach.start_match(seed)
            coach.learn(simulate_match(env, coach.act, random.Random(seed)))
        coach.save(args.dir)
        after = probability_table(coach)
        columns.append((f"{len(coach.matches)}경기 후", after, strength(coach, env), ""))
        columns[-2] = (*columns[-2][:3], result_text(*score))
        out.write(
            "\n"
            + match_summary(
                i + 1,
                score,
                decisions,
                before,
                after,
                columns[-2][2],
                columns[-1][2],
                args.practice,
                len(coach.matches),
            )
        )
        out.flush()
        if animate and i < args.matches - 1:
            time.sleep(args.pause)
    out.write("\n" + comparison_table(columns))
    out.write(f"코치 저장: {args.dir} (다음에 실행하면 이어서 학습, --fresh로 초기화)\n")


if __name__ == "__main__":
    main()
