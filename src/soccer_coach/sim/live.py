"""FM-style live match view in the terminal: a tiled pitch plus the coach's reasoning.

    python -m soccer_coach.sim.live                        # full match, MDP coach
    python -m soccer_coach.sim.live --speed 3 --seed 7     # faster, another match
    python -m soccer_coach.sim.live --minute 60 --score 0-1 --subs 2
    python -m soccer_coach.sim.live --coach chase_or_protect
    python -m soccer_coach.sim.live --coach learned --record   # learned coach, save the match

Blue = us (attacking ->), red = them, yellow = ball carrier, dim number = tired player.
The right panel shows the coach's decision for the current 5 minutes and the Q-values of
the alternatives: from the solved MDP, or the learned coach's own estimates
(`--coach learned` / `dqn`, trained with `python -m soccer_coach.solver.train`).
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TextIO

from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import MAX_SUBS, N_STEPS, STEP_MINUTES, State, clip_score_diff
from soccer_coach.sim.baselines import BASELINES
from soccer_coach.sim.demo import BASELINE_KO, FATIGUE_KO, describe, pad, typical_fatigue
from soccer_coach.sim.history import DEFAULT_PATH, record_match
from soccer_coach.sim.models import DEFAULT_MODEL, MODEL_NAMES, load_model
from soccer_coach.sim.pitch import COLS, GOAL_ROWS, ROWS, US, Frame, MatchEngine
from soccer_coach.solver.value_iteration import solve

LEARNED = {"learned": "model", "dqn": "dqn"}  # --coach name -> training method

CELL = 3
PANEL_WIDTH = 42
SIDE_LAYOUT_MIN_WIDTH = 1 + COLS * CELL + 2 + 2 + PANEL_WIDTH
LOG_LINES = 4

RESET = "\x1b[0m"
GRASS = ("\x1b[48;5;28m", "\x1b[48;5;34m")
BOX = ("\x1b[48;5;29m", "\x1b[48;5;35m")
LINE_FG = "\x1b[38;5;151m"
BORDER = "\x1b[48;5;238m"
GOAL = "\x1b[48;5;255m"
US_BG, US_GK_BG = "\x1b[48;5;27m", "\x1b[48;5;39m"
THEM_BG, THEM_GK_BG = "\x1b[48;5;160m", "\x1b[48;5;208m"
CARRIER = "\x1b[48;5;220m\x1b[38;5;16m\x1b[1m"
PLAYER_FG = "\x1b[38;5;231m\x1b[1m"
TIRED_FG = "\x1b[38;5;250m"
BALL = "\x1b[38;5;226m\x1b[1m"
BANNER = "\x1b[48;5;220m\x1b[38;5;16m\x1b[1m"
DIM = "\x1b[2m"


def _in_box(col: int, row: int) -> bool:
    return (col <= 3 or col >= COLS - 4) and 3 <= row <= ROWS - 4


def render_pitch(frame: Frame, color: bool = True) -> list[str]:
    tokens = {(t.col, t.row): t for t in frame.tokens}
    edge = (BORDER + " " * (COLS * CELL) + RESET) if color else "-" * (COLS * CELL)
    corner = (BORDER + " " + RESET) if color else "+"
    lines = [corner + edge + corner]
    for row in range(ROWS):
        side_char = (GOAL + " " + RESET if color else "#") if row in GOAL_ROWS else None
        side = side_char or (BORDER + " " + RESET if color else "|")
        cells = [_cell(col, row, tokens.get((col, row)), frame.ball, color) for col in range(COLS)]
        lines.append(side + "".join(cells) + side)
    lines.append(corner + edge + corner)
    return lines


def _cell(col: int, row: int, token, ball: tuple[int, int], color: bool) -> str:
    if token is not None:
        if not color:
            mark = "*" if token.has_ball else ">" if token.side == US else "<"
            return f"{token.number:>2}{mark}"
        if token.has_ball:
            style = CARRIER
        else:
            keeper = token.role == "GK"
            bg = (
                (US_GK_BG if keeper else US_BG)
                if token.side == US
                else (THEM_GK_BG if keeper else THEM_BG)
            )
            style = bg + (TIRED_FG if token.tired else PLAYER_FG)
        return style + f"{token.number:^3}" + RESET
    halfway = col == COLS // 2
    if not color:
        return " o " if (col, row) == ball else " : " if halfway else " . "
    bg = (BOX if _in_box(col, row) else GRASS)[(col + row) % 2]
    if (col, row) == ball:
        return bg + BALL + " o " + RESET
    return bg + (LINE_FG + " : " if halfway else "   ") + RESET


def render_panel(
    frame: Frame, scheme: RewardScheme, coach_name: str, color: bool, note: str = ""
) -> list[str]:
    s = frame.state
    unit = "기대승점" if scheme is RewardScheme.LEAGUE else "기대보상"
    ours = sum(t.side == US for t in frame.tokens)
    theirs = len(frame.tokens) - ours
    lines = [
        f"우리 {frame.goals_for} : {frame.goals_against} 상대      {frame.minute}'",
        "-" * PANEL_WIDTH,
        f"{ours} vs {theirs} | 교체 {s.subs_left}장 남음 | 피로 {FATIGUE_KO[s.fatigue]}",
        "",
    ]
    if frame.final:
        lines += ["[경기 종료]", f"MDP 상태: 점수차 {s.score_diff:+d}", ""]
    else:
        start = s.t * STEP_MINUTES
        lines.append(f"[코치: {coach_name}] {start}'~{start + STEP_MINUTES}'")
        shown = list(frame.options[:3])
        if frame.action is not None and all(o[0] != frame.action for o in shown):
            shown += [o for o in frame.options if o[0] == frame.action]
        for option in shown:
            a, q = option[0], option[1]
            mark = ">" if a == frame.action else " "
            prob = f"{option[2]:>4.0%}  " if len(option) == 3 else ""
            lines.append(f" {mark} " + pad(describe(a), 28) + prob + f"{q:.2f}")
        if not shown and frame.action is not None:
            lines.append(" > " + describe(frame.action))
        lines.append(f"   ({note or unit + ' = 지금부터 경기 끝까지의 기대값'})")
        lines.append(f"포메이션 {frame.formation}")
    total_shots = frame.shots
    lines += [
        "",
        f"점유율  {frame.possession:.0%} : {1 - frame.possession:.0%}",
        f"슈팅    {total_shots[0]} : {total_shots[1]}",
    ]
    if frame.banner:
        text = f" {frame.banner} "
        lines.insert(1, (BANNER + text + RESET) if color else f"*** {frame.banner} ***")
    return lines


def render(
    frame: Frame,
    scheme: RewardScheme,
    coach_name: str = "MDP",
    color: bool = True,
    layout: str = "side",
    note: str = "",
) -> str:
    pitch = render_pitch(frame, color)
    panel = render_panel(frame, scheme, coach_name, color, note)
    head = "  우리(파랑) 공격 방향 →" + " " * 20 + f"{'경기 종료' if frame.final else '중계'}"
    pitch_width = 2 + COLS * CELL
    if layout == "side":
        body = [p + "  " + (panel[i] if i < len(panel) else "") for i, p in enumerate(pitch)]
        body += [" " * pitch_width + "  " + line for line in panel[len(pitch) :]]
    else:
        body = pitch + [""] + panel
    log = list(frame.log[-LOG_LINES:])
    log += [""] * (LOG_LINES - len(log))
    commentary = f"  ▶ {frame.commentary}" if frame.commentary else ""
    tail = ["", commentary, "-" * pitch_width] + [f"  {line}" for line in log]
    return "\n".join([head, *body, *tail])


def play(
    frames: Iterable[Frame],
    scheme: RewardScheme,
    coach_name: str,
    *,
    animate: bool,
    color: bool,
    layout: str,
    speed: float = 1.0,
    note: str = "",
    out: TextIO = sys.stdout,
) -> None:
    """Animate in place, or (animate=False) print one frame per decision, goal and red card."""
    tick = 0.35 / max(speed, 0.01)
    if not animate:
        for f in frames:
            if f.decision or f.banner or f.final:
                out.write(render(f, scheme, coach_name, color, layout, note) + "\n\n")
        return
    out.write("\x1b[?25l\x1b[2J")
    try:
        for f in frames:
            screen = render(f, scheme, coach_name, color, layout, note)
            out.write("\x1b[H" + screen.replace("\n", "\x1b[K\n") + "\x1b[K\x1b[J")
            out.flush()
            time.sleep(tick * (6 if f.banner else 2 if f.decision else 1))
    finally:
        out.write("\x1b[?25h\n")
        out.flush()


def parse_score(text: str) -> tuple[int, int]:
    try:
        ours, theirs = (int(x) for x in text.split("-"))
    except ValueError as e:
        raise argparse.ArgumentTypeError("score must look like 1-0") from e
    if ours < 0 or theirs < 0:
        raise argparse.ArgumentTypeError("goals cannot be negative")
    return ours, theirs


def main(argv: Sequence[str] | None = None, out: TextIO = sys.stdout) -> None:
    parser = argparse.ArgumentParser(description="FM 스타일 실시간 경기 화면")
    parser.add_argument("--model", choices=MODEL_NAMES, default=DEFAULT_MODEL, help="전이 모델")
    parser.add_argument("--scheme", choices=[s.value for s in RewardScheme], default="league")
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--sub-cost", type=float, default=0.02)
    parser.add_argument("--coach", choices=["mdp", *LEARNED, *BASELINES], default="mdp")
    parser.add_argument("--weights", type=Path, help="학습 코치 가중치 (기본 runs/coach_*.npz)")
    parser.add_argument(
        "--record",
        type=Path,
        nargs="?",
        const=DEFAULT_PATH,
        help=f"경기를 기록해 학습 데이터로 쓴다 (기본 {DEFAULT_PATH})",
    )
    parser.add_argument("--minute", type=int, default=0, help="시작 분 (5의 배수)")
    parser.add_argument("--score", type=parse_score, default=(0, 0), help="시작 스코어, 예: 0-1")
    parser.add_argument("--subs", type=int, default=MAX_SUBS, help="남은 교체 수")
    parser.add_argument("--speed", type=float, default=1.0, help="재생 속도 배수")
    parser.add_argument("--no-anim", action="store_true", help="애니메이션 없이 주요 장면만 출력")
    parser.add_argument("--no-color", action="store_true")
    parser.add_argument("--layout", choices=["auto", "side", "stack"], default="auto")
    args = parser.parse_args(argv)

    if args.minute % STEP_MINUTES or not 0 <= args.minute < N_STEPS * STEP_MINUTES:
        parser.error(f"--minute must be a multiple of {STEP_MINUTES} in [0, 85]")
    if not 0 <= args.subs <= MAX_SUBS:
        parser.error(f"--subs must be in [0, {MAX_SUBS}]")

    tty = out.isatty()
    layout = args.layout
    if layout == "auto":
        wide = shutil.get_terminal_size().columns >= SIDE_LAYOUT_MIN_WIDTH
        layout = "side" if wide or not tty else "stack"

    scheme = RewardScheme(args.scheme)
    model = load_model(args.model)
    values = None  # only the MDP and rule coaches show the model's Q values (learned: own)
    advisor, note = None, ""
    if args.coach in LEARNED:
        from soccer_coach.solver.train import default_weights, load_coach

        path = args.weights or default_weights(LEARNED[args.coach], scheme)
        if not path.exists():
            parser.error(
                f"{path} not found: train first with "
                f"python -m soccer_coach.solver.train --method {LEARNED[args.coach]}"
            )
        try:
            loaded = load_coach(path, scheme, args.sub_cost)
        except ValueError as e:
            parser.error(f"{path}: {e}")
        coach, advisor = loaded.policy, loaded.options
        coach_name = f"학습({'model-based' if args.coach == 'learned' else 'DQN'})"
        note = f"코치 추정치, {int(loaded.meta.get('matches', 0))}경기 학습"
    else:
        values, policy = solve(model, scheme, sub_cost=args.sub_cost)
        coach = policy if args.coach == "mdp" else BASELINES[args.coach]
        coach_name = "MDP" if args.coach == "mdp" else BASELINE_KO[args.coach]

    t = args.minute // STEP_MINUTES
    gf, ga = args.score
    start = State(t, clip_score_diff(gf - ga), args.subs, 0, typical_fatigue(t))
    engine = MatchEngine(
        model,
        coach,
        values,
        seed=args.seed,
        start=start,
        goals=(gf, ga),
        sub_cost=args.sub_cost,
        advisor=advisor,
    )
    play(
        engine.frames(),
        scheme,
        coach_name,
        animate=tty and not args.no_anim,
        color=tty and not args.no_color,
        layout=layout,
        speed=args.speed,
        note=note,
        out=out,
    )
    if args.record:
        record_match(args.record, engine.trajectory, coach=args.coach, seed=args.seed)
        out.write(f"경기 기록: {args.record} (다음 학습에 포함됨)\n")


if __name__ == "__main__":
    main()
