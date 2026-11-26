"""Shared Korean UI labels, text padding, and match-view CLI helpers across sim modules."""

from __future__ import annotations

import argparse
import shutil
import unicodedata
from dataclasses import dataclass
from typing import TextIO

from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import (
    MAX_SUBS,
    N_STEPS,
    STEP_MINUTES,
    Action,
    Fatigue,
    Stance,
    State,
    SubType,
    clip_score_diff,
)

STANCE_KO: dict[Stance, str] = {
    Stance.DEFENSIVE: "수비적",
    Stance.BALANCED: "균형",
    Stance.ATTACKING: "공격적",
}
SUB_TARGET_KO: dict[SubType, str] = {
    SubType.LIKE_FOR_LIKE: "같은 포지션",
    SubType.ATTACKING: "공격수",
    SubType.DEFENSIVE: "수비수",
}
SUB_KO: dict[SubType, str] = {
    SubType.NONE: "",
    SubType.LIKE_FOR_LIKE: f" + 교체({SUB_TARGET_KO[SubType.LIKE_FOR_LIKE]})",
    SubType.ATTACKING: f" + 교체({SUB_TARGET_KO[SubType.ATTACKING]} 투입)",
    SubType.DEFENSIVE: f" + 교체({SUB_TARGET_KO[SubType.DEFENSIVE]} 투입)",
}
FATIGUE_KO: dict[Fatigue, str] = {
    Fatigue.LOW: "낮음",
    Fatigue.MID: "중간",
    Fatigue.HIGH: "높음",
}
STANCE_SHORT: dict[Stance, str] = {
    Stance.DEFENSIVE: "D",
    Stance.BALANCED: "B",
    Stance.ATTACKING: "A",
}
SUB_SHORT: dict[SubType, str] = {
    SubType.NONE: "",
    SubType.LIKE_FOR_LIKE: "+s",
    SubType.ATTACKING: "+a",
    SubType.DEFENSIVE: "+d",
}
STANCE_KO_SHORT: dict[Stance, str] = {
    Stance.DEFENSIVE: "수비",
    Stance.BALANCED: "균형",
    Stance.ATTACKING: "공격",
}
SUB_KO_SHORT: dict[SubType, str] = {
    SubType.NONE: "",
    SubType.LIKE_FOR_LIKE: "+교체",
    SubType.ATTACKING: "+공격수",
    SubType.DEFENSIVE: "+수비수",
}
BASELINE_KO: dict[str, str] = {
    "never_change": "아무것도 안 바꿈",
    "habitual_subs": "60/70/80분 습관 교체",
    "chase_or_protect": "지면 공격, 이기면 수비",
}


def describe(action: Action) -> str:
    return STANCE_KO[action.stance] + SUB_KO[action.sub]


def short(action: Action) -> str:
    return STANCE_SHORT[action.stance] + SUB_SHORT[action.sub]


def short_ko(action: Action) -> str:
    return STANCE_KO_SHORT[action.stance] + SUB_KO_SHORT[action.sub]


def outcome_ko(score_diff: int, *, long: bool = False) -> str:
    if long:
        return "승리" if score_diff > 0 else "무승부" if score_diff == 0 else "패배"
    return "승" if score_diff > 0 else "무" if score_diff == 0 else "패"


def reward_unit(scheme: RewardScheme, *, space: bool = False) -> str:
    sep = " " if space else ""
    return f"기대{sep}{'승점' if scheme is RewardScheme.LEAGUE else '보상'}"


def pad(text: str, width: int, right: bool = False) -> str:
    """Pad by terminal display width (Korean characters take two columns)."""
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)
    space = " " * max(0, width - w)
    return space + text if right else text + space


def typical_fatigue(t: int) -> Fatigue:
    """Fatigue assumed for the policy table: low in the first half, high after 70'."""
    minute = t * STEP_MINUTES
    return Fatigue.LOW if minute < 45 else Fatigue.MID if minute < 70 else Fatigue.HIGH


def parse_score(text: str) -> tuple[int, int]:
    try:
        ours, theirs = (int(x) for x in text.split("-"))
    except ValueError as e:
        raise argparse.ArgumentTypeError("score must look like 1-0") from e
    if ours < 0 or theirs < 0:
        raise argparse.ArgumentTypeError("goals cannot be negative")
    return ours, theirs


@dataclass(frozen=True)
class MatchViewConfig:
    scheme: RewardScheme
    start: State
    goals: tuple[int, int]
    animate: bool
    color: bool
    layout: str


def add_match_view_args(parser: argparse.ArgumentParser, *, default_speed: float = 1.0) -> None:
    parser.add_argument("--scheme", choices=[s.value for s in RewardScheme], default="league")
    parser.add_argument("--sub-cost", type=float, default=0.02)
    parser.add_argument("--minute", type=int, default=0, help="시작 분 (5의 배수)")
    parser.add_argument("--score", type=parse_score, default=(0, 0), help="시작 스코어, 예: 0-1")
    parser.add_argument("--subs", type=int, default=MAX_SUBS, help="남은 교체 수")
    parser.add_argument("--speed", type=float, default=default_speed, help="재생 속도 배수")
    parser.add_argument("--no-anim", action="store_true", help="애니메이션 없이 주요 장면만 출력")
    parser.add_argument("--no-color", action="store_true")
    parser.add_argument("--layout", choices=["auto", "side", "stack"], default="auto")


def resolve_match_view(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    out: TextIO,
    *,
    min_side_width: int,
) -> MatchViewConfig:
    if args.minute % STEP_MINUTES or not 0 <= args.minute < N_STEPS * STEP_MINUTES:
        parser.error(f"--minute must be a multiple of {STEP_MINUTES} in [0, 85]")
    if not 0 <= args.subs <= MAX_SUBS:
        parser.error(f"--subs must be in [0, {MAX_SUBS}]")
    tty = out.isatty()
    layout = args.layout
    if layout == "auto":
        wide = shutil.get_terminal_size().columns >= min_side_width
        layout = "side" if wide or not tty else "stack"
    t = args.minute // STEP_MINUTES
    gf, ga = args.score
    start = State(t, clip_score_diff(gf - ga), args.subs, 0, typical_fatigue(t))
    return MatchViewConfig(
        scheme=RewardScheme(args.scheme),
        start=start,
        goals=(gf, ga),
        animate=tty and not args.no_anim,
        color=tty and not args.no_color,
        layout=layout,
    )
