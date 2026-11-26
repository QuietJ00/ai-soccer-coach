"""Tile-based match engine: an FM-style 2D view of an MDP match.

Every 5 minutes the coach picks an Action. The transition model then decides what happens
in that step (goals, red cards, fatigue) exactly as `simulate_match` does with the same
seed. The pitch only *animates* that outcome on a COLS x ROWS grid over ten 30-second
ticks: 22 players moving in formation (stance = formation), a ball, missed shots, and the
goals and red cards the model sampled. The grid never changes the MDP's numbers; it shows
them.

Simplifications: teams do not swap ends at half-time, and the opponent never substitutes.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from soccer_coach.mdp.policy import PolicyLike, policy_fn
from soccer_coach.mdp.spaces import (
    N_STEPS,
    STEP_MINUTES,
    Action,
    Fatigue,
    Stance,
    State,
    SubType,
    Values,
    initial_state,
    legal_actions,
)
from soccer_coach.mdp.transition import TransitionModel
from soccer_coach.sim.simulate import sample_next
from soccer_coach.sim.ui import STANCE_KO, SUB_TARGET_KO, outcome_ko
from soccer_coach.solver.value_iteration import q_value

COLS, ROWS = 21, 13  # we attack left -> right (their goal line is col COLS - 1)
TICKS_PER_STEP = 10  # one tick = 30 seconds
GOAL_ROWS = (ROWS // 2 - 1, ROWS // 2, ROWS // 2 + 1)
US, THEM = "us", "them"

FORMATIONS: dict[Stance, tuple[int, int, int]] = {
    Stance.DEFENSIVE: (5, 4, 1),
    Stance.BALANCED: (4, 4, 2),
    Stance.ATTACKING: (4, 3, 3),
}
OPPONENT_SHAPE = (4, 4, 2)
STANCE_SHIFT = {Stance.DEFENSIVE: -0.08, Stance.BALANCED: 0.0, Stance.ATTACKING: 0.08}
LINE_DEPTHS = (0.16, 0.38, 0.6)  # DF / MF / FW, 0 = own goal line, 1 = opponent's
ROLES = ("DF", "MF", "FW")
ROLE_ORDER = {"GK": -1, "DF": 0, "MF": 1, "FW": 2}
STAMINA_START = {Fatigue.LOW: 1.0, Fatigue.MID: 0.75, Fatigue.HIGH: 0.55}

# (action, Q) or (action, Q, choice probability) for every legal action, best first
Option = tuple[Action, float] | tuple[Action, float, float]
Advisor = Callable[[State], tuple[Option, ...]]
__all__ = [
    "COLS",
    "FORMATIONS",
    "GOAL_ROWS",
    "Advisor",
    "Frame",
    "MatchEngine",
    "Option",
    "Player",
    "PolicyLike",
    "ROWS",
    "TICKS_PER_STEP",
    "THEM",
    "Team",
    "Token",
    "US",
    "formation_slots",
    "reduced_shape",
    "shape_name",
]


@dataclass
class Player:
    side: str
    number: int
    role: str  # GK / DF / MF / FW
    depth: float = 0.0  # formation slot, in the team's own frame
    width: float = 0.5
    col: int = 0
    row: int = 0
    stamina: float = 1.0


@dataclass
class Team:
    side: str
    players: list[Player]
    shape: tuple[int, int, int]
    bench: list[int] = field(default_factory=lambda: list(range(12, 19)))

    @property
    def outfield(self) -> list[Player]:
        return [p for p in self.players if p.role != "GK"]


@dataclass(frozen=True)
class Token:
    side: str
    number: int
    role: str
    col: int
    row: int
    has_ball: bool
    tired: bool


@dataclass(frozen=True)
class Frame:
    minute: int
    state: State  # MDP state at the start of this 5-minute step (final state at the end)
    action: Action | None
    options: tuple[Option, ...]  # Q-values (and choice probabilities) of the legal actions
    formation: str
    tokens: tuple[Token, ...]
    ball: tuple[int, int]
    goals_for: int
    goals_against: int
    shots: tuple[int, int]
    possession: float  # our share so far
    commentary: str
    log: tuple[str, ...]
    banner: str = ""
    decision: bool = False
    final: bool = False


def formation_slots(shape: tuple[int, int, int]) -> list[tuple[str, float, float]]:
    """Outfield slots (role, depth, width), ordered DF -> MF -> FW, left -> right."""
    slots = []
    for role, n, depth in zip(ROLES, shape, LINE_DEPTHS, strict=True):
        slots += [(role, depth, (i + 1) / (n + 1)) for i in range(n)]
    return slots


def reduced_shape(shape: tuple[int, int, int], n_outfield: int) -> tuple[int, int, int]:
    """Drop slots for sent-off players: forwards first (keep one), then midfielders."""
    df, mf, fw = shape
    while df + mf + fw > n_outfield:
        if fw > 1:
            fw -= 1
        elif mf > 0:
            mf -= 1
        else:
            df -= 1
    return df, mf, fw


def shape_name(shape: tuple[int, int, int]) -> str:
    return "-".join(str(n) for n in shape if n)


class MatchEngine:
    """Generates Frames for one match. `coach` decides, `model` decides what happens."""

    def __init__(
        self,
        model: TransitionModel,
        coach: PolicyLike,
        values: Values | None = None,
        *,
        seed: int = 0,
        start: State | None = None,
        goals: tuple[int, int] | None = None,
        sub_cost: float = 0.0,
        advisor: Advisor | None = None,
    ) -> None:
        """`advisor` gives the coach's own Q estimates for the panel (a learned coach);
        by default they come from `values` and the true model."""
        self.model = model
        self.advisor = advisor
        self.act = policy_fn(coach)
        self.values = values
        self.sub_cost = sub_cost
        self.start = start or initial_state()
        d = self.start.score_diff
        self.goals_for, self.goals_against = goals or (max(d, 0), max(-d, 0))
        # Same RNG use as simulate_match -> identical state trajectory for the same seed.
        self.match_rng = random.Random(seed)
        self.rng = random.Random(f"pitch-{seed}")
        self.trajectory: list[tuple[State, Action | None]] = []

        stamina = STAMINA_START[self.start.fatigue]
        self.us = self._new_team(US, FORMATIONS[Stance.BALANCED], stamina)
        self.them = self._new_team(THEM, OPPONENT_SHAPE, 1.0)
        # Starting a man down (or up): that team begins without one outfield player.
        if self.start.man_adv:
            short = self.us if self.start.man_adv < 0 else self.them
            short.players.remove(self.rng.choice(short.outfield))
            shape = FORMATIONS[Stance.BALANCED] if short is self.us else OPPONENT_SHAPE
            self._assign_slots(short, shape)
        self.stance: Stance | None = None
        self.ball = (COLS // 2, ROWS // 2)
        self.owner: str | None = US
        self.carrier: Player | None = None
        self.kickoff: str | None = US
        self.shots = {US: 0, THEM: 0}
        self.poss_ticks = {US: 0, THEM: 0}
        self.log: list[str] = []

    # ---------------------------------------------------------------- public
    def frames(self) -> Iterator[Frame]:
        s = self.start
        self._say(s.t * STEP_MINUTES, "킥오프" if s.t == 0 else f"{s.t * STEP_MINUTES}분부터 시작")
        while not s.is_terminal:
            a = self.act(s)
            self.trajectory.append((s, a))
            options = self._options(s)
            nxt = sample_next(self.model.outcomes(s, a), self.match_rng)
            plan = self._plan(s, a, nxt)
            if s.t == N_STEPS // 2 and s.t != self.start.t:
                self._say(45, "후반 시작")
                self.kickoff = THEM
            self._apply_decision(s, a)
            for tick in range(TICKS_PER_STEP):
                minute = s.t * STEP_MINUTES + tick // 2
                commentary, banner = self._tick(s, a, plan.get(tick), minute)
                yield self._frame(minute, s, a, options, commentary, banner, decision=tick == 0)
            s = nxt
        self.trajectory.append((s, None))
        result = outcome_ko(s.score_diff, long=True)
        self._say(90, f"경기 종료 ({self.goals_for}:{self.goals_against} {result})")
        yield self._frame(90, s, None, (), "경기 종료", f"경기 종료 - {result}", final=True)

    # ---------------------------------------------------------- MDP glue
    def _options(self, s: State) -> tuple[Option, ...]:
        if self.advisor is not None:
            return self.advisor(s)
        if self.values is None:
            return ()
        qs = [(a, q_value(self.model, self.values, s, a, self.sub_cost)) for a in legal_actions(s)]
        return tuple(sorted(qs, key=lambda x: -x[1]))

    def _plan(self, s: State, a: Action, nxt: State) -> dict[int, tuple[str, str, float]]:
        """Which tick shows which sampled event: build-up, build-up, goal, then a kickoff."""
        g_us, g_them = self._goal_events(s, a, nxt)
        scorers = [US] * g_us + [THEM] * g_them
        self.rng.shuffle(scorers)
        windows = self._goal_windows(len(scorers))
        plan: dict[int, tuple[str, str, float]] = {}
        for side, k in zip(scorers, windows, strict=True):
            plan[k - 2] = ("build", side, 0.68)
            plan[k - 1] = ("build", side, 0.86)
            plan[k] = ("goal", side, 1.0)
        d_red = nxt.man_adv - s.man_adv
        if d_red:
            busy = {t for k in windows for t in range(k - 2, k + 2)}
            free = [t for t in range(1, TICKS_PER_STEP) if t not in busy]
            plan[self.rng.choice(free)] = ("red", US if d_red < 0 else THEM, 0.0)
        return plan

    def _goal_events(self, s: State, a: Action, nxt: State) -> tuple[int, int]:
        """(our goals, their goals) consistent with the sampled next state.

        The change in the displayed goal difference must equal the change in the MDP's
        score_diff exactly, not just after clipping: a clipped goal at +2 (e.g. 2:0 -> 3:0)
        would let the scoreboard drift from the state, so a later 3:2 shows as a draw.
        """
        d = nxt.score_diff - s.score_diff
        rates = getattr(self.model, "goal_rates", None)
        if rates is not None:
            lam_us, lam_them = rates(s, a)
            p_us, p_them = 1 - math.exp(-lam_us), 1 - math.exp(-lam_them)
            combos = [
                ((gu, gt), (p_us if gu else 1 - p_us) * (p_them if gt else 1 - p_them))
                for gu in (0, 1)
                for gt in (0, 1)
                if gu - gt == d
            ]
            if combos:
                events, weights = zip(*combos, strict=True)
                return self.rng.choices(events, weights)[0]
        return (1, 0) if d > 0 else (0, 1) if d < 0 else (0, 0)

    def _goal_windows(self, n: int) -> list[int]:
        """Goal ticks k in 3..9; each needs ticks k-2..k+1 free (k+1 = kickoff)."""
        ks = range(3, TICKS_PER_STEP)
        if n == 0:
            return []
        if n == 1:
            return [self.rng.choice(ks)]
        pairs = [(k1, k2) for k1 in ks for k2 in ks if k2 - k1 >= 4]
        return list(self.rng.choice(pairs))

    # ------------------------------------------------------------ teams
    def _new_team(self, side: str, shape: tuple[int, int, int], stamina: float) -> Team:
        team = Team(side, [Player(side, 1, "GK", stamina=stamina)], shape)
        team.players += [
            Player(side, n, role, stamina=stamina + self.rng.uniform(-0.05, 0.05))
            for n, (role, _, _) in enumerate(formation_slots(shape), start=2)
        ]
        self._assign_slots(team, shape)
        return team

    def _assign_slots(self, team: Team, shape: tuple[int, int, int]) -> None:
        outfield = sorted(team.outfield, key=lambda p: (ROLE_ORDER[p.role], p.width))
        team.shape = reduced_shape(shape, len(outfield))
        for p, (role, depth, width) in zip(outfield, formation_slots(team.shape), strict=True):
            p.role, p.depth, p.width = role, depth, width

    def _apply_decision(self, s: State, a: Action) -> None:
        minute = s.t * STEP_MINUTES
        if a.sub is not SubType.NONE and self.us.bench:
            self._substitute(a.sub, minute)
        if a.stance is not self.stance:
            self._assign_slots(self.us, FORMATIONS[a.stance])
            if self.stance is not None:
                self._say(minute, f"전술 변경: {shape_name(self.us.shape)} {STANCE_KO[a.stance]}")
            self.stance = a.stance

    def _substitute(self, sub: SubType, minute: int) -> None:
        pool = {
            SubType.LIKE_FOR_LIKE: self.us.outfield,
            SubType.ATTACKING: [p for p in self.us.outfield if p.role != "FW"],
            SubType.DEFENSIVE: [p for p in self.us.outfield if p.role != "DF"],
        }[sub] or self.us.outfield
        off = min(pool, key=lambda p: p.stamina)
        role = {SubType.ATTACKING: "FW", SubType.DEFENSIVE: "DF"}.get(sub, off.role)
        on = Player(US, self.us.bench.pop(0), role, off.depth, off.width, off.col, off.row)
        self.us.players[self.us.players.index(off)] = on
        self._assign_slots(self.us, FORMATIONS[self.stance or Stance.BALANCED])
        self._say(minute, f"교체: {off.number}번 OUT → {on.number}번 IN ({SUB_TARGET_KO[sub]})")

    # ------------------------------------------------------------- ticks
    def _tick(
        self, s: State, a: Action, event: tuple[str, str, float] | None, minute: int
    ) -> tuple[str, str]:
        for p in self.us.players:
            p.stamina -= 0.0025 * {0: 0.8, 1: 1.0, 2: 1.3}[a.stance]
        for p in self.them.players:
            p.stamina -= 0.0022

        if self.kickoff is not None and (event is None or event[0] != "build"):
            side, self.kickoff = self.kickoff, None
            self.owner, self.ball = side, (COLS // 2, ROWS // 2)
            self._place(teleport=True)
            self.poss_ticks[side] += 1
            return f"{self._name(side)} 킥오프", ""
        self.kickoff = None

        commentary, banner = "", ""
        kind = event[0] if event else "play"
        if kind == "build":
            _, side, depth = event
            self.owner = side
            row = ROWS // 2 + self.rng.randint(-3, 3)
            self.ball = (self._col(side, depth), row)
            commentary = f"{self._name(side)} 위험 지역으로 전진"
        elif kind == "goal":
            side = event[1]
            self.owner = side
            self.ball = (COLS - 1 if side == US else 0, self.rng.choice(GOAL_ROWS))
        elif kind == "red":
            commentary = self._red_card(event[1], minute)
            banner = commentary
        else:
            commentary = self._play(s, a)

        self._place()
        if self.owner is not None:
            self.poss_ticks[self.owner] += 1
        if kind == "goal":
            side = event[1]
            self.shots[side] += 1
            if side == US:
                self.goals_for += 1
            else:
                self.goals_against += 1
            scorer = self.carrier.number if self.carrier else 0
            commentary = f"골! {self._name(side)} {scorer}번"
            banner = f"⚽ GOAL!  {self._name(side)} {scorer}번"
            self._say(minute, f"⚽ {commentary}  ({self.goals_for}:{self.goals_against})")
            self.kickoff = THEM if side == US else US
        return commentary, banner

    def _play(self, s: State, a: Action) -> str:
        """Ordinary 30 seconds: keep or lose the ball, advance, maybe a shot that misses."""
        owner = self.owner or US
        lean = (a.stance - 1) * 0.15 + s.man_adv * 0.2  # > 0: we keep the ball more
        lose = 0.33 * (1 - lean if owner == US else 1 + lean)
        col, row = self.ball
        if self.rng.random() < lose:
            self.owner = THEM if owner == US else US
            self.ball = (col, max(1, min(ROWS - 2, row + self.rng.choice((-1, 0, 1)))))
            return f"{self._name(self.owner)} 공을 빼앗음"
        direction = 1 if owner == US else -1
        col = max(1, min(COLS - 2, col + direction * self.rng.choice((0, 1, 1, 2, 2, 3))))
        row = max(1, min(ROWS - 2, row + self.rng.choice((-2, -1, 0, 1, 2))))
        self.ball, self.owner = (col, row), owner
        to_goal = COLS - 1 - col if owner == US else col
        if to_goal <= 5 and self.rng.random() < 0.3:
            self.shots[owner] += 1
            keeper = THEM if owner == US else US
            self.owner = keeper
            self.ball = (COLS - 2 if owner == US else 1, ROWS // 2)
            return f"{self._name(owner)} 슈팅! " + self.rng.choice(("빗나감", "골키퍼 선방"))
        return f"{self._name(owner)} " + ("빌드업" if to_goal > 10 else "공격 전개")

    def _red_card(self, side: str, minute: int) -> str:
        team = self.us if side == US else self.them
        off = self.rng.choice(team.outfield)
        team.players.remove(off)
        if self.carrier is off:
            self.carrier = None
        shape = FORMATIONS[self.stance or Stance.BALANCED] if side == US else OPPONENT_SHAPE
        self._assign_slots(team, shape)
        text = f"퇴장! {self._name(side)} {off.number}번"
        self._say(minute, f"🟥 {text}")
        return text

    # --------------------------------------------------------- positions
    def _place(self, teleport: bool = False) -> None:
        bcol, brow = self.ball
        occupied: set[tuple[int, int]] = {self.ball}
        self.carrier = self._nearest_owner() if self.owner else None
        if self.carrier:
            self.carrier.col, self.carrier.row = self.ball
        for team in (self.us, self.them):
            ball_d = bcol / (COLS - 1) if team.side == US else 1 - bcol / (COLS - 1)
            ball_w = brow / (ROWS - 1)
            shift = STANCE_SHIFT[self.stance or Stance.BALANCED] if team.side == US else 0.0
            for p in team.players:
                if p is self.carrier:
                    continue
                if p.role == "GK":
                    depth, width = 0.0, 0.5 + 0.2 * (ball_w - 0.5)
                else:
                    depth = p.depth + shift + 0.35 * (ball_d - 0.45)
                    width = p.width + 0.3 * (ball_w - 0.5)
                    if teleport:  # kickoff: everyone in their own half
                        depth = min(depth, 0.45)
                tcol = self._col(team.side, min(0.95, max(0.05 if p.role != "GK" else 0, depth)))
                trow = round(min(0.96, max(0.04, width)) * (ROWS - 1))
                if not teleport and p.role != "GK" and self.rng.random() < 0.25:
                    trow += self.rng.choice((-1, 1))
                if teleport:
                    col, row = tcol, trow
                else:
                    col = p.col + (tcol > p.col) - (tcol < p.col)
                    row = p.row + (trow > p.row) - (trow < p.row)
                p.col, p.row = _free_near(col, row, occupied)
                occupied.add((p.col, p.row))

    def _nearest_owner(self) -> Player:
        team = self.us if self.owner == US else self.them
        bcol, brow = self.ball
        own_goal = 0 if team.side == US else COLS - 1
        keeper_ok = abs(bcol - own_goal) <= 1
        pool = [p for p in team.players if p.role != "GK" or keeper_ok] or team.players
        return min(pool, key=lambda p: (max(abs(p.col - bcol), abs(p.row - brow)), p.number))

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _col(side: str, depth: float) -> int:
        """Depth in a team's own frame -> absolute column."""
        d = depth if side == US else 1 - depth
        return round(d * (COLS - 1))

    @staticmethod
    def _name(side: str) -> str:
        return "우리 팀" if side == US else "상대"

    def _say(self, minute: int, text: str) -> None:
        self.log.append(f"{minute:>2}' {text}")

    def _frame(
        self,
        minute: int,
        s: State,
        a: Action | None,
        options: tuple[Option, ...],
        commentary: str,
        banner: str,
        decision: bool = False,
        final: bool = False,
    ) -> Frame:
        tokens = tuple(
            Token(p.side, p.number, p.role, p.col, p.row, p is self.carrier, p.stamina < 0.6)
            for team in (self.us, self.them)
            for p in team.players
        )
        total = self.poss_ticks[US] + self.poss_ticks[THEM]
        return Frame(
            minute=minute,
            state=s,
            action=a,
            options=options,
            formation=shape_name(self.us.shape),
            tokens=tokens,
            ball=self.ball,
            goals_for=self.goals_for,
            goals_against=self.goals_against,
            shots=(self.shots[US], self.shots[THEM]),
            possession=self.poss_ticks[US] / total if total else 0.5,
            commentary=commentary,
            log=tuple(self.log),
            banner=banner,
            decision=decision,
            final=final,
        )


def _free_near(col: int, row: int, occupied: set[tuple[int, int]]) -> tuple[int, int]:
    col, row = max(0, min(COLS - 1, col)), max(0, min(ROWS - 1, row))
    for r in range(4):
        ring = [
            (col + dc, row + dr)
            for dc in range(-r, r + 1)
            for dr in range(-r, r + 1)
            if max(abs(dc), abs(dr)) == r
        ]
        ring.sort(key=lambda c: abs(c[0] - col) + abs(c[1] - row))
        for c, rr in ring:
            if 0 <= c < COLS and 0 <= rr < ROWS and (c, rr) not in occupied:
                return c, rr
    return col, row
