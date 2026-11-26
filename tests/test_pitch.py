import argparse
import io
import random

import pytest

from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import N_STEPS, Fatigue, State, SubType, clip_score_diff
from soccer_coach.sim.baselines import habitual_subs
from soccer_coach.sim.live import main, parse_score, render
from soccer_coach.sim.pitch import (
    COLS,
    ROWS,
    TICKS_PER_STEP,
    US,
    MatchEngine,
    formation_slots,
    reduced_shape,
)
from soccer_coach.sim.simulate import simulate_match

try:
    from test_fixtures import cached_raw_models, cached_solution
except ModuleNotFoundError:  # pragma: no cover
    from tests.test_fixtures import cached_raw_models, cached_solution


def _toy_and_solution():
    values, policy = cached_solution("toy", RewardScheme.LEAGUE, 0.02)
    return cached_raw_models()["toy"], values, policy


def run(seed, coach=None, start=None, goals=None):
    model, values, policy = _toy_and_solution()
    coach = policy if coach is None else coach
    engine = MatchEngine(model, coach, values, seed=seed, start=start, goals=goals, sub_cost=0.02)
    return engine, list(engine.frames())


@pytest.mark.parametrize("seed", [*range(8), 20])
def test_trajectory_matches_simulate_match(seed):
    model, _, policy = _toy_and_solution()
    engine, _ = run(seed)
    assert engine.trajectory == simulate_match(model, policy, random.Random(seed))


@pytest.mark.parametrize("seed", [*range(8), 20])
def test_frames_are_consistent_with_the_mdp(seed):
    engine, frames = run(seed)
    assert len(frames) == N_STEPS * TICKS_PER_STEP + 1
    final_state = engine.trajectory[-1][0]
    last = frames[-1]
    assert last.final and last.state == final_state
    assert clip_score_diff(last.goals_for - last.goals_against) == final_state.score_diff
    for f in frames:
        cells = [(t.col, t.row) for t in f.tokens]
        assert len(cells) == len(set(cells)), "two players on one tile"
        assert all(0 <= c < COLS and 0 <= r < ROWS for c, r in cells)
        if f.decision or f.final:  # mid-step red cards show before the next MDP state
            ours = sum(t.side == US for t in f.tokens)
            assert ours - (len(f.tokens) - ours) == f.state.man_adv
        assert sum(t.has_ball for t in f.tokens) <= 1


def test_substitutions_follow_the_coach():
    engine, frames = run(1, coach=habitual_subs)
    made = sum(a.sub is not SubType.NONE for _, a in engine.trajectory[:-1])
    assert made == 3
    assert sum("교체:" in line for line in frames[-1].log) == 3
    numbers = {t.number for t in frames[-1].tokens if t.side == US}
    assert {12, 13, 14} <= numbers


def test_mid_match_start_keeps_the_real_score():
    start = State(12, -2, 2, 0, Fatigue.HIGH)
    engine, frames = run(4, start=start, goals=(1, 3))
    assert frames[0].minute == 60 and frames[0].goals_against == 3
    assert len(frames) == (N_STEPS - 12) * TICKS_PER_STEP + 1
    assert engine.trajectory[0][0] == start


def test_red_card_drops_a_forward_slot():
    assert reduced_shape((4, 4, 2), 9) == (4, 4, 1)
    assert reduced_shape((4, 3, 3), 8) == (4, 3, 1)
    assert len(formation_slots((5, 4, 1))) == 10


def test_render_has_a_fixed_width_pitch():
    _, frames = run(3)
    text = render(frames[0], RewardScheme.LEAGUE, color=False)
    pitch_rows = [line[: 2 + COLS * 3] for line in text.splitlines()[1 : ROWS + 3]]
    assert {len(r) for r in pitch_rows} == {2 + COLS * 3}
    assert "[코치: MDP]" in text


def test_cli_plain_output():
    out = io.StringIO()
    main(["--seed", "3", "--minute", "60", "--score", "0-1", "--subs", "2"], out=out)
    text = out.getvalue()
    assert "60'" in text and "경기 종료" in text
    assert "\x1b[" not in text  # not a terminal -> no colours, no animation


def test_parse_score():
    assert parse_score("2-1") == (2, 1)
    with pytest.raises(argparse.ArgumentTypeError):
        parse_score("two-one")


@pytest.mark.parametrize("seed", range(200))
def test_scoreboard_matches_the_state_exactly(seed):
    """A clipped goal at +2 must not leave the scoreboard ahead of the MDP state (R-01)."""
    engine, frames = run(seed)
    for f in frames:
        if f.decision or f.final:
            assert f.goals_for - f.goals_against == f.state.score_diff


@pytest.mark.parametrize("seed", [20, 36, 40])
def test_seed_20_full_time_banner_and_scoreboard_agree(seed):
    """Regression for R-01/R-28: clipped score_diff must never print '3:2 무승부'."""
    _, frames = run(seed)
    last = frames[-1]
    gf, ga = last.goals_for, last.goals_against
    expected = "승리" if gf > ga else "무승부" if gf == ga else "패배"
    assert last.log[-1].endswith(f"경기 종료 ({gf}:{ga} {expected})")
    assert last.banner == f"경기 종료 - {expected}"


@pytest.mark.parametrize("man_adv", [-1, 1])
def test_start_with_a_man_advantage_spawns_the_right_players(man_adv):
    start = State(12, 0, 3, man_adv, Fatigue.MID)
    _, frames = run(3, start=start)
    ours = sum(t.side == US for t in frames[0].tokens)
    assert ours - (len(frames[0].tokens) - ours) == man_adv
    assert len(frames[0].tokens) == 21
