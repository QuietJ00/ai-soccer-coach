import io
import math
import random

import pytest

from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import Action, Fatigue, Stance, State, SubType, legal_actions
from soccer_coach.mdp.toy_model import ToyTransitionModel
from soccer_coach.sim import learn
from soccer_coach.sim.live import render
from soccer_coach.sim.pitch import MatchEngine
from soccer_coach.sim.simulate import simulate_match
from soccer_coach.solver.dqn import ACTION_INDEX
from soccer_coach.solver.learned_model import N_IN, NeuralTransitionModel, q_of, q_tensor
from soccer_coach.solver.nn import MLP
from soccer_coach.solver.online import OnlineCoach, probability_table
from soccer_coach.solver.value_iteration import q_value, solve

ENV = ToyTransitionModel()
KICKOFF = State(0, 0, 5, 0, Fatigue.LOW)


def test_fast_planning_matches_value_iteration():
    model = NeuralTransitionModel(MLP(N_IN, (8,), 9, seed=5))
    q = q_tensor(model, RewardScheme.KNOCKOUT, 0.02)
    values, _ = solve(model, RewardScheme.KNOCKOUT, 0.02)
    for s in [KICKOFF, State(11, -1, 2, 1, Fatigue.MID), State(17, 2, 0, -1, Fatigue.HIGH)]:
        for a in legal_actions(s):
            expected = q_value(model, values, s, a, 0.02)
            assert q_of(q, s)[ACTION_INDEX[a]] == pytest.approx(expected, abs=1e-12)


def test_untrained_coach_treats_every_decision_alike():
    coach = OnlineCoach(RewardScheme.LEAGUE, sub_cost=0.02, temperature=0.02)
    probs = {c.action: c.probability for c in coach.choices(KICKOFF)}
    assert sum(probs.values()) == pytest.approx(1.0)
    plain = [probs[Action(st, SubType.NONE)] for st in Stance]
    assert max(plain) == pytest.approx(min(plain))
    ratio = probs[Action(Stance.BALANCED, SubType.ATTACKING)] / plain[0]
    assert ratio == pytest.approx(math.exp(-1))  # a sub only costs sub_cost / temperature


def test_same_seed_same_decisions_until_the_coach_learns():
    coach = OnlineCoach(RewardScheme.LEAGUE)

    def play():
        coach.start_match(7)
        return simulate_match(ENV, coach.act, random.Random(7))

    first = play()
    assert play() == first  # nothing learned yet -> identical match
    before = probability_table(coach)
    coach.learn(first)
    after = probability_table(coach)
    assert before != after
    assert len(coach.matches) == 1


def test_save_and_load_keep_the_coach(tmp_path):
    coach = OnlineCoach(RewardScheme.LEAGUE)
    coach.start_match(1)
    coach.learn(simulate_match(ENV, coach.act, random.Random(1)))
    coach.save(tmp_path)
    again = OnlineCoach.load(tmp_path, RewardScheme.LEAGUE)
    assert again.matches == coach.matches
    assert probability_table(again) == probability_table(coach)
    with pytest.raises(ValueError):
        OnlineCoach.load(tmp_path, RewardScheme.KNOCKOUT)


def test_panel_shows_choice_probabilities():
    coach = OnlineCoach(RewardScheme.LEAGUE)
    engine = MatchEngine(ENV, coach.act, seed=2, advisor=coach.advisor)
    frame = next(engine.frames())
    assert len(frame.options[0]) == 3
    assert "16%" in render(frame, RewardScheme.LEAGUE, color=False)


def test_learn_cli_replays_and_continues(tmp_path):
    argv = ["--dir", str(tmp_path), "--matches", "2", "--practice", "1", "--no-anim"]
    out = io.StringIO()
    learn.main([*argv, "--fresh"], out=out)
    text = out.getvalue()
    assert "학습 안 된 코치로 시작" in text
    assert "같은 seed 2번째 경기 끝" in text and "[같은 seed 경기마다 바뀐 선택]" in text
    assert "4경기 후" in text  # 2 replays + 2 practice matches
    out = io.StringIO()
    learn.main([*argv, "--matches", "1"], out=out)
    assert "이어서 씀" in out.getvalue() and "4경기 학습함" in out.getvalue()
    assert "6경기 후" in out.getvalue()  # + 1 replay + 1 practice
