import math

import pytest

from soccer_coach.mdp.spaces import (
    N_STEPS,
    Action,
    Fatigue,
    Stance,
    State,
    SubType,
    all_states,
    legal_actions,
)
from soccer_coach.mdp.toy_model import ToyParams, ToyTransitionModel

MODEL = ToyTransitionModel()
BAL = Action(Stance.BALANCED, SubType.NONE)


def test_probabilities_sum_to_one_everywhere():
    for s in all_states():
        if s.is_terminal:
            continue
        for a in legal_actions(s):
            outs = MODEL.outcomes(s, a)
            assert math.isclose(sum(p for _, p in outs), 1.0, abs_tol=1e-9)
            assert all(p >= 0 for _, p in outs)
            assert all(s2.t == s.t + 1 for s2, _ in outs)


def test_attacking_scores_and_concedes_more():
    s = State(10, 0, 3, 0, Fatigue.LOW)
    us_att, them_att = MODEL.goal_rates(s, Action(Stance.ATTACKING, SubType.NONE))
    us_def, them_def = MODEL.goal_rates(s, Action(Stance.DEFENSIVE, SubType.NONE))
    assert us_att > us_def
    assert them_att > them_def


def test_substitution_uses_a_sub_and_refreshes_legs():
    s = State(12, 0, 3, 0, Fatigue.HIGH)
    outs = MODEL.outcomes(s, Action(Stance.BALANCED, SubType.LIKE_FOR_LIKE))
    assert {s2.subs_left for s2, _ in outs} == {2}
    assert {s2.fatigue for s2, _ in outs} == {Fatigue.MID, Fatigue.HIGH}  # refreshed, may tire
    fresh_us, _ = MODEL.goal_rates(s, Action(Stance.BALANCED, SubType.LIKE_FOR_LIKE))
    tired_us, _ = MODEL.goal_rates(s, BAL)
    assert fresh_us > tired_us


def test_score_diff_is_clipped():
    s = State(5, 2, 5, 0, Fatigue.LOW)
    assert max(s2.score_diff for s2, _ in MODEL.outcomes(s, BAL)) == 2


def test_errors():
    with pytest.raises(ValueError):
        MODEL.outcomes(State(N_STEPS, 0, 5, 0, Fatigue.LOW), BAL)
    with pytest.raises(ValueError):
        MODEL.outcomes(State(3, 0, 0, 0, Fatigue.LOW), Action(Stance.BALANCED, SubType.ATTACKING))


def test_expected_goals_per_match_is_realistic():
    s = State(0, 0, 5, 0, Fatigue.LOW)
    us, them = MODEL.goal_rates(s, BAL)
    assert 1.0 < us * N_STEPS < 1.8
    assert 1.0 < them * N_STEPS < 1.8


def test_goal_rates_stay_positive_with_extreme_params():
    model = ToyTransitionModel(ToyParams(man_adv_us=2.0))
    s = State(10, 0, 3, -1, Fatigue.MID)
    for a in legal_actions(s):
        lam_us, lam_them = model.goal_rates(s, a)
        assert lam_us > 0 and lam_them > 0
        assert sum(p for _, p in model.outcomes(s, a)) == pytest.approx(1.0)
        assert all(p >= 0 for _, p in model.outcomes(s, a))
