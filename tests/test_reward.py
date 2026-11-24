from soccer_coach.mdp.reward import RewardScheme, step_reward, terminal_reward
from soccer_coach.mdp.spaces import Action, Stance, SubType


def test_league_points():
    assert [terminal_reward(d, RewardScheme.LEAGUE) for d in (1, 0, -1)] == [3, 1, 0]


def test_knockout():
    assert [terminal_reward(d, RewardScheme.KNOCKOUT) for d in (2, 0, -2)] == [1, 0.5, 0]


def test_sub_cost():
    assert step_reward(Action(Stance.BALANCED, SubType.ATTACKING), sub_cost=0.1) == -0.1
    assert step_reward(Action(Stance.BALANCED, SubType.NONE), sub_cost=0.1) == 0.0
