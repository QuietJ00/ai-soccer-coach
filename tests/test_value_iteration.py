from collections import defaultdict

from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import (
    N_STEPS,
    Action,
    Fatigue,
    Stance,
    State,
    SubType,
    clip_score_diff,
    initial_state,
)
from soccer_coach.solver.value_iteration import evaluate_policy, solve


class StanceOnlyModel:
    """Each side scores with the same prob, set only by our stance. Subs do nothing."""

    P = {Stance.DEFENSIVE: 0.0, Stance.BALANCED: 0.1, Stance.ATTACKING: 0.3}

    def outcomes(self, s, a):
        p = self.P[a.stance]
        subs_left = s.subs_left - (a.sub is not SubType.NONE)
        merged = defaultdict(float)
        for d, prob in ((1, p * (1 - p)), (-1, (1 - p) * p), (0, p * p + (1 - p) ** 2)):
            merged[State(s.t + 1, clip_score_diff(s.score_diff + d), subs_left, 0, s.fatigue)] += (
                prob
            )
        return list(merged.items())


MODEL = StanceOnlyModel()
LAST = N_STEPS - 1


def late(score_diff, subs_left=3):
    return State(LAST, score_diff, subs_left, 0, Fatigue.LOW)


def test_terminal_values():
    values, _ = solve(MODEL, RewardScheme.LEAGUE)
    assert values[State(N_STEPS, 1, 0, 0, Fatigue.LOW)] == 3
    assert values[State(N_STEPS, -1, 0, 0, Fatigue.LOW)] == 0


def test_protect_lead_and_chase_deficit_late():
    _, policy = solve(MODEL, RewardScheme.LEAGUE)
    assert policy[late(1)].stance is Stance.DEFENSIVE
    assert policy[late(-1)].stance is Stance.ATTACKING


def test_reward_scheme_changes_the_policy_when_level():
    # 3-1-0 rewards risk when level; with win 1 / draw 0.5 the gamble is neutral here
    _, league = solve(MODEL, RewardScheme.LEAGUE)
    _, knockout = solve(MODEL, RewardScheme.KNOCKOUT)
    assert league[late(0)].stance is Stance.ATTACKING
    assert knockout[late(0)] == Action(Stance.BALANCED, SubType.NONE)


def test_useless_subs_are_never_made():
    _, policy = solve(MODEL, RewardScheme.LEAGUE, sub_cost=0.01)
    assert all(a.sub is SubType.NONE for a in policy.values())


def test_optimal_beats_or_ties_any_fixed_policy():
    values, policy = solve(MODEL, RewardScheme.LEAGUE)
    s0 = initial_state()
    for stance in Stance:
        fixed = evaluate_policy(MODEL, lambda s, st=stance: Action(st, SubType.NONE), "league")
        assert values[s0] >= fixed[s0] - 1e-9
    assert abs(evaluate_policy(MODEL, policy, RewardScheme.LEAGUE)[s0] - values[s0]) < 1e-9
    assert 0 <= values[s0] <= 3
