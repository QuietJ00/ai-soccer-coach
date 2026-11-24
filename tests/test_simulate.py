import random
from collections import defaultdict

from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import N_STEPS, Action, Stance, State, SubType, clip_score_diff
from soccer_coach.sim.baselines import BASELINES, chase_or_protect, habitual_subs, never_change
from soccer_coach.sim.simulate import evaluate_mc, sample_next, simulate_match


class FairModel:
    """Each side scores with prob p per step, whatever we do."""

    def __init__(self, p):
        self.p = p

    def outcomes(self, s, a):
        p = self.p
        subs_left = s.subs_left - (a.sub is not SubType.NONE)
        merged = defaultdict(float)
        for d, prob in ((1, p * (1 - p)), (-1, (1 - p) * p), (0, p * p + (1 - p) ** 2)):
            nxt = State(s.t + 1, clip_score_diff(s.score_diff + d), subs_left, s.man_adv, s.fatigue)
            merged[nxt] += prob
        return [(nxt, q) for nxt, q in merged.items() if q > 0]


def test_trajectory_shape():
    traj = simulate_match(FairModel(0.1), never_change, random.Random(1))
    assert len(traj) == N_STEPS + 1
    assert traj[-1][0].is_terminal and traj[-1][1] is None


def test_always_scoring_draws_and_habitual_sub_count():
    stats = evaluate_mc(FairModel(1.0), habitual_subs, RewardScheme.LEAGUE, n_matches=50)
    assert stats.draw_rate == 1.0  # both always score
    assert stats.avg_subs == 3


def test_symmetric_model_gives_symmetric_results():
    stats = evaluate_mc(FairModel(0.08), never_change, RewardScheme.LEAGUE, n_matches=4000)
    assert abs(stats.win_rate - stats.loss_rate) < 0.04
    assert abs(stats.win_rate + stats.draw_rate + stats.loss_rate - 1) < 1e-9


def test_sample_next_respects_probabilities():
    rng = random.Random(0)
    a, b = State(1, 0, 5, 0, 0), State(1, 1, 5, 0, 0)
    hits = sum(sample_next([(a, 0.25), (b, 0.75)], rng) == b for _ in range(4000))
    assert 0.72 < hits / 4000 < 0.78


def test_chase_or_protect_rules():
    behind = State(14, -1, 2, 0, 0)
    ahead = State(16, 1, 0, 0, 0)
    assert chase_or_protect(behind) == Action(Stance.ATTACKING, SubType.LIKE_FOR_LIKE)
    assert chase_or_protect(ahead) == Action(Stance.DEFENSIVE, SubType.NONE)
    assert set(BASELINES) == {"never_change", "habitual_subs", "chase_or_protect"}
