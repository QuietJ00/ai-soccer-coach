import random
from collections import defaultdict

import numpy as np
import pytest

from soccer_coach.mdp.reward import RewardScheme, step_reward, terminal_reward
from soccer_coach.mdp.spaces import (
    N_STEPS,
    Action,
    Fatigue,
    Stance,
    State,
    SubType,
    all_states,
    clip_score_diff,
    initial_state,
    legal_actions,
)
from soccer_coach.mdp.toy_model import ToyTransitionModel
from soccer_coach.sim.baselines import BASELINES
from soccer_coach.sim.opponents import random_opponent
from soccer_coach.solver import value_iteration as vi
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


MODEL = vi.compile_model(StanceOnlyModel())
LAST = N_STEPS - 1


@pytest.fixture(scope="module")
def model_league():
    return solve(MODEL, RewardScheme.LEAGUE)


@pytest.fixture(scope="module")
def model_knockout():
    return solve(MODEL, RewardScheme.KNOCKOUT)


def late(score_diff, subs_left=3):
    return State(LAST, score_diff, subs_left, 0, Fatigue.LOW)


def test_terminal_values(model_league):
    values, _ = model_league
    assert values[State(N_STEPS, 1, 0, 0, Fatigue.LOW)] == 3
    assert values[State(N_STEPS, -1, 0, 0, Fatigue.LOW)] == 0


def test_protect_lead_and_chase_deficit_late(model_league):
    _, policy = model_league
    assert policy[late(1)].stance is Stance.DEFENSIVE
    assert policy[late(-1)].stance is Stance.ATTACKING


def test_reward_scheme_changes_the_policy_when_level(model_league, model_knockout):
    # 3-1-0 rewards risk when level; with win 1 / draw 0.5 the gamble is neutral here
    _, league = model_league
    _, knockout = model_knockout
    assert league[late(0)].stance is Stance.ATTACKING
    assert knockout[late(0)] == Action(Stance.BALANCED, SubType.NONE)


def test_useless_subs_are_never_made():
    _, policy = solve(MODEL, RewardScheme.LEAGUE, sub_cost=0.01)
    assert all(a.sub is SubType.NONE for a in policy.values())


def test_optimal_beats_or_ties_any_fixed_policy(model_league):
    values, policy = model_league
    s0 = initial_state()
    for stance in Stance:
        fixed = evaluate_policy(MODEL, lambda s, st=stance: Action(st, SubType.NONE), "league")
        assert values[s0] >= fixed[s0] - 1e-9
    assert abs(evaluate_policy(MODEL, policy, RewardScheme.LEAGUE)[s0] - values[s0]) < 1e-9
    assert 0 <= values[s0] <= 3


# --- vectorised backend (#60): bit-identical to the plain loop ---------------------------

_OUTCOMES_CACHE: dict[tuple[int, State, Action], list[tuple[State, float]]] = {}


def _cached_outcomes(model, s, a):
    key = (id(model), s, a)
    outs = _OUTCOMES_CACHE.get(key)
    if outs is None:
        outs = _OUTCOMES_CACHE[key] = model.outcomes(s, a)
    return outs


def _reference(model, scheme, sub_cost, policy=None):
    """The original dict loop (q = R + sum(p * V)), for comparison."""
    by_t = defaultdict(list)
    for s in all_states():
        by_t[s.t].append(s)
    values = {s: terminal_reward(s.score_diff, scheme) for s in by_t[N_STEPS]}
    best = {}
    for t in reversed(range(N_STEPS)):
        for s in by_t[t]:
            if policy is not None:
                a = policy(s)
                values[s] = step_reward(a, sub_cost) + sum(
                    p * values[n] for n, p in _cached_outcomes(model, s, a)
                )
                continue
            best_q, best_a = float("-inf"), None
            for a in sorted(legal_actions(s), key=vi.action_preference):
                q = step_reward(a, sub_cost) + sum(
                    p * values[n] for n, p in _cached_outcomes(model, s, a)
                )
                if q > best_q + 1e-12:
                    best_q, best_a = q, a
            values[s], best[s] = best_q, best_a
    return values, best


_REF_TOY = vi.compile_model(ToyTransitionModel(random_opponent(random.Random(9)).params()))


@pytest.mark.parametrize("scheme", list(RewardScheme))
def test_vectorised_solve_and_evaluate_are_bit_identical(scheme):
    for model in (MODEL, _REF_TOY):
        values, policy = solve(model, scheme, 0.02)
        ref_values, ref_policy = _reference(model, scheme, 0.02)
        assert values == ref_values and policy == ref_policy
        for rule in BASELINES.values():
            assert (
                evaluate_policy(model, rule, scheme, 0.02)
                == _reference(model, scheme, 0.02, rule)[0]
            )


def test_float_sum_replicates_python_sum():
    rng = np.random.default_rng(0)
    x = rng.random((500, 18)) * 10.0 ** rng.integers(-6, 3, (500, 18))
    x[:, 12:] = 0.0  # padding
    assert vi._float_sum(x).tolist() == [sum(row.tolist()) for row in x]


def test_numpy_probabilities_use_plain_summation():
    class NumpyProbs:
        def outcomes(self, s, a):
            return [(nxt, np.float64(p)) for nxt, p in MODEL.outcomes(s, a)]

    model = NumpyProbs()
    values, policy = solve(model, RewardScheme.LEAGUE, 0.02)
    ref_values, ref_policy = _reference(model, RewardScheme.LEAGUE, 0.02)
    assert values == ref_values and policy == ref_policy


def test_toy_models_compile_once_per_parameters():
    a = vi.compile_model(ToyTransitionModel())
    assert vi.compile_model(ToyTransitionModel()) is a
    other = ToyTransitionModel(random_opponent(random.Random(1)).params())
    assert vi.compile_model(other) is not a
    raw_model = StanceOnlyModel()
    compiled = vi.CompiledModel(raw_model)
    assert vi.compile_model(compiled) is compiled


def test_illegal_policy_action_is_left_to_the_model():
    def always_sub(s):
        return Action(Stance.BALANCED, SubType.ATTACKING)

    with pytest.raises(ValueError):  # the toy model refuses a substitution with none left
        evaluate_policy(ToyTransitionModel(), always_sub, RewardScheme.LEAGUE, 0.02)
