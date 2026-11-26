import functools
import io
import random

import numpy as np
import pytest

from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import Action, Fatigue, Stance, State, SubType, legal_actions
from soccer_coach.mdp.toy_model import ToyParams, ToyTransitionModel
from soccer_coach.sim import learn
from soccer_coach.sim.baselines import chase_or_protect, never_change
from soccer_coach.sim.benchmark import Benchmark, policy_index_of
from soccer_coach.sim.live import render
from soccer_coach.sim.opponents import held_out_opponents, random_opponent
from soccer_coach.sim.pitch import MatchEngine
from soccer_coach.sim.simulate import simulate_match
from soccer_coach.solver.encoding import ACTION_INDEX, TABLE
from soccer_coach.solver.learned_model import (
    N_DECISION,
    N_IN,
    STATE_FEATURES,
    NeuralTransitionModel,
    encode_pairs,
    fit_model,
    greedy_index,
    kickoff_value,
    plan_policy,
    plan_tensor,
    policy_from_index,
    policy_index,
    q_of,
    q_tensor,
    toy_probs,
)
from soccer_coach.solver.nn import MLP
from soccer_coach.solver.online import OnlineCoach
from soccer_coach.solver.value_iteration import compile_model, evaluate_policy, q_value, solve

try:
    from test_fixtures import cached_solution
except ModuleNotFoundError:  # pragma: no cover
    from tests.test_fixtures import cached_solution

ENV = ToyTransitionModel()
KICKOFF = State(0, 0, 5, 0, Fatigue.LOW)
L = RewardScheme.LEAGUE


@pytest.fixture(scope="module")
def solved_neural_model():
    model = NeuralTransitionModel(MLP(N_IN, (8,), 9, seed=5))
    compiled = compile_model(model)
    values, exact = solve(compiled, RewardScheme.KNOCKOUT, 0.02)
    return model, values, exact


def test_fast_planning_matches_value_iteration(solved_neural_model):
    model, values, exact = solved_neural_model
    q = q_tensor(model, RewardScheme.KNOCKOUT, 0.02)
    for s in [KICKOFF, State(11, -1, 2, 1, Fatigue.MID), State(17, 2, 0, -1, Fatigue.HIGH)]:
        for a in legal_actions(s):
            expected = q_value(model, values, s, a, 0.02)
            assert q_of(q, s)[ACTION_INDEX[a]] == pytest.approx(expected, abs=1e-12)
    planned = plan_policy(model, RewardScheme.KNOCKOUT, 0.02)
    assert planned == exact
    assert policy_from_index(policy_index(planned)) == planned


def test_toy_probs_reproduce_the_toy_model_including_extreme_params():
    for env in (
        ToyTransitionModel(random_opponent(random.Random(3)).params()),
        ToyTransitionModel(ToyParams(man_adv_us=2.0)),
    ):
        q = plan_tensor(toy_probs(env), L, 0.02)
        values, _ = solve(env, L, 0.02)
        assert kickoff_value(q) == pytest.approx(values[KICKOFF], abs=1e-12)
    env = ToyTransitionModel(random_opponent(random.Random(3)).params())
    pol = policy_index_of(chase_or_protect)
    q_rule = plan_tensor(toy_probs(env), L, 0.02, policy=pol)
    exact = evaluate_policy(env, chase_or_protect, L, 0.02)[KICKOFF]
    assert kickoff_value(q_rule, pol) == pytest.approx(exact, abs=1e-12)


def test_decision_input_is_stance_plus_substitution():
    a_idx = np.arange(12)
    x = encode_pairs(np.zeros(12, dtype=int), a_idx)[:, len(STATE_FEATURES) :]
    assert x.shape[1] == N_DECISION == 7
    assert (x.sum(axis=1) == 2).all()


def test_random_opponents_differ_and_are_described():
    rng = random.Random(0)
    a, b = random_opponent(rng), random_opponent(rng)
    assert a != b and a.params() != b.params()
    assert "상대 공격력" in a.describe()
    assert held_out_opponents(5) == held_out_opponents(5)


def test_benchmark_orders_coaches_sensibly():
    bench = Benchmark(L, 0.02, n=6)
    oracle, nominal = bench.oracle(), bench.nominal()
    rule = bench.value(policy_index_of(chase_or_protect))
    assert oracle >= nominal - 1e-9 and oracle >= rule - 1e-9


def test_untrained_coach_treats_every_decision_alike():
    coach = OnlineCoach(L)
    probs = {c.action: c.probability for c in coach.choices(KICKOFF)}
    assert sum(probs.values()) == pytest.approx(1.0)
    plain = [probs[Action(st, SubType.NONE)] for st in Stance]
    assert max(plain) == pytest.approx(min(plain))
    assert probs[Action(Stance.BALANCED, SubType.ATTACKING)] < plain[0]  # subs cost
    p_for, p_against = coach.outcome_probs(KICKOFF, Action(Stance.ATTACKING, SubType.NONE))
    assert p_for == pytest.approx(1 / 3) and p_against == pytest.approx(1 / 3)


def test_exploration_decays_with_experience():
    coach = OnlineCoach(L, explore=0.1, explore_start=0.5, explore_halflife=10)
    assert coach.epsilon == pytest.approx(0.5)
    coach.matches = [[]] * 10
    assert coach.epsilon == pytest.approx(0.3)


def test_same_seed_same_decisions_until_the_coach_learns():
    coach = OnlineCoach(L)

    def play():
        coach.start_match(7)
        return simulate_match(ENV, coach.act, random.Random(7))

    first = play()
    assert play() == first
    before = coach.outcome_probs(KICKOFF, Action(Stance.ATTACKING, SubType.NONE))
    coach.learn(first)
    assert coach.outcome_probs(KICKOFF, Action(Stance.ATTACKING, SubType.NONE)) != before


# A deliberately wrong prior: weaker tactics, fewer goals, no fatigue effect.
WRONG_PRIOR = ToyTransitionModel(
    ToyParams(
        base_rate=0.8 * 1.35 / 18,
        stance_us={Stance.DEFENSIVE: 0.8, Stance.BALANCED: 1.0, Stance.ATTACKING: 1.15},
        stance_them={Stance.DEFENSIVE: 0.9, Stance.BALANCED: 1.0, Stance.ATTACKING: 1.25},
        fatigue_us={f: 1.0 for f in Fatigue},
        fatigue_them={f: 1.0 for f in Fatigue},
        fatigue_rise_prob=(0.1, 0.1),
    )
)


def test_coach_with_a_wrong_prior_improves_against_one_opponent():
    """Prior + correction: starts as the (wrong) prior, experience moves it towards the
    opponent's own optimum and it never falls far below where it started (#61)."""
    env = ToyTransitionModel(random_opponent(random.Random(7)).params())
    probs = toy_probs(env)

    def value(coach):
        idx = coach.policy_index()
        return kickoff_value(plan_tensor(probs, L, 0.02, idx), idx)

    coach = OnlineCoach.with_prior(L, WRONG_PRIOR, fit_steps=60)
    start, values = value(coach), []
    for m in range(1, 201):
        coach.start_match(m)
        coach.learn(simulate_match(env, coach.act, random.Random(m)))
        if m % 50 == 0:
            values.append(value(coach))
    assert min(values) > start - 0.01
    assert values[-1] > start + 0.04
    assert values[-1] <= kickoff_value(plan_tensor(probs, L, 0.02)) + 1e-9


def test_untrained_coach_is_benchmarked_as_never_change():
    """R-02: with every decision tied it must not be scored as "always defend"."""
    bench = Benchmark(L, 0.02, n=10)
    assert bench.value(OnlineCoach(L).policy_index()) == pytest.approx(
        bench.value(policy_index_of(never_change))
    )


def test_save_and_load_keep_the_coach(tmp_path):
    coach = OnlineCoach(L)
    coach.start_match(1)
    coach.learn(simulate_match(ENV, coach.act, random.Random(1)))
    coach.save(tmp_path)
    again = OnlineCoach.load(tmp_path, L)
    assert again.matches == coach.matches
    assert again.choices(KICKOFF) == coach.choices(KICKOFF)
    with pytest.raises(ValueError):
        OnlineCoach.load(tmp_path, RewardScheme.KNOCKOUT)


def test_panel_shows_choice_probabilities():
    coach = OnlineCoach(L)
    frame = next(MatchEngine(ENV, coach.act, seed=2, advisor=coach.advisor).frames())
    assert len(frame.options[0]) == 3
    assert "%" in render(frame, L, color=False)


def test_learn_cli_random_opponents_and_continue(tmp_path, monkeypatch):
    monkeypatch.setattr(learn, "Benchmark", functools.partial(Benchmark, n=6))
    argv = ["--dir", str(tmp_path), "--matches", "2", "--practice", "1", "--no-anim"]
    out = io.StringIO()
    learn.main([*argv, "--fresh"], out=out)
    text = out.getvalue()
    assert "사전지식(toy" in text and "상대 공개" in text
    assert "2번째 경기 끝" in text and "[경기별 학습 기록]" in text
    assert "지금까지 4경기" in text  # 2 watched + 2 practice
    out = io.StringIO()
    learn.main([*argv, "--matches", "1", "--same-seed"], out=out)
    assert "이어서 씀" in out.getvalue() and "지금까지 6경기" in out.getvalue()


def test_old_saved_models_are_rejected():
    old = MLP(len(STATE_FEATURES) + 12, (4,), 9)
    with pytest.raises(ValueError):
        NeuralTransitionModel(old)


def test_table_covers_every_state():
    assert len(TABLE.states) == len(set(TABLE.states))


def test_learn_cli_moves_an_unloadable_coach_aside(tmp_path, monkeypatch):
    monkeypatch.setattr(learn, "Benchmark", functools.partial(Benchmark, n=6))
    (tmp_path / "online").mkdir()
    MLP(len(STATE_FEATURES) + 12, (4,), 9).save(tmp_path / "online" / "coach.npz", scheme="league")
    out = io.StringIO()
    learn.main(["--dir", str(tmp_path / "online"), "--matches", "1", "--no-anim"], out=out)
    assert "새로 시작" in out.getvalue() and (tmp_path / "online.old").exists()


# --- R-02 / R-03 / R-07 (#61) ------------------------------------------------------------


def test_greedy_ties_go_to_balanced_no_sub_like_value_iteration():
    coach = OnlineCoach(L)  # untrained: the three no-sub decisions tie exactly
    idx = coach.policy_index()
    balanced = ACTION_INDEX[Action(Stance.BALANCED, SubType.NONE)]
    assert (idx == balanced).all()
    assert coach.choices(KICKOFF)[0].action == Action(Stance.BALANCED, SubType.NONE)
    q = plan_tensor(toy_probs(ENV), L, 0.02)
    _, policy = cached_solution("toy", L, 0.02)
    assert (greedy_index(q) == policy_index_of(policy)).all()


def test_choice_seed_seeds_exploration_before_start_match():
    def draws(seed):
        coach = OnlineCoach(L, choice_seed=seed)
        return [coach.act(KICKOFF) for _ in range(30)]

    assert draws(3) == draws(3)
    assert draws(3) != draws(4)


def test_decide_reports_exploration_not_ties():
    coach = OnlineCoach(L, explore=0.0, explore_start=0.0)
    coach.start_match(0)
    assert not any(coach.decide(KICKOFF)[1] for _ in range(20))  # ties, never exploration
    coach = OnlineCoach(L, explore=1.0, explore_start=1.0)
    assert all(coach.decide(KICKOFF)[1] for _ in range(20))


def test_load_restores_saved_settings_unless_overridden(tmp_path):
    OnlineCoach(L, explore=0.3, sub_cost=0.05).save(tmp_path)
    again = OnlineCoach.load(tmp_path, L)
    assert (again.explore, again.sub_cost) == (0.3, 0.05)
    override = OnlineCoach.load(tmp_path, L, explore=0.2)
    assert (override.explore, override.sub_cost) == (0.2, 0.05)


def test_terminal_state_has_no_choices():
    with pytest.raises(ValueError):
        OnlineCoach(L).choices(State(18, 0, 3, 0, Fatigue.HIGH))


def test_fit_model_rejects_empty_data():
    with pytest.raises(ValueError):
        fit_model([])


def test_learn_cli_rejects_bad_subs(tmp_path):
    with pytest.raises(SystemExit):
        learn.main(["--dir", str(tmp_path), "--subs", "9", "--no-anim"], out=io.StringIO())


# --- R-16 (#61): faster paths give the same answers -------------------------------------


def test_predict_all_matches_running_every_pair():
    from soccer_coach.solver.learned_model import predict_all, softmax_heads

    net = MLP(N_IN, (8,), 9, seed=4)
    n = len(TABLE.states)
    s_idx = np.repeat(np.arange(n), len(ACTION_INDEX))
    a_idx = np.tile(np.arange(len(ACTION_INDEX)), n)
    full = softmax_heads(net.predict(encode_pairs(s_idx, a_idx))).reshape(predict_all(net).shape)
    assert np.allclose(predict_all(net), full, atol=1e-14)


def test_incremental_experience_equals_rebuilding_it():
    from soccer_coach.sim.history import to_transitions

    coach = OnlineCoach(L, fit_steps=5)
    for m in range(3):
        coach.learn(simulate_match(ENV, coach.act, random.Random(m)))
    assert coach._data == to_transitions(coach.matches, L, 0.02)


# --- prior + correction coach (#61) -------------------------------------------------------


def test_prior_from_outcomes_matches_the_toy_shortcut():
    from soccer_coach.solver.learned_model import _head_probs, prior_logits

    env = ToyTransitionModel(random_opponent(random.Random(5)).params())
    fast = prior_logits(env)
    slow = np.log(np.clip(_head_probs(env), 1e-9, 1)).reshape(fast.shape)
    live = np.array([not s.is_terminal for s in TABLE.states])
    assert np.allclose(np.exp(fast[live]), np.exp(slow[live]), atol=1e-12)


def test_coach_with_prior_starts_as_the_prior_model():
    coach = OnlineCoach.with_prior(L, ENV)
    assert (coach.policy_index() == greedy_index(plan_tensor(toy_probs(ENV), L, 0.02))).all()
    assert kickoff_value(coach.q) == pytest.approx(
        kickoff_value(plan_tensor(toy_probs(ENV), L, 0.02))
    )


def test_prior_coach_save_and_load(tmp_path):
    coach = OnlineCoach.with_prior(L, ENV, prior_strength=7.0)
    coach.learn(simulate_match(ENV, coach.act, random.Random(2)))
    coach.save(tmp_path)
    again = OnlineCoach.load(tmp_path, L)
    assert again.prior_strength == 7.0 and np.array_equal(again.prior, coach.prior)
    assert again.choices(KICKOFF) == coach.choices(KICKOFF)
    OnlineCoach(L).save(tmp_path)  # saving a coach without a prior removes the old one
    assert OnlineCoach.load(tmp_path, L).prior is None


def test_learn_cli_can_start_without_prior(tmp_path, monkeypatch):
    monkeypatch.setattr(learn, "Benchmark", functools.partial(Benchmark, n=6))
    out = io.StringIO()
    learn.main(["--dir", str(tmp_path), "--matches", "1", "--no-anim", "--prior", "none"], out=out)
    assert "학습 안 된 코치로 시작" in out.getvalue()
    assert OnlineCoach.load(tmp_path, L).prior is None
