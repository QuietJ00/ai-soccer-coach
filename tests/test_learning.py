import io
import math
import random

import numpy as np
import pytest

from soccer_coach.mdp.reward import RewardScheme, terminal_reward
from soccer_coach.mdp.spaces import Action, Fatigue, Stance, State, SubType, legal_actions
from soccer_coach.mdp.toy_model import ToyTransitionModel
from soccer_coach.sim import live
from soccer_coach.sim.baselines import never_change
from soccer_coach.sim.history import load_matches, load_transitions, record_match
from soccer_coach.sim.simulate import simulate_match
from soccer_coach.solver import dqn, train
from soccer_coach.solver.learned_model import (
    HEADS,
    N_IN,
    ModelBasedConfig,
    NeuralTransitionModel,
    fit_model,
    play_matches,
    softmax_heads,
    train_model_based,
)
from soccer_coach.solver.nn import MLP

ENV = ToyTransitionModel()
KICKOFF = State(0, 0, 5, 0, Fatigue.LOW)


def numeric_grad(f, w, i, j, eps=1e-6):
    w[i, j] += eps
    up = f()
    w[i, j] -= 2 * eps
    down = f()
    w[i, j] += eps
    return (up - down) / (2 * eps)


def test_q_network_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    net = dqn.QNetwork((8, 6), seed=1)
    x = rng.normal(size=(7, dqn.N_FEATURES))
    a, y = rng.integers(0, dqn.N_ACTIONS, 7), rng.normal(size=7)
    _, gW, _ = net.loss_and_grads(x, a, y)
    for k, (i, j) in [(0, (2, 3)), (1, (4, 1)), (2, (5, 7))]:
        num = numeric_grad(lambda: net.loss_and_grads(x, a, y)[0], net.W[k], i, j)
        assert gW[k][i, j] == pytest.approx(num, rel=1e-4, abs=1e-8)


def test_mlp_cross_entropy_gradient():
    rng = np.random.default_rng(0)
    net = MLP(N_IN, (5,), HEADS * 3, seed=2)
    x, y = rng.normal(size=(4, N_IN)), rng.integers(0, 3, (4, HEADS))
    onehot = np.zeros((4, HEADS, 3))
    for h in range(HEADS):
        onehot[np.arange(4), h, y[:, h]] = 1

    def loss():
        return -np.mean(np.sum(np.log(softmax_heads(net.predict(x))) * onehot, axis=(1, 2)))

    logits, acts = net.forward(x)
    gW, _ = net.backward(acts, ((softmax_heads(logits) - onehot) / 4).reshape(4, -1))
    assert gW[0][3, 2] == pytest.approx(numeric_grad(loss, net.W[0], 3, 2), rel=1e-4)


def test_action_table_and_legal_mask():
    assert len(set(dqn.ACTIONS)) == dqn.N_ACTIONS == 12
    for i, s in enumerate(dqn.TABLE.states[::97]):
        legal = {dqn.ACTIONS[k] for k in np.flatnonzero(dqn.TABLE.legal[dqn.TABLE.index[s]])}
        assert legal == set(legal_actions(s)), i


def test_dqn_trains_saves_and_loads(tmp_path):
    cfg = dqn.TrainConfig(episodes=300, warmup=200, eval_every=150, hidden=(16,))
    played = []
    result = dqn.train_dqn(ENV, RewardScheme.LEAGUE, cfg, played=played)
    assert len(result.curve) == 2 and all(math.isfinite(p.value) for p in result.curve)
    assert len(played) == 300 and all(t[-1][0].is_terminal for t in played)
    policy = dqn.greedy_policy(result.net)
    assert all(a in legal_actions(s) for s, a in policy.items())
    path = tmp_path / "q.npz"
    result.net.save(path, method="dqn", scheme="league")
    net, meta = dqn.QNetwork.load(path)
    assert meta == {"method": "dqn", "scheme": "league"}
    np.testing.assert_allclose(net.predict(dqn.TABLE.x), result.net.predict(dqn.TABLE.x))


def test_learned_model_is_a_valid_transition_model():
    model = NeuralTransitionModel(MLP(N_IN, (8,), HEADS * 3, seed=0))
    for a in legal_actions(KICKOFF):
        out = model.outcomes(KICKOFF, a)
        assert sum(p for _, p in out) == pytest.approx(1.0)
        assert all(s.t == 1 and s.subs_left == 5 - (a.sub is not SubType.NONE) for s, _ in out)
    with pytest.raises(ValueError):
        model.outcomes(State(3, 0, 0, 0, Fatigue.LOW), Action(Stance.BALANCED, SubType.ATTACKING))


def test_fitted_model_learns_that_attacking_scores_more():
    matches = play_matches(ENV, None, 1500, random.Random(0))
    data = [(s, a, 0.0, s2) for m in matches for (s, a), (s2, _) in zip(m, m[1:], strict=False)]
    model, _ = fit_model(data, steps=1500)
    up = {
        st: model.head_probabilities(KICKOFF, Action(st, SubType.NONE))[0][2]
        for st in (Stance.DEFENSIVE, Stance.ATTACKING)
    }
    assert up[Stance.ATTACKING] > up[Stance.DEFENSIVE]
    truth = 1 - math.exp(-ENV.goal_rates(KICKOFF, Action(Stance.ATTACKING, SubType.NONE))[0])
    assert up[Stance.ATTACKING] == pytest.approx(truth, abs=0.04)


def test_model_based_training_returns_a_full_policy():
    cfg = ModelBasedConfig(rounds=2, matches_per_round=200, fit_steps=300)
    result = train_model_based(ENV, RewardScheme.KNOCKOUT, cfg)
    assert len(result.curve) == 2 and len(result.matches) == 400
    assert all(a in legal_actions(s) for s, a in result.policy.items())
    assert len(result.policy) == sum(1 for s in dqn.TABLE.states if not s.is_terminal)


def test_history_roundtrip(tmp_path):
    path = tmp_path / "m.jsonl"
    traj = simulate_match(ENV, never_change, random.Random(1))
    record_match(path, traj, coach="x")
    record_match(path, traj, coach="x")
    assert load_matches(path) == [traj, traj]
    trans = load_transitions(path, RewardScheme.LEAGUE)
    assert len(trans) == 36
    final = traj[-1][0]
    assert trans[17][2] == terminal_reward(final.score_diff, RewardScheme.LEAGUE)


def test_train_cli_then_live_with_learned_coach(tmp_path):
    hist, weights = tmp_path / "h.jsonl", tmp_path / "w.npz"
    common = ["--history", str(hist), "--out", str(weights), "--scheme", "knockout"]
    out = io.StringIO()
    train.main([*common, "--matches", "200", "--rounds", "2", "--fit-steps", "200"], out=out)
    assert "저장" in out.getvalue() and len(load_matches(hist)) == 200
    train.main([*common, "--matches", "100", "--rounds", "1", "--fit-steps", "100", "--resume"])
    assert len(load_matches(hist)) == 300

    out = io.StringIO()
    argv = ["--coach", "learned", "--weights", str(weights), "--scheme", "knockout"]
    live.main([*argv, "--record", str(hist), "--minute", "70"], out=out)
    assert "학습(model-based)" in out.getvalue() and len(load_matches(hist)) == 301
    with pytest.raises(ValueError):
        train.load_coach(weights, RewardScheme.LEAGUE, 0.02)


def test_train_cli_rejects_zero_rounds(tmp_path):
    with pytest.raises(SystemExit):
        train.main(["--rounds", "0", "--out", str(tmp_path / "w.npz"), "--no-history"])


def test_dqn_weights_need_the_same_sub_cost(tmp_path):
    path = tmp_path / "dqn.npz"
    MLP(dqn.N_FEATURES, (4,), dqn.N_ACTIONS).save(
        path, method="dqn", scheme="league", sub_cost=0.02
    )
    train.load_coach(path, RewardScheme.LEAGUE, 0.02)
    with pytest.raises(ValueError):
        train.load_coach(path, RewardScheme.LEAGUE, 0.05)
