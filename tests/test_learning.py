import io
import math
import random

import numpy as np
import pytest

from soccer_coach.mdp.reward import RewardScheme, terminal_reward
from soccer_coach.mdp.spaces import (
    N_STEPS,
    Action,
    Fatigue,
    Stance,
    State,
    SubType,
    legal_actions,
)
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
from soccer_coach.solver.nn import MLP, Adam, blend

ENV = ToyTransitionModel()
KICKOFF = State(0, 0, 5, 0, Fatigue.LOW)


def numeric_grad(f, arr, idx, eps=1e-6):
    arr[idx] += eps
    up = f()
    arr[idx] -= 2 * eps
    down = f()
    arr[idx] += eps
    return (up - down) / (2 * eps)


def test_q_network_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    net = dqn.QNetwork((8, 6), seed=1)
    x = rng.normal(size=(7, dqn.N_FEATURES))
    a, y = rng.integers(0, dqn.N_ACTIONS, 7), rng.normal(size=7)
    _, gW, gb = net.loss_and_grads(x, a, y)
    for k, (i, j) in [(0, (2, 3)), (1, (4, 1)), (2, (5, 7))]:
        num = numeric_grad(lambda: net.loss_and_grads(x, a, y)[0], net.W[k], (i, j))
        assert gW[k][i, j] == pytest.approx(num, rel=1e-4, abs=1e-8)
    for k, j in [(0, 3), (1, 2), (2, int(a[0]))]:
        num_b = numeric_grad(lambda: net.loss_and_grads(x, a, y)[0], net.b[k], (j,))
        assert gb[k][j] == pytest.approx(num_b, rel=1e-4, abs=1e-8)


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
    gW, gb = net.backward(acts, ((softmax_heads(logits) - onehot) / 4).reshape(4, -1))
    assert gW[0][3, 2] == pytest.approx(numeric_grad(loss, net.W[0], (3, 2)), rel=1e-4)
    for k, j in [(0, 1), (0, 4), (1, 0), (1, 7)]:
        assert gb[k][j] == pytest.approx(numeric_grad(loss, net.b[k], (j,)), rel=1e-4, abs=1e-8)


def test_nn_adam_blend_and_copy():
    rng = np.random.default_rng(3)
    net = MLP(4, (6,), 2, seed=3)
    avg = net.copy()
    x, target = rng.normal(size=(8, 4)), rng.normal(size=(8, 2))
    opt = Adam(net, lr=1e-2)

    def mse():
        return float(0.5 * np.mean((net.predict(x) - target) ** 2))

    before = mse()
    for _ in range(15):
        out, acts = net.forward(x)
        gW, gb = net.backward(acts, (out - target) / len(x))
        opt.step(net, gW, gb)
    assert mse() < before
    assert any(np.any(b != 0.0) for b in net.b)

    ref_b0 = 0.75 * avg.b[0] + 0.25 * net.b[0]
    ref_w0 = 0.75 * avg.W[0] + 0.25 * net.W[0]
    blend(avg, net, 0.75)
    np.testing.assert_allclose(avg.b[0], ref_b0)
    np.testing.assert_allclose(avg.W[0], ref_w0)


def test_action_table_and_legal_mask():
    assert len(set(dqn.ACTIONS)) == dqn.N_ACTIONS == 12
    for i, s in enumerate(dqn.TABLE.states[::97]):
        legal = {dqn.ACTIONS[k] for k in np.flatnonzero(dqn.TABLE.legal[dqn.TABLE.index[s]])}
        assert legal == set(legal_actions(s)), i


def test_dqn_advisor_orders_legal_actions():
    net = dqn.QNetwork((8,), seed=4)
    adv = dqn.advisor(net)
    table = dqn.q_table(net)

    opts = adv(KICKOFF)
    assert len(opts) == 12
    assert [q for _, q in opts] == sorted((q for _, q in opts), reverse=True)
    for act, q in opts:
        assert q == pytest.approx(float(table[dqn.TABLE.index[KICKOFF], dqn.ACTION_INDEX[act]]))

    no_subs = State(10, -1, 0, 0, Fatigue.MID)
    opts_no_subs = adv(no_subs)
    assert len(opts_no_subs) == 3
    assert all(act.sub is SubType.NONE for act, _ in opts_no_subs)

    assert adv(State(N_STEPS, 0, 2, 0, Fatigue.HIGH)) == ()


def test_dqn_trains_saves_and_loads(tmp_path):
    cfg = dqn.TrainConfig(episodes=100, warmup=50, eval_every=50, hidden=(12,))
    played = []
    result = dqn.train_dqn(ENV, RewardScheme.LEAGUE, cfg, played=played)
    assert len(result.curve) == 2 and all(math.isfinite(p.value) for p in result.curve)
    assert len(played) == 100 and all(t[-1][0].is_terminal for t in played)
    policy = dqn.greedy_policy(result.net)
    assert all(a in legal_actions(s) for s, a in policy.items())
    path = tmp_path / "q.npz"
    result.net.save(path, method="dqn", scheme="league")
    net, meta = dqn.QNetwork.load(path)
    assert isinstance(net, dqn.QNetwork)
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
    matches = play_matches(ENV, None, 800, random.Random(0))
    data = [(s, a, 0.0, s2) for m in matches for (s, a), (s2, _) in zip(m, m[1:], strict=False)]
    model, _ = fit_model(data, steps=800)
    up = {
        st: model.head_probabilities(KICKOFF, Action(st, SubType.NONE))[0][2]
        for st in (Stance.DEFENSIVE, Stance.ATTACKING)
    }
    assert up[Stance.ATTACKING] > up[Stance.DEFENSIVE]
    lam_us, lam_them = ENV.goal_rates(KICKOFF, Action(Stance.ATTACKING, SubType.NONE))
    p_us, p_them = 1 - math.exp(-lam_us), 1 - math.exp(-lam_them)
    truth = p_us * (1 - p_them)
    assert up[Stance.ATTACKING] == pytest.approx(truth, abs=0.04)


def test_model_based_training_returns_a_full_policy():
    cfg = ModelBasedConfig(rounds=2, matches_per_round=50, fit_steps=100)
    result = train_model_based(ENV, RewardScheme.KNOCKOUT, cfg)
    assert len(result.curve) == 2 and len(result.matches) == 100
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
    train.main([*common, "--matches", "40", "--rounds", "2", "--fit-steps", "60"], out=out)
    assert "저장" in out.getvalue() and len(load_matches(hist)) == 40
    train.main(
        [*common, "--matches", "20", "--rounds", "1", "--fit-steps", "40", "--resume"],
        out=io.StringIO(),
    )
    assert len(load_matches(hist)) == 60

    out = io.StringIO()
    argv = ["--coach", "learned", "--weights", str(weights), "--scheme", "knockout"]
    live.main([*argv, "--record", str(hist), "--minute", "70"], out=out)
    assert "학습(model-based)" in out.getvalue() and len(load_matches(hist)) == 61
    with pytest.raises(ValueError):
        train.load_coach(weights, RewardScheme.LEAGUE, 0.02)


def test_train_cli_dqn_resume_and_live(tmp_path, monkeypatch):
    hist, weights = tmp_path / "dqn_h.jsonl", tmp_path / "dqn_w.npz"
    common = ["--method", "dqn", "--history", str(hist), "--out", str(weights), "--warmup", "20"]

    real_train_dqn = dqn.train_dqn
    received_nets: list[dqn.QNetwork | None] = []

    def spy_train_dqn(*args, **kwargs):
        net_arg = kwargs.get("net")
        received_nets.append(None if net_arg is None else net_arg.copy())
        return real_train_dqn(*args, **kwargs)

    monkeypatch.setattr(dqn, "train_dqn", spy_train_dqn)

    out = io.StringIO()
    train.main([*common, "--matches", "16", "--seed", "0"], out=out)
    assert "Deep Q-Network" in out.getvalue() and len(load_matches(hist)) == 16
    assert received_nets == [None]

    init_net = dqn.QNetwork(seed=0)
    first_net, first_meta = dqn.QNetwork.load(weights)
    assert first_meta["matches"] == 16
    assert not np.allclose(first_net.W[0], init_net.W[0])
    assert any(np.any(b != 0.0) for b in first_net.b)

    out_resume = io.StringIO()
    train.main([*common, "--matches", "8", "--seed", "1", "--resume"], out=out_resume)
    assert "이어서 학습" in out_resume.getvalue() and len(load_matches(hist)) == 24
    assert len(received_nets) == 2 and isinstance(received_nets[1], dqn.QNetwork)
    for got_w, saved_w in zip(received_nets[1].W, first_net.W, strict=True):
        np.testing.assert_allclose(got_w, saved_w)
    for got_b, saved_b in zip(received_nets[1].b, first_net.b, strict=True):
        np.testing.assert_allclose(got_b, saved_b)

    resumed_net, resumed_meta = dqn.QNetwork.load(weights)
    assert resumed_meta["matches"] == 24
    assert not np.allclose(resumed_net.W[0], first_net.W[0])
    assert not np.allclose(resumed_net.b[-1], first_net.b[-1])
    reinit_dist = np.linalg.norm(resumed_net.W[0] - dqn.QNetwork(seed=1).W[0])
    assert np.linalg.norm(resumed_net.W[0] - first_net.W[0]) < reinit_dist

    loaded = train.load_coach(weights, RewardScheme.LEAGUE, 0.02)
    assert loaded.method == "dqn"
    assert len(loaded.options(KICKOFF)) == 12

    live_out = io.StringIO()
    live.main(["--coach", "dqn", "--weights", str(weights), "--minute", "75"], out=live_out)
    assert "학습(DQN)" in live_out.getvalue()

    with pytest.raises(SystemExit):
        train.main([*common, "--matches", "4", "--sub-cost", "0.09", "--resume"], out=io.StringIO())


def test_train_cli_rejects_bad_args_and_unknown_method(tmp_path):
    with pytest.raises(SystemExit):
        train.main(["--rounds", "0", "--out", str(tmp_path / "w.npz"), "--no-history"])
    with pytest.raises(SystemExit):
        train.main(["--matches", "0", "--out", str(tmp_path / "w.npz"), "--no-history"])
    bad = tmp_path / "bad.npz"
    MLP(dqn.N_FEATURES, (4,), dqn.N_ACTIONS).save(bad, method="other", scheme="league")
    with pytest.raises(ValueError, match="unknown method"):
        train.load_coach(bad, RewardScheme.LEAGUE, 0.02)


def test_dqn_weights_need_the_same_sub_cost(tmp_path):
    path = tmp_path / "dqn.npz"
    MLP(dqn.N_FEATURES, (4,), dqn.N_ACTIONS).save(
        path, method="dqn", scheme="league", sub_cost=0.02
    )
    train.load_coach(path, RewardScheme.LEAGUE, 0.02)
    with pytest.raises(ValueError):
        train.load_coach(path, RewardScheme.LEAGUE, 0.05)
