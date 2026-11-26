import csv
import json
import math

import pytest

from soccer_coach.mdp.reward import RewardScheme, terminal_reward
from soccer_coach.mdp.spaces import (
    MAN_ADV_VALUES,
    MAX_SUBS,
    N_STEPS,
    SCORE_DIFF_MAX,
    SCORE_DIFF_MIN,
    Fatigue,
    State,
    SubType,
    legal_actions,
)
from soccer_coach.mdp.toy_model import ToyTransitionModel
from soccer_coach.solver.expectimax import (
    CSV_FIELDS,
    DEPTH_CSV,
    DEPTH_MD,
    TREE_JSON,
    depth1_tree,
    depth_study,
    expectimax,
    main,
    representative_state,
    sample_states,
    score_leaf,
    v_star_leaf,
)
from soccer_coach.solver.value_iteration import q_value

try:
    from test_fixtures import cached_solution
except ModuleNotFoundError:  # pragma: no cover
    from tests.test_fixtures import cached_solution

SCHEME = RewardScheme.LEAGUE
SUB_COST = 0.02
MODEL = ToyTransitionModel()


@pytest.fixture(scope="module")
def solution():
    return cached_solution("toy", SCHEME, SUB_COST)


def late_states(t):
    return [
        State(t, d, k, m, f)
        for d in range(SCORE_DIFF_MIN, SCORE_DIFF_MAX + 1)
        for k in (0, 2, MAX_SUBS)
        for m in MAN_ADV_VALUES
        for f in Fatigue
    ]


def test_v_star_leaf_depth1_reproduces_bellman_backup(solution):
    values, _ = solution
    leaf = v_star_leaf(values)
    for s in sample_states():
        v, a = expectimax(MODEL, s, 1, leaf, SCHEME, SUB_COST)
        assert v == pytest.approx(values[s], abs=1e-9)
        qs = [q_value(MODEL, values, s, b, SUB_COST) for b in legal_actions(s)]
        assert q_value(MODEL, values, s, a, SUB_COST) == pytest.approx(max(qs), abs=1e-9)


@pytest.mark.parametrize("t", [N_STEPS - 2, N_STEPS - 1])
def test_score_leaf_with_full_depth_equals_v_star(solution, t):
    values, policy = solution
    leaf = score_leaf(SCHEME)
    table = {}
    for s in late_states(t):
        steps_left = N_STEPS - s.t
        for depth in (steps_left, steps_left + 2):
            v, a = expectimax(MODEL, s, depth, leaf, SCHEME, SUB_COST, table)
            assert v == pytest.approx(values[s], abs=1e-9)
            assert a == policy[s]


def test_terminal_state_returns_reward_without_action():
    for d in range(SCORE_DIFF_MIN, SCORE_DIFF_MAX + 1):
        s = State(N_STEPS, d, 1, 0, Fatigue.MID)
        for depth in (0, 3):
            v, a = expectimax(MODEL, s, depth, lambda _: math.nan, SCHEME)
            assert v == terminal_reward(d, SCHEME)
            assert a is None


def test_depth_zero_uses_leaf_value():
    s = representative_state()
    assert expectimax(MODEL, s, 0, lambda _: 1.25, SCHEME) == (1.25, None)
    with pytest.raises(ValueError):
        expectimax(MODEL, s, -1, lambda _: 0.0, SCHEME)


def test_no_substitution_candidates_without_subs_left(solution):
    values, _ = solution
    s = State(10, 0, 0, 0, Fatigue.HIGH)
    assert all(a.sub is SubType.NONE for a in legal_actions(s))
    # a model that refuses substitutions with subs_left == 0 must never be asked for one
    for depth in (1, 2):
        _, a = expectimax(MODEL, s, depth, v_star_leaf(values), SCHEME, SUB_COST)
        assert a.sub is SubType.NONE
    tree = depth1_tree(MODEL, s, values, SCHEME, SUB_COST)
    assert len(tree["actions"]) == 3
    assert {a["action"]["sub"] for a in tree["actions"]} == {"NONE"}


def test_depth_study_v_star_exact_and_score_improves(solution):
    rows = depth_study(MODEL, SCHEME, SUB_COST, sample_states(60), solution=solution)
    by = {(r.leaf, r.depth): r for r in rows}
    for d in (1, 2, 3):
        assert by["v_star", d].match_rate == 1.0
        assert by["v_star", d].max_regret < 1e-9
        assert by["score", d].mean_regret >= 0.0
    assert by["score", 3].mean_regret <= by["score", 1].mean_regret


def test_depth1_tree_probabilities_and_q(solution):
    values, _ = solution
    s = representative_state()
    assert (s.t * 5, s.score_diff, s.subs_left) == (70, -1, 3)
    tree = depth1_tree(MODEL, s, values, SCHEME, SUB_COST)
    assert len(tree["actions"]) == 12
    for node in tree["actions"]:
        assert sum(c["prob"] for c in node["outcomes"]) == pytest.approx(1.0)
    best_q = max(node["q_v_star"] for node in tree["actions"])
    assert best_q == pytest.approx(values[s])
    assert tree["best"]["v_star"]["value"] == pytest.approx(values[s])


def test_main_writes_results(tmp_path, capsys):
    main(["--n", "20", "--out-dir", str(tmp_path)])
    with (tmp_path / DEPTH_CSV).open(encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert tuple(rows[0]) == CSV_FIELDS
    assert len(rows) == 1 + 2 * 3
    assert "backward induction" in (tmp_path / DEPTH_MD).read_text(encoding="utf-8")
    tree = json.loads((tmp_path / TREE_JSON).read_text(encoding="utf-8"))
    assert len(tree["actions"]) == 12
    assert "π* 일치율" in capsys.readouterr().out


def test_depth_study_rejects_depth_zero_and_empty_states(solution):
    model = ToyTransitionModel()
    with pytest.raises(ValueError):
        depth_study(model, depths=(0, 1), solution=solution)
    with pytest.raises(ValueError):
        depth_study(model, states=[], solution=solution)
