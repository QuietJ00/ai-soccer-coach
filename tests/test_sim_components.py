"""Unit tests closing coverage gaps across models, opponents, history, benchmark, learn, and ui."""

from __future__ import annotations

import argparse
import io
import json
import random

import numpy as np
import pytest

from soccer_coach.data.transition_model import DataTransitionModel
from soccer_coach.mdp.policy import policy_fn
from soccer_coach.mdp.reward import RewardScheme, step_reward, terminal_reward
from soccer_coach.mdp.spaces import Action, Fatigue, Stance, State, SubType, initial_state
from soccer_coach.mdp.toy_model import ToyParams, ToyTransitionModel
from soccer_coach.sim import benchmark, learn
from soccer_coach.sim.baselines import BASELINES, chase_or_protect, habitual_subs, never_change
from soccer_coach.sim.history import (
    load_matches,
    load_transitions,
    record_match,
    record_matches,
    to_transitions,
)
from soccer_coach.sim.models import DEFAULT_MODEL, MODEL_KO, MODEL_NAMES, load_model, load_models
from soccer_coach.sim.opponents import Opponent, held_out_opponents, random_opponent
from soccer_coach.sim.simulate import simulate_match
from soccer_coach.sim.ui import outcome_ko, parse_score, reward_unit, short_ko
from soccer_coach.solver.online import REFERENCE_STATES, OnlineCoach


def test_policy_fn_adapts_dict_and_callable():
    s = initial_state()
    a = Action(Stance.ATTACKING, SubType.NONE)
    assert policy_fn({s: a})(s) == a
    assert policy_fn(never_change)(s) == Action(Stance.BALANCED, SubType.NONE)


def test_models_registry_and_loaders():
    assert DEFAULT_MODEL == "toy"
    assert MODEL_NAMES == ("toy", "data", "hybrid")
    assert set(MODEL_KO) == set(MODEL_NAMES)
    loaded = load_models(("toy", "hybrid"))
    assert set(loaded) == {"toy", "hybrid"}
    assert isinstance(loaded["toy"], ToyTransitionModel)
    assert isinstance(loaded["hybrid"], DataTransitionModel)
    with pytest.raises(ValueError, match="unknown model"):
        load_model("invalid")  # type: ignore[arg-type]


def test_opponent_params_and_description_branches():
    base = ToyParams()
    opp = Opponent(
        attack_us=1.2,
        attack_them=0.8,
        counter=1.2,
        low_block=0.9,
        press_when_behind=0.25,
        fatigue_first_half=0.04,
        fatigue_second_half=0.30,
        red_card=0.005,
    )
    p = opp.params()
    assert p.stance_us[Stance.BALANCED] == pytest.approx(base.stance_us[Stance.BALANCED] * 1.2)
    assert p.stance_us[Stance.ATTACKING] == pytest.approx(
        base.stance_us[Stance.ATTACKING] * 1.2 * 0.9
    )
    assert p.stance_them[Stance.BALANCED] == pytest.approx(base.stance_them[Stance.BALANCED] * 0.8)
    assert p.stance_them[Stance.ATTACKING] == pytest.approx(
        base.stance_them[Stance.ATTACKING] * 0.8 * 1.2
    )
    assert p.score_effect_them == 0.25
    assert p.fatigue_rise_prob == (0.04, 0.30)
    assert p.red_card_prob_us == 0.005 and p.red_card_prob_them == 0.005

    desc_high = opp.describe()
    assert "우리 공격력 x1.20" in desc_high and "상대 공격력 x0.80" in desc_high
    assert "역습 강함" in desc_high and "밀집수비 강함" in desc_high
    assert "지면 압박 강함" in desc_high and "체력 소모 빠름" in desc_high

    mild = Opponent(1.0, 1.0, 0.90, 1.10, 0.05, 0.05, 0.12, 0.004).describe()
    assert "역습 약함" in mild and "밀집수비 약함" in mild
    assert "지면 압박 약함" in mild and "체력 소모 느림" in mild

    mid = Opponent(1.0, 1.0, 1.0, 1.0, 0.12, 0.05, 0.20, 0.004).describe()
    assert mid.count("보통") == 4

    rng = random.Random(42)
    drawn = [random_opponent(rng) for _ in range(10)]
    for item in drawn:
        outs = ToyTransitionModel(item.params()).outcomes(
            initial_state(), Action(Stance.BALANCED, SubType.NONE)
        )
        assert sum(prob for _, prob in outs) == pytest.approx(1.0)
    assert len(held_out_opponents(4, seed=1)) == 4
    assert held_out_opponents(4, seed=1) != held_out_opponents(4, seed=2)


def test_history_blank_lines_validation_and_rewards(tmp_path):
    env = ToyTransitionModel()
    t1 = simulate_match(env, habitual_subs, random.Random(2))
    t2 = simulate_match(env, never_change, random.Random(3))
    path = tmp_path / "sub" / "matches.jsonl"
    record_match(path, t1, coach="hab", seed=2)
    path.write_text(path.read_text(encoding="utf-8") + "\n   \n", encoding="utf-8")
    record_matches(path, [t2], coach="never", seed=3)
    assert load_matches(path) == [t1, t2]

    trans = load_transitions(path, RewardScheme.KNOCKOUT, sub_cost=0.05)
    assert len(trans) == 36
    assert trans == to_transitions([t1, t2], RewardScheme.KNOCKOUT, sub_cost=0.05)
    for idx, (_s, a, r, s2) in enumerate(trans):
        expected = step_reward(a, 0.05) + (
            terminal_reward(s2.score_diff, RewardScheme.KNOCKOUT) if s2.is_terminal else 0.0
        )
        assert r == pytest.approx(expected), idx

    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"states": [[0, 0, 5, 0, 0]], "actions": [[1, 0]]}) + "\n")
    with pytest.raises(ValueError, match="one more state than actions"):
        load_matches(bad)


def test_benchmark_helpers_fallback_and_cli(capsys):
    toy = ToyTransitionModel()

    class WrappedToy:
        def outcomes(self, s, a):
            return toy.outcomes(s, a)

    fast_idx = benchmark.planned_policy_index(toy, RewardScheme.LEAGUE, 0.02)
    generic_idx = benchmark.planned_policy_index(WrappedToy(), RewardScheme.LEAGUE, 0.02)
    assert np.array_equal(fast_idx, generic_idx)

    rule_idx = benchmark.policy_index_of(chase_or_protect)
    dict_pol = {
        State(0, 0, 5, 0, Fatigue.LOW): Action(Stance.ATTACKING, SubType.NONE),
    }
    assert (
        benchmark.policy_index_of(dict_pol)[0, 2, 5, 1, 0]
        == benchmark.policy_index_of(lambda _: Action(Stance.ATTACKING, SubType.NONE))[
            0, 2, 5, 1, 0
        ]
    )
    assert rule_idx.shape == (18, 5, 6, 3, 3)

    rows = benchmark.benchmark_rows("toy", RewardScheme.KNOCKOUT, 0.02, n=3, seed=9)
    assert len(rows) == 2 + len(BASELINES)
    oracle_val = rows[0][1]
    assert all(val <= oracle_val + 1e-9 for _, val in rows[1:])

    benchmark.main(["--model", "toy", "--scheme", "knockout", "--n", "2", "--seed", "5"])
    out = capsys.readouterr().out
    assert "벤치마크" in out and "knockout" in out and "oracle" in out


def test_learn_and_ui_formatting_helpers(tmp_path):
    assert short_ko(Action(Stance.DEFENSIVE, SubType.NONE)) == "수비"
    assert short_ko(Action(Stance.ATTACKING, SubType.ATTACKING)) == "공격+공격수"
    assert learn.result_text(2, 0) == "2:0 승"
    assert learn.result_text(1, 1) == "1:1 무"
    assert learn.result_text(0, 3) == "0:3 패"
    assert outcome_ko(1, long=True) == "승리"
    assert outcome_ko(0, long=True) == "무승부"
    assert outcome_ko(-1, long=True) == "패배"
    assert reward_unit(RewardScheme.LEAGUE) == "기대승점"
    assert reward_unit(RewardScheme.KNOCKOUT, space=True) == "기대 보상"

    for bad in ("two-one", "1", "-1-0"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_score(bad)

    coach = OnlineCoach(RewardScheme.LEAGUE)
    before = learn.beliefs(coach)
    assert set(before) == {label for label, _ in REFERENCE_STATES}
    after = dict(before)
    first_label = REFERENCE_STATES[0][0]
    after[first_label] = (Action(Stance.ATTACKING, SubType.NONE), 1.2, 0.25, 0.15)
    decisions = [
        (State(0, 0, 5, 0, Fatigue.LOW), Action(Stance.BALANCED, SubType.NONE), False),
        (State(1, 0, 5, 0, Fatigue.LOW), Action(Stance.ATTACKING, SubType.NONE), True),
    ]
    opp = held_out_opponents(1, seed=0)[0]
    summary = learn.match_summary(
        1, (2, 1), opp, decisions, before, after, (0.95, 1.05), (1.35, 1.20), practice=3, learned=4
    )
    assert "우리 2:1 승" in summary and "연습 3경기" in summary
    assert "5' 공격*" in summary and "→ 공격" in summary
    table = learn.progress_table(
        [("학습 전", "", "", 0.95), ("1번째", "2:1 승", "공격 x1.00", 1.05)]
    )
    assert "[경기별 학습 기록]" in table and "1.050" in table

    with pytest.raises(SystemExit):
        learn.main(["--dir", str(tmp_path), "--minute", "7", "--no-anim"], out=io.StringIO())
