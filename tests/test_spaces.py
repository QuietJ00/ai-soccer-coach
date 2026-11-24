from soccer_coach.mdp.spaces import (
    MAX_SUBS,
    N_STEPS,
    State,
    SubType,
    all_states,
    clip_score_diff,
    initial_state,
    legal_actions,
)


def test_clip_score_diff():
    assert clip_score_diff(5) == 2
    assert clip_score_diff(-3) == -2
    assert clip_score_diff(1) == 1


def test_state_count():
    assert len(all_states()) == (N_STEPS + 1) * 5 * (MAX_SUBS + 1) * 3 * 3


def test_no_actions_at_full_time():
    s = initial_state()
    assert legal_actions(State(N_STEPS, 0, 3, 0, s.fatigue)) == []


def test_no_subs_when_none_left():
    s = initial_state()
    acts = legal_actions(State(10, 0, 0, 0, s.fatigue))
    assert acts and all(a.sub is SubType.NONE for a in acts)
    assert len(legal_actions(s)) == 3 * len(SubType)
