"""Offline regression tests for issue #5's observational action labels."""

from itertools import product
from types import SimpleNamespace

import pytest

pd = pytest.importorskip("pandas", reason="install .[data,dev] to run data tests")

from soccer_coach.data.proxies import (  # noqa: E402
    aggregate_substitutions,
    calibrate_stance_thresholds,
    classify_substitution,
    completed_final_third_pass,
    position_line,
    stance_from_field_tilt,
    substitution_changes,
)
from soccer_coach.data.statsbomb import (  # noqa: E402
    Competition,
    StatsBombCache,
    build_intervals,
    events_to_intervals,
    fatigue_training_matches,
)
from soccer_coach.mdp.spaces import Stance, SubType  # noqa: E402

LINES = ["Goalkeeper", "Center Back", "Center Midfield", "Center Forward"]


@pytest.mark.parametrize("before,after", list(product(range(4), repeat=2)))
def test_all_position_line_pairs(before, after):
    expected = (
        SubType.LIKE_FOR_LIKE
        if after == before
        else SubType.ATTACKING
        if after > before
        else SubType.DEFENSIVE
    )
    assert classify_substitution(LINES[before], LINES[after]) == expected


def test_position_ids_and_role_conventions():
    for identity in range(1, 26):
        expected = (
            0
            if identity == 1
            else (1 if identity <= 8 else 3 if identity in (17, 21, 22, 23, 24, 25) else 2)
        )
        assert position_line({"id": identity}) == expected
    assert position_line("Right Wing Back") == 1
    assert position_line("Center Attacking Midfield") == 2
    assert position_line("Left Wing") == 3
    assert position_line({"id": 0, "name": "Substitute"}) is None
    with pytest.raises(ValueError, match="positions must be known"):
        classify_substitution("Substitute", "Center Back")


@pytest.mark.parametrize(
    "changes,expected",
    [
        ([], SubType.NONE),
        ([0, 0], SubType.LIKE_FOR_LIKE),
        ([2, -1], SubType.ATTACKING),
        ([1, -2], SubType.DEFENSIVE),
        ([1, -1], SubType.LIKE_FOR_LIKE),
    ],
)
def test_multiple_substitution_net_line_rule_and_none(changes, expected):
    assert aggregate_substitutions(changes) == expected


def event(kind, minute, team="Home", period=1, **fields):
    return {
        "type": {"name": kind},
        "team": {"name": team},
        "period": period,
        "minute": minute,
        "second": 0,
        **fields,
    }


def lineup(team, base):
    return event(
        "Starting XI",
        0,
        team,
        tactics={
            "lineup": [
                {
                    "player": {"id": base + i},
                    "position": {"name": "Goalkeeper" if i == 0 else "Center Back"},
                }
                for i in range(11)
            ]
        },
    )


def test_role_inference_uses_first_future_role_and_tactical_shift():
    events = [
        lineup("Home", 0),
        event("Substitution", 10, player={"id": 1}, substitution={"replacement": {"id": 20}}),
        event(
            "Tactical Shift",
            10,
            tactics={
                "lineup": [
                    {"player": {"id": 20}, "position": {"name": "Center Forward"}},
                ]
            },
        ),
        event("Pass", 12, player={"id": 20}, position={"name": "Center Midfield"}),
    ]
    assert substitution_changes(events) == {1: (2, False)}


def test_event_roles_update_outgoing_position_and_team_scope_is_separate():
    events = [
        lineup("Home", 0),
        event("Pass", 9, player={"id": 1}, position={"name": "Center Midfield"}),
        event("Substitution", 10, player={"id": 1}, substitution={"replacement": {"id": 20}}),
        event("Pass", 11, "Away", player={"id": 20}, position={"name": "Center Forward"}),
        event("Pass", 12, player={"id": 20}, position={"name": "Center Back"}),
    ]
    assert substitution_changes(events) == {2: (-1, False)}


def test_extra_time_does_not_supply_missing_replacement_position():
    events = [
        lineup("Home", 0),
        event(
            "Substitution", 89, period=2, player={"id": 1}, substitution={"replacement": {"id": 20}}
        ),
        event("Pass", 96, period=3, player={"id": 20}, position={"name": "Center Forward"}),
    ]
    assert substitution_changes(events) == {1: (0, True)}


def test_completed_final_third_pass_definition():
    assert completed_final_third_pass(event("Pass", 1, location=[80.1, 20], pass_type="Corner"))
    assert not completed_final_third_pass(event("Pass", 1, location=[80, 20]))
    assert not completed_final_third_pass(event("Shot", 1, location=[100, 20]))
    assert not completed_final_third_pass(event("Pass", 1))
    incomplete = event("Pass", 1, location=[90, 20])
    incomplete["pass"] = {"outcome": {"name": "Incomplete"}}
    assert not completed_final_third_pass(incomplete)


def test_stance_terciles_are_training_only_and_ties_are_balanced():
    frame = pd.DataFrame(
        {
            "match_id": [1] * 4 + [2] * 2,
            "field_tilt": [0, 0.3, 0.6, 0.9, 1, 1],
        }
    )
    cutoffs = calibrate_stance_thresholds(frame, [1])
    assert cutoffs == pytest.approx((0.3, 0.6))
    frame.loc[frame.match_id == 2, "field_tilt"] = -100
    assert calibrate_stance_thresholds(frame, [1]) == cutoffs
    assert stance_from_field_tilt(0.2, cutoffs) == Stance.DEFENSIVE
    assert stance_from_field_tilt(0.3, cutoffs) == Stance.BALANCED
    assert stance_from_field_tilt(0.6, cutoffs) == Stance.BALANCED
    assert stance_from_field_tilt(0.7, cutoffs) == Stance.ATTACKING


def test_missing_training_tilt_does_not_use_held_out_and_constant_ties_remain_neutral():
    frame = pd.DataFrame({"match_id": [1, 2], "field_tilt": [float("nan"), 0.9]})
    assert calibrate_stance_thresholds(frame, [1]) is None
    assert stance_from_field_tilt(0.9, None) == Stance.BALANCED
    assert stance_from_field_tilt(float("nan"), (0.3, 0.6)) == Stance.BALANCED
    frame.loc[0, "field_tilt"] = 0.5
    cutoffs = calibrate_stance_thresholds(frame, [1])
    assert cutoffs == (0.5, 0.5)
    assert stance_from_field_tilt(0.5, cutoffs) == Stance.BALANCED


def test_interval_conversion_labels_positions_field_tilt_and_missing_evidence():
    events = [lineup("Home", 0), lineup("Away", 100)]
    events += [
        event(
            "Substitution",
            12,
            player={"id": 1},
            position={"name": "Center Back"},
            substitution={"replacement": {"id": 20}},
        ),
        event(
            "Pass", 13, player={"id": 20}, position={"name": "Center Forward"}, location=[90, 30]
        ),
        event("Substitution", 14, player={"id": 2}, substitution={"replacement": {"id": 21}}),
        event(
            "Pass", 14, player={"id": 21}, position={"name": "Center Midfield"}, location=[100, 30]
        ),
        event("Pass", 14, location=[100, 30]),
        event("Pass", 14, "Away", location=[100, 30]),
        event(
            "Substitution", 47, period=1, player={"id": 3}, substitution={"replacement": {"id": 22}}
        ),
        event("Pass", 48, period=1, location=[100, 30]),
    ]
    frame = events_to_intervals(
        events, match_id=42, teams=("Home", "Away"), stance_thresholds=(0.3, 0.7)
    )
    home = frame.query("team == 'Home'").set_index("t")
    away = frame.query("team == 'Away'").set_index("t")
    assert home.loc[2, "sub_type"] == "ATTACKING"
    assert home.loc[0, "sub_type"] == "NONE"
    assert home.loc[2, "field_tilt"] == pytest.approx(0.75)
    assert away.loc[2, "field_tilt"] == pytest.approx(0.25)
    assert home.loc[2, "stance_proxy"] == "ATTACKING"
    assert away.loc[2, "stance_proxy"] == "DEFENSIVE"
    assert home.loc[0, "stance_proxy"] == "BALANCED"
    assert pd.isna(home.loc[0, "field_tilt"])
    assert home.loc[8, "sub_type"] == "LIKE_FOR_LIKE"
    assert home.loc[8, "sub_position_missing"] == 1
    assert home.loc[8, "final_third_passes_for"] == 1
    assert home.loc[17, "final_third_passes_for"] == 0
    assert home.loc[9, "subs_left"] == 2
    assert home.loc[2, "final_third_passes_for"] == away.loc[2, "final_third_passes_against"]


def test_dataset_builder_freezes_stance_cutoffs_on_shared_training_matches(tmp_path):
    training = fatigue_training_matches(list(range(10)))

    def client(flip):
        def match_events(match_id, **kwargs):
            count = match_id + 1 if match_id in training else (10 if flip else 0)
            fixture = [lineup("Home", 0), lineup("Away", 100)]
            fixture += [event("Pass", 1, "Home", location=[90, 30]) for _ in range(count)]
            fixture += [event("Pass", 1, "Away", location=[90, 30]) for _ in range(10 - count)]
            return {str(i): item for i, item in enumerate(fixture)}

        return SimpleNamespace(
            competitions=lambda **kwargs: [{"competition_id": 43, "season_id": 3}],
            matches=lambda *args, **kwargs: [
                {
                    "match_id": match_id,
                    "home_team": {"home_team_name": "Home"},
                    "away_team": {"away_team_name": "Away"},
                }
                for match_id in range(10)
            ],
            events=match_events,
        )

    first, metadata = build_intervals(
        StatsBombCache(tmp_path / "first", client(False)),
        (Competition(43, 3, 3),),
    )
    second, changed_metadata = build_intervals(
        StatsBombCache(tmp_path / "second", client(True)),
        (Competition(43, 3, 3),),
    )
    calibration = metadata["stance_calibration"]
    assert calibration["training_match_ids"] == training
    assert (
        calibration["training_match_ids"] == metadata["fatigue_calibration"]["training_match_ids"]
    )
    assert calibration["training_observations"] == 14
    assert calibration["thresholds"] == changed_metadata["stance_calibration"]["thresholds"]
    pd.testing.assert_frame_equal(
        first[first.match_id.isin(training)],
        second[second.match_id.isin(training)],
    )
