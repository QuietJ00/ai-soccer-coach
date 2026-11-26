"""Offline regression tests for issue #5's observational action labels."""

from itertools import product
from types import SimpleNamespace

import pytest

pd = pytest.importorskip("pandas", reason="install .[data,dev] to run data tests")

from soccer_coach.data.proxies import (  # noqa: E402
    aggregate_substitutions,
    classify_substitution,
    completed_final_third_pass,
    formation_from_tactics,
    parse_formation,
    position_line,
    substitution_changes,
)
from soccer_coach.data.statsbomb import (  # noqa: E402
    Competition,
    StatsBombCache,
    build_intervals,
    events_to_intervals,
)
from soccer_coach.mdp.spaces import SubType  # noqa: E402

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
        assert position_line(identity) == expected
    assert position_line("Right Wing Back") == 1
    assert position_line("Center Attacking Midfield") == 2
    assert position_line("Left Wing") == 3
    assert position_line({"id": 0, "name": "Substitute"}) is None
    with pytest.raises(ValueError, match="positions must be known"):
        classify_substitution("Substitute", "Center Back")


@pytest.mark.parametrize("position", [True, False, {"id": True}, {"id": False}])
def test_boolean_position_ids_are_unknown(position):
    assert position_line(position) is None


@pytest.mark.parametrize("identity", [18, 19, 20])
@pytest.mark.parametrize("wrapped", [False, True])
def test_integer_attacking_midfield_roles_count_as_attackers(identity, wrapped):
    shape = formation_from_tactics(
        {"formation": 4231, "lineup": [{"position": {"id": identity} if wrapped else identity}]}
    )
    assert shape.attackers == 1
    assert shape.count_source == "lineup_roles"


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
            "formation": 442,
            "lineup": [
                {
                    "player": {"id": base + i},
                    "position": {
                        "name": "Goalkeeper"
                        if i == 0
                        else ("Center Forward" if i >= 9 else "Center Back")
                    },
                }
                for i in range(11)
            ],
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
    frame = events_to_intervals(events, match_id=42, teams=("Home", "Away"))
    home = frame.query("team == 'Home'").set_index("t")
    away = frame.query("team == 'Away'").set_index("t")
    assert home.loc[2, "sub_type"] == "ATTACKING"
    assert home.loc[0, "sub_type"] == "NONE"
    assert home.loc[2, "field_tilt"] == pytest.approx(0.75)
    assert away.loc[2, "field_tilt"] == pytest.approx(0.25)
    assert home.loc[2, "stance_proxy"] == "BALANCED"
    assert away.loc[2, "stance_proxy"] == "BALANCED"
    assert home.loc[0, "stance_proxy"] == "BALANCED"
    assert pd.isna(home.loc[0, "field_tilt"])
    assert home.loc[8, "sub_type"] == "LIKE_FOR_LIKE"
    assert home.loc[8, "sub_position_missing"] == 1
    assert home.loc[8, "final_third_passes_for"] == 1
    assert home.loc[17, "final_third_passes_for"] == 0
    assert home.loc[9, "subs_left"] == 2
    assert home.loc[2, "final_third_passes_for"] == away.loc[2, "final_third_passes_against"]


@pytest.mark.parametrize(
    "raw,tiers,attackers",
    [
        (442, (4, 4, 2), 2),
        (433, (4, 3, 3), 3),
        ("4-2-3-1", (4, 2, 3, 1), 4),
        (3421, (3, 4, 2, 1), 3),
        ("41212", (4, 1, 2, 1, 2), 3),
        (441, (4, 4, 1), 1),
    ],
)
def test_formation_parsing_and_explicit_digit_fallback(raw, tiers, attackers):
    assert parse_formation(raw) == tiers
    shape = formation_from_tactics({"formation": raw})
    assert shape.attackers == attackers
    assert shape.count_source == "formation_digits"


@pytest.mark.parametrize("raw", [None, True, 0, 44, 4033, 4322, 433.0, "4-x-2", "４３３"])
def test_invalid_formations_are_rejected_and_remain_missing(raw):
    with pytest.raises(ValueError):
        parse_formation(raw)
    assert formation_from_tactics({"formation": raw}) is None


def test_formation_counts_fw_wingers_attacking_midfield_from_roles():
    roles = [
        "Goalkeeper",
        "Right Back",
        "Center Back",
        "Center Back",
        "Left Back",
        "Right Center Midfield",
        "Left Center Midfield",
        "Right Wing",
        "Center Attacking Midfield",
        "Left Wing",
        "Center Forward",
    ]
    tactics = {"formation": 4231, "lineup": [{"position": {"name": role}} for role in roles]}
    assert formation_from_tactics(tactics).attackers == 4
    assert formation_from_tactics(tactics).count_source == "lineup_roles"
    roles[7:10] = ["Right Midfield", "Center Midfield", "Left Midfield"]
    tactics = {"formation": 4141, "lineup": [{"position": {"name": role}} for role in roles]}
    assert formation_from_tactics(tactics).attackers == 1  # ordinary midfield is not all AM
    assert (
        formation_from_tactics(
            {
                "formation": 4231,
                "lineup": [
                    {"position": {"id": identity}}
                    for identity in (1, 2, 3, 5, 6, 13, 15, 17, 19, 21, 23)
                ],
            }
        ).attackers
        == 4
    )


def convert(events):
    return events_to_intervals(events, match_id=42, teams=("Home", "Away"))


def shift(formation, minute, team="Home", period=1, **fields):
    return event("Tactical Shift", minute, team, period, tactics={"formation": formation}, **fields)


def test_stance_uses_interval_start_own_baseline_and_returns_to_original_shape():
    away = lineup("Away", 100)
    away["tactics"] = {"formation": 433}
    # A formation-only Starting XI is not sufficient for fatigue: retain the lineup.
    away["tactics"]["lineup"] = lineup("Away", 100)["tactics"]["lineup"]
    away["tactics"]["lineup"][-3]["position"]["name"] = "Left Wing"
    events = [
        lineup("Home", 0),
        away,
        shift(4231, 12),
        shift(4411, 20),
        shift(433, 25),
        shift(541, 30),
        shift(442, 35),
    ]
    frame = convert(events)
    home = frame.query("team == 'Home'").set_index("t")
    assert home.loc[2, "stance_proxy"] == "BALANCED"  # 12:00 is in the future at 10:00
    assert home.loc[3, "stance_proxy"] == "ATTACKING"
    assert home.loc[4, "stance_proxy"] == "BALANCED"  # same attack count, different code
    assert home.loc[5, "stance_proxy"] == "ATTACKING"  # exact-boundary shift applies now
    assert home.loc[6, "stance_proxy"] == "DEFENSIVE"
    assert home.loc[7, "stance_proxy"] == "BALANCED"  # restored kickoff shape
    assert home.loc[3, "formation"] == 4231
    assert home.loc[3, "starting_formation"] == 442
    assert home.loc[3, "attacking_players"] == 4
    assert home.loc[3, "starting_attacking_players"] == 2
    assert set(frame.query("team == 'Away'").stance_proxy) == {"BALANCED"}


def test_no_shift_stays_balanced_and_both_teams_can_choose_attacking():
    fixture = [lineup("Home", 0), lineup("Away", 100)]
    assert set(convert(fixture).stance_proxy) == {"BALANCED"}
    fixture += [shift(4231, 10), shift(4231, 10, "Away")]
    assert set(convert(fixture).query("t == 2").stance_proxy) == {"ATTACKING"}


def test_stoppage_period_order_and_extra_time_cannot_change_interval_stance():
    fixture = [
        lineup("Home", 0),
        lineup("Away", 100),
        shift(4231, 47),
        shift(541, 45, period=2),
        shift(4231, 90, period=2),
    ]
    before = convert(fixture)
    fixture += [shift(433, 0, period=3), shift(433, 0, period=4), shift(433, 0, period=5)]
    pd.testing.assert_frame_equal(before, convert(fixture))
    home = before.query("team == 'Home'").set_index("t")
    assert home.loc[8, "stance_proxy"] == "BALANCED"
    assert home.loc[9, "stance_proxy"] == "DEFENSIVE"  # 2nd-half 45:00 follows 1st-half 47:00
    assert home.loc[17, "stance_proxy"] == "DEFENSIVE"  # 90:00 shift is after the 85:00 start
    first_half_only = convert(fixture[:3]).query("team == 'Home'").set_index("t")
    assert first_half_only.loc[9, "stance_proxy"] == "ATTACKING"


def test_missing_kickoff_formation_is_not_filled_from_future_shifts():
    fixture = [lineup("Home", 0), lineup("Away", 100), shift(4231, 10)]
    fixture[0]["tactics"].pop("formation")
    home = convert(fixture).query("team == 'Home'")
    assert set(home.stance_proxy) == {"BALANCED"}
    assert home.formation_missing.eq(1).all()
    assert home.starting_formation.isna().all()
    fixture = [lineup("Home", 0), lineup("Away", 100), shift(None, 10), shift(442, 20)]
    home = convert(fixture).query("team == 'Home'").set_index("t")
    assert home.loc[2, "formation_missing"] == 1
    assert home.loc[4, "formation_missing"] == 0


def test_dataset_builder_stance_is_independent_of_pass_dominance(tmp_path):
    def client(flip):
        def match_events(match_id, **kwargs):
            fixture = [lineup("Home", 0), lineup("Away", 100), shift(4231, 10)]
            fixture += [event("Pass", 11, "Home" if flip else "Away", location=[90, 30])]
            return {str(i): item for i, item in enumerate(fixture)}

        return SimpleNamespace(
            competitions=lambda **kwargs: [{"competition_id": 43, "season_id": 3}],
            matches=lambda *args, **kwargs: [
                {
                    "match_id": 42,
                    "home_team": {"home_team_name": "Home"},
                    "away_team": {"away_team_name": "Away"},
                }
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
    assert first.stance_proxy.equals(second.stance_proxy)
    assert not first.field_tilt.equals(second.field_tilt)
    assert metadata["stance_proxy"] == changed_metadata["stance_proxy"]
    assert "stance_calibration" not in metadata
    assert metadata["stance_proxy"]["missing_formation_rows"] == 0
