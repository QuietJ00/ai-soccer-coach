"""Offline event fixtures for MDP state timing and ML observation counts."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

pd = pytest.importorskip("pandas", reason="install .[data,dev] to run data tests")

from soccer_coach.data.statsbomb import (  # noqa: E402 -- optional data extra checked above
    COLUMNS,
    Competition,
    StatsBombCache,
    _bin,
    build_intervals,
    calibrate_fatigue_thresholds,
    events_to_intervals,
    fatigue_level,
    fatigue_training_matches,
    main,
)
from soccer_coach.mdp.spaces import Fatigue, clip_score_diff  # noqa: E402


def event(kind, minute, team="Home", period=None, **fields):
    return {
        "type": {"name": kind},
        "team": {"name": team},
        "minute": minute,
        "second": 0,
        "period": period or (1 if minute < 45 else 2),
        **fields,
    }


@pytest.fixture
def events():
    lineups = [
        event(
            "Starting XI",
            0,
            team,
            tactics={
                "lineup": [
                    {
                        "player": {"id": base + i},
                        "position": {"name": "Goalkeeper" if i == 0 else "Center Midfield"},
                    }
                    for i in range(11)
                ]
            },
        )
        for team, base in (("Home", 0), ("Away", 100))
    ]
    return lineups + [
        event("Shot", 4, shot={"statsbomb_xg": 0.3, "outcome": {"name": "Goal"}}),
        event("Shot", 5, "Away", shot={"statsbomb_xg": 0.2, "outcome": {"name": "Goal"}}),
        event("Substitution", 12, player={"id": 1}, substitution={"replacement": {"id": 11}}),
        event(
            "Foul Committed", 16, player={"id": 2}, foul_committed={"card": {"name": "Red Card"}}
        ),
        event("Bad Behaviour", 16, player={"id": 2}, bad_behaviour={"card": {"name": "Red Card"}}),
        event("Own Goal Against", 24, "Away"),
        event("Own Goal For", 24),
        event("Shot", 47, period=1, shot={"statsbomb_xg": 0.1, "outcome": {"name": "Goal"}}),
        event("Shot", 93, "Away", shot={"statsbomb_xg": 0.4, "outcome": {"name": "Goal"}}),
        event("Shot", 96, period=3, shot={"statsbomb_xg": 0.9, "outcome": {"name": "Goal"}}),
        event("Shot", 120, period=5, shot={"statsbomb_xg": 0.8, "outcome": {"name": "Goal"}}),
    ]


def table(events, **kwargs):
    return events_to_intervals(events, match_id=42, teams=("Home", "Away"), **kwargs)


@pytest.mark.parametrize(
    "period,minute,expected", [(1, -1, 0), (1, 48, 8), (2, -1, 9), (2, 40, 9), (2, 93, 17)]
)
def test_event_bins_stay_within_their_half(period, minute, expected):
    assert _bin(event("Shot", minute, period=period)) == expected


def test_anomalous_early_second_half_goal_is_not_assigned_to_first_half(events):
    fixture = events[:2] + [event("Own Goal For", 40, period=2)]
    home = table(fixture).query("team == 'Home'").set_index("t")
    assert home.loc[:8, "goals_for"].sum() == 0
    assert home.loc[9, "goals_for"] == 1
    assert home.loc[9, "score_diff"] == 0
    assert home.loc[10, "score_diff"] == 1


def test_seconds_order_events_before_index_and_respect_interval_boundaries(events):
    # The replacement's red must follow his arrival even with reversed input/index order.
    fixture = events[:2] + [
        event(
            "Bad Behaviour",
            10,
            second=20,
            index=1,
            player={"id": 11},
            bad_behaviour={"card": {"name": "Red Card"}},
        ),
        event(
            "Substitution",
            10,
            second=10,
            index=2,
            player={"id": 1},
            substitution={"replacement": {"id": 11}},
        ),
        event("Own Goal For", 4, second=59),
        event("Own Goal For", 5, second=1),
    ]
    home = table(fixture).query("team == 'Home'").set_index("t")
    assert home.loc[1, "score_diff"] == 1  # 5:01 is still in the future at 5:00
    assert home.loc[2, "score_diff"] == 2
    assert home.loc[2, "subs_left"] == 5
    assert home.loc[3, "subs_left"] == 4
    assert home.loc[2, "red_cards_for"] == 1
    assert home.loc[2, "man_adv"] == 0
    assert home.loc[3, "man_adv"] == -1


def test_intervals_start_before_events_and_mirror_opponents(events):
    frame = table(events, substitution_limit=3)
    assert list(frame.columns) == COLUMNS
    assert len(frame) == 36
    home = frame[frame.team == "Home"].set_index("t")
    away = frame[frame.team == "Away"].set_index("t")
    assert list(home.index) == list(range(18))
    assert home.loc[0, "score_diff"] == 0
    assert home.loc[1, "score_diff"] == 1  # exact 5:00 goal hasn't happened yet
    assert home.loc[2, "score_diff"] == 0
    assert home.loc[2, "subs_left"] == 3
    assert home.loc[3, "subs_left"] == 2
    assert home.loc[3, "man_adv"] == 0
    assert home.loc[4, "man_adv"] == -1  # duplicate red counted once
    assert away.loc[4, "man_adv"] == 1
    assert home.loc[2, "sub_type"] == "LIKE_FOR_LIKE"
    assert home.loc[3, "sub_type"] == "NONE"
    for ours, theirs in (("goals_for", "goals_against"), ("xg_for", "xg_against")):
        assert home[ours].tolist() == away[theirs].tolist()
    assert home.red_cards_for.sum() == 1
    assert home.loc[3, "red_cards_for"] == 1  # duplicate reporting remains one dismissal
    assert home.red_cards_for.tolist() == away.red_cards_against.tolist()
    assert (home.score_diff == -away.score_diff).all()
    assert frame.attrs["substitution_limit"] == 3


def test_own_goals_stoppage_and_excluded_extra_time(events):
    home = table(events).query("team == 'Home'").set_index("t")
    assert home.goals_for.sum() == 3  # ordinary, own, first-half stoppage
    assert home.goals_against.sum() == 2
    assert home.xg_for.sum() == pytest.approx(0.4)
    assert home.loc[8, "goals_for"] == 1
    assert home.loc[17, "goals_for"] == 0
    assert home.loc[17, "goals_against"] == 1
    assert home.loc[8, "score_diff"] == 1
    assert home.loc[9, "score_diff"] == 2  # period 1 stoppage precedes period 2
    assert home.loc[17, "score_diff"] == 2  # second-half stoppage is still in future


def test_first_half_stoppage_sub_and_goal_precede_same_minute_second_half_events(events):
    fixture = events[:2] + [
        event(
            "Substitution", 46, period=1, player={"id": 1}, substitution={"replacement": {"id": 11}}
        ),
        event("Shot", 46, period=1, shot={"statsbomb_xg": 0.1, "outcome": {"name": "Goal"}}),
        event(
            "Shot", 46, "Away", period=2, shot={"statsbomb_xg": 0.2, "outcome": {"name": "Goal"}}
        ),
    ]
    home = table(fixture).query("team == 'Home'").set_index("t")
    assert home.loc[8, "sub_type"] == "LIKE_FOR_LIKE"
    assert home.loc[17, "sub_type"] == "NONE"
    assert home.loc[8, "goals_for"] == 1
    assert home.loc[9, "goals_against"] == 1
    assert home.loc[8, "xg_for"] == pytest.approx(0.1)
    assert home.loc[9, "xg_against"] == pytest.approx(0.2)
    assert home.loc[8, "subs_left"] == 5
    assert home.loc[9, "subs_left"] == 4
    assert home.loc[9, "score_diff"] == 1
    assert home.loc[10, "score_diff"] == 0


@pytest.mark.parametrize("clipped", [False, True])
def test_interval_goals_consistent_with_next_score_except_lost_clipping_information(
    events, clipped
):
    fixture = events
    if clipped:
        fixture = events[:2] + [event("Own Goal For", minute) for minute in (1, 2, 3, 4)]
        fixture += [event("Own Goal For", minute, "Away") for minute in (6, 11, 16)]
    skipped = 0
    for _, group in table(fixture).groupby(["match_id", "team"]):
        rows = list(group.sort_values("t").itertuples())
        true_diff = 0
        for row, nxt in zip(rows, rows[1:], strict=False):
            assert row.score_diff == clip_score_diff(true_diff)
            delta = row.goals_for - row.goals_against
            if abs(true_diff) <= 2:
                assert clip_score_diff(row.score_diff + delta) == nxt.score_diff
            else:
                skipped += 1
            true_diff += delta
            assert nxt.score_diff == clip_score_diff(true_diff)
    assert (skipped > 0) == clipped


def test_unpaired_own_goal_for_and_score_clipping(events):
    fixture = events[:2] + [event("Own Goal For", minute) for minute in (1, 2, 3, 4)]
    home = table(fixture).query("team == 'Home'").set_index("t")
    assert home.loc[0, "goals_for"] == 4
    assert home.loc[1, "score_diff"] == 2


def test_fatigue_excludes_keeper_and_accounts_for_substitutions(events):
    fixture = deepcopy(events[:2])
    fixture += [
        event("Substitution", 35, player={"id": 0}, substitution={"replacement": {"id": 20}}),
        event("Substitution", 35, player={"id": 1}, substitution={"replacement": {"id": 21}}),
    ]
    frame = table(fixture)
    home = frame.query("team == 'Home'").set_index("t")
    away = frame.query("team == 'Away'").set_index("t")
    assert home.loc[7, "subs_left"] == 5
    assert home.loc[8, "subs_left"] == 3
    assert home.loc[8, "fatigue"] == "LOW"  # (9*40 + 5)/10 = 36.5
    assert away.loc[8, "fatigue"] == "MID"
    assert away.loc[14, "fatigue"] == "HIGH"
    assert home.loc[14, "fatigue"] == "MID"
    assert fatigue_level(40) == Fatigue.MID
    assert fatigue_level(70) == Fatigue.HIGH
    assert fatigue_level(40, (50, 80)) == Fatigue.LOW
    with pytest.raises(ValueError, match="thresholds"):
        fatigue_level(0, (70, 40))


def test_second_yellow_but_not_yellow_changes_manpower(events):
    fixture = events[:2] + [
        event(
            "Foul Committed", 2, player={"id": 1}, foul_committed={"card": {"name": "Yellow Card"}}
        ),
        event(
            "Bad Behaviour", 7, player={"id": 1}, bad_behaviour={"card": {"name": "Second Yellow"}}
        ),
    ]
    home = table(fixture).query("team == 'Home'").set_index("t")
    assert home.loc[1, "man_adv"] == 0
    assert home.loc[2, "man_adv"] == -1


def test_raw_red_counts_include_final_interval_and_clipped_advantage_but_ignore_bench(events):
    fixture = events[:2] + [
        event(
            "Bad Behaviour",
            minute,
            "Away",
            player={"id": player},
            bad_behaviour={"card": {"name": "Red Card"}},
        )
        for minute, player in ((2, 101), (8, 102), (92, 103), (93, 999))
    ]
    home = table(fixture).query("team == 'Home'").set_index("t")
    assert home.loc[2, "man_adv"] == 1
    assert home.loc[1, "red_cards_against"] == 1  # second opponent red survives clipping
    assert home.loc[17, "red_cards_against"] == 1  # player 999 is on the bench
    assert home.red_cards_against.sum() == 3


def test_missing_lineup_and_invalid_limit_fail_explicitly(events):
    with pytest.raises(ValueError, match="Starting XI"):
        table(events[1:])
    with pytest.raises(ValueError, match="substitution_limit"):
        table(events, substitution_limit=6)


def test_exceptional_substitutions_remain_in_metadata_and_state_is_bounded(events):
    fixture = events[:2] + [
        event(
            "Substitution",
            10 + i,
            player={"id": i + 1},
            substitution={"replacement": {"id": i + 20}},
        )
        for i in range(6)
    ]
    frame = table(fixture)
    assert frame.subs_left.min() == 0
    assert frame.attrs["observed_substitutions"] == {"Home": 6, "Away": 0}


def test_tactical_shift_updates_goalkeeper_role_without_resetting_playing_time(events):
    fixture = events[:2] + [
        event("Substitution", 35, player={"id": 1}, substitution={"replacement": {"id": 20}}),
        event(
            "Tactical Shift",
            36,
            tactics={
                "lineup": [
                    {"player": {"id": 0}, "position": {"name": "Center Midfield"}},
                    {"player": {"id": 20}, "position": {"name": "Goalkeeper"}},
                ]
            },
        ),
    ]
    home = table(fixture).query("team == 'Home'").set_index("t")
    assert home.loc[8, "fatigue"] == "MID"  # ten original players, each played 40


def fake_client(events):
    return SimpleNamespace(
        competitions=lambda **kw: {("test",): {"competition_id": 43, "season_id": 3}},
        matches=lambda *args, **kw: {
            42: {
                "match_id": 42,
                "home_team": {"home_team_name": "Home"},
                "away_team": {"away_team_name": "Away"},
            }
        },
        events=lambda *args, **kw: {str(i): e for i, e in enumerate(events)},
    )


def test_build_cache_replays_offline_and_saves_metadata(tmp_path, events):
    competition = Competition(43, 3, 3)
    cache = StatsBombCache(tmp_path, client=fake_client(events))
    first, metadata = build_intervals(cache, (competition, competition))
    assert metadata["match_count"] == 1  # repeated competition does not duplicate matches
    assert metadata["interval_count"] == 36
    assert metadata["matches"][0]["substitution_limit"] == 3
    assert metadata["stoppage_intervals"] == {"first_half": 8, "second_half": 17}
    assert metadata["fatigue_calibration"]["training_match_ids"] == [42]
    assert tuple(metadata["fatigue_thresholds_minutes"]) == first.attrs["fatigue_thresholds"]
    assert len(json.loads((tmp_path / "events/42.json").read_text())) == len(events)

    class NoNetwork:
        def __getattr__(self, name):
            pytest.fail(f"cache hit tried to access network: {name}")

    second, second_metadata = build_intervals(StatsBombCache(tmp_path, NoNetwork()), (competition,))
    pd.testing.assert_frame_equal(first, second)
    assert second_metadata == metadata


def test_training_fatigue_terciles_ignore_other_matches():
    frame = pd.DataFrame(
        {
            "match_id": [1] * 4 + [2] * 4,
            "fatigue_minutes": [0, 20, 40, 60] + [1000] * 4,
        }
    )
    assert calibrate_fatigue_thresholds(frame, [1]) == pytest.approx((20, 40))
    frame.loc[frame.match_id == 2, "fatigue_minutes"] = -1000
    assert calibrate_fatigue_thresholds(frame, [1]) == pytest.approx((20, 40))
    with pytest.raises(ValueError, match="training observations"):
        calibrate_fatigue_thresholds(frame, [3])


def test_fatigue_training_split_is_reproducible_and_uses_whole_matches():
    ids = list(range(10))
    training = fatigue_training_matches(ids)
    assert len(training) == 7
    assert training == fatigue_training_matches(ids[::-1] + ids)
    assert set(training) < set(ids)


def test_explicit_fatigue_thresholds_bypass_calibration(tmp_path, events):
    frame, metadata = build_intervals(
        StatsBombCache(tmp_path, fake_client(events)),
        (Competition(43, 3, 3),),
        fatigue_thresholds=(40, 70),
    )
    assert metadata["fatigue_calibration"]["method"] == "explicit_thresholds"
    assert metadata["fatigue_calibration"]["training_match_ids"] == []
    assert list(frame.fatigue) == list(table(events, substitution_limit=3).fatigue)


def test_cli_writes_csv_and_metadata_without_network(tmp_path, events, monkeypatch, capsys):
    cache = StatsBombCache(tmp_path / "raw", fake_client(events))
    monkeypatch.setattr(
        "soccer_coach.data.statsbomb.DEFAULT_COMPETITIONS", (Competition(43, 3, 3),)
    )
    build_intervals(cache, (Competition(43, 3, 3),))
    output = tmp_path / "processed/intervals.csv"
    main(["--raw-dir", str(cache.root), "--output", str(output)])
    assert len(pd.read_csv(output)) == 36
    assert json.loads(output.with_suffix(".metadata.json").read_text())["match_count"] == 1
    assert "1 matches, 36 team-intervals" in capsys.readouterr().out
