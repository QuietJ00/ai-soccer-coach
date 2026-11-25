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
    build_intervals,
    events_to_intervals,
    fatigue_level,
    main,
)
from soccer_coach.mdp.spaces import Fatigue  # noqa: E402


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
    assert (home.score_diff == -away.score_diff).all()
    assert frame.attrs["substitution_limit"] == 3


def test_own_goals_stoppage_and_excluded_extra_time(events):
    home = table(events).query("team == 'Home'").set_index("t")
    assert home.goals_for.sum() == 3  # ordinary, own, first-half stoppage
    assert home.goals_against.sum() == 2
    assert home.xg_for.sum() == pytest.approx(0.4)
    assert home.loc[17, "goals_for"] == 1
    assert home.loc[17, "goals_against"] == 1
    assert home.loc[8, "score_diff"] == 1
    assert home.loc[9, "score_diff"] == 2  # period 1 stoppage precedes period 2
    assert home.loc[17, "score_diff"] == 2  # second-half stoppage is still in future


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
    assert len(json.loads((tmp_path / "events/42.json").read_text())) == len(events)

    class NoNetwork:
        def __getattr__(self, name):
            pytest.fail(f"cache hit tried to access network: {name}")

    second, second_metadata = build_intervals(StatsBombCache(tmp_path, NoNetwork()), (competition,))
    pd.testing.assert_frame_equal(first, second)
    assert second_metadata == metadata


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
