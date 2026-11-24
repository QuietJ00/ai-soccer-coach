from soccer_coach.mdp.spaces import N_STEPS, Fatigue, State
from soccer_coach.sim.demo import main, pad, step_event


def test_full_demo_runs(capsys):
    main(["--n-matches", "50"])
    out = capsys.readouterr().out
    assert "[1] 경기 시뮬레이션" in out and "90' 종료" in out
    assert "[2] 정책 표" in out and "[3] 베이스라인 비교" in out
    assert "MDP 정책" in out


def test_match_log_has_one_row_per_step(capsys):
    main(["--section", "match", "--scheme", "knockout", "--seed", "1"])
    rows = [line for line in capsys.readouterr().out.splitlines() if line[:1].isdigit()]
    assert len(rows) == N_STEPS + 1  # 18 decisions + the full-time line


def test_pad_counts_korean_as_double_width():
    assert pad("균형", 6) == "균형  "
    assert pad("ab", 4, right=True) == "  ab"


def test_step_event():
    s = State(3, 0, 5, 0, Fatigue.LOW)
    assert step_event(s, State(4, 1, 5, 0, Fatigue.LOW)) == "⚽ 득점"
    assert step_event(s, State(4, -1, 5, -1, Fatigue.LOW)) == "실점, 우리 팀 퇴장"
    assert step_event(s, State(4, 0, 5, 0, Fatigue.LOW)) == ""
