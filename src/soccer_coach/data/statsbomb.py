"""StatsBomb Open Data -> 5-minute interval table. Owner: codex.

Expected output (pandas DataFrame, one row per (match_id, team, interval)):
    match_id, team, t, score_diff, subs_left, man_adv,
    xg_for, xg_against, goals_for, goals_against,
    sub_type (SubType name or NONE), stance_proxy (Stance name)

Raw downloads go to data/raw/ and processed tables to data/processed/ (both git-ignored).
"""
