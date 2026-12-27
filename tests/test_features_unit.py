"""Fast unit tests for the leakage-critical helpers."""
import numpy as np
import pandas as pd

from propscout.features import base, context
from propscout.features.roles import opponent


def _frame():
    return pd.DataFrame({"player_id": [1, 1, 1, 2, 2], "x": [10.0, 20.0, 30.0, 5.0, 7.0]})


def test_shifted_roll_never_sees_current_row():
    df = _frame()
    sh = base.shift(df, ["x"])
    r = base.roll(sh, df["player_id"], 2)["x"].tolist()
    assert np.isnan(r[0]) and r[1] == 10 and r[2] == 15 and np.isnan(r[3]) and r[4] == 5


def test_shifted_ewm_and_expanding():
    df = _frame()
    sh = base.shift(df, ["x"])
    e = base.ewm(sh, df["player_id"], 4)["x"]
    assert np.isnan(e[0]) and e[1] == 10 and 10 < e[2] < 20
    m = base.expanding_mean(sh, [df["player_id"]])["x"].tolist()
    assert m[2] == 15 and m[4] == 5


def test_roll_and_ewm_match_pandas_groupby_even_when_groups_are_interleaved():
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(20, 6, 300), "b": rng.poisson(3, 300).astype(float)})
    x.loc[rng.random(300) < 0.1, "a"] = np.nan
    keys = pd.Series(rng.integers(0, 12, 300))
    for how in ("mean", "sum", "std", "median"):
        old = getattr(x.groupby(keys.values, sort=False).rolling(5, min_periods=1), how)()
        pd.testing.assert_frame_equal(base.roll(x, keys, 5, how), old.reset_index(level=0, drop=True).sort_index(),
                                      check_exact=True)
    for how in ("mean", "sum"):
        old = x.groupby(keys.values, sort=False).transform(lambda v: getattr(v.ewm(halflife=4, min_periods=1), how)())
        pd.testing.assert_frame_equal(base.ewm(x, keys, 4, how), old, check_exact=True)


def test_rest_days_and_travel():
    sched = pd.DataFrame({
        "game_id": ["a", "b", "c"], "season": "2024-25", "team_abbr": "BOS", "opp_abbr": ["NYK", "DEN", "LAL"],
        "is_home": [True, False, False], "venue": ["BOS", "DEN", "LAL"],
        "game_date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-04"]),
        "tip_utc": pd.to_datetime(["2025-01-02 00:30", "2025-01-03 02:00", "2025-01-05 03:30"]),
        "poss": [100.0, 98, 101], "opp_poss": [100.0, 99, 100], "min": 240.0,
        **{f"own_{c}": 10.0 for c in context.PER100}, **{f"allowed_{c}": 10.0 for c in context.PER100},
    })
    tc, _, _ = context.team_context(sched)
    assert tc["rest_days"].tolist() == [10, 1, 2]
    assert tc["b2b"].tolist() == [0, 1, 0]
    assert tc["games_in_4d"].tolist() == [1, 2, 3]
    assert tc.loc[1, "altitude"] == 1 and 2700 < tc.loc[1, "travel_km"] < 2900  # BOS -> DEN
    assert np.isnan(tc.loc[0, "pace_ewm"]) and tc.loc[1, "pace_ewm"] == 100.0  # own game excluded
    assert np.isnan(tc.loc[0, "pace_l5"]) and tc.loc[1, "pace_l5"] == 100.0


def test_opp_vs_tag_uses_only_earlier_dates():
    df = pd.DataFrame({
        "game_date": pd.to_datetime(["2025-01-01", "2025-01-03", "2025-01-03", "2025-01-05"]),
        "opp_abbr": "BOS", "min": 36.0,
        "pts": [30.0, 10.0, 10.0, 99.0], "pts_p36": 20.0, "fg3a": 5.0, "fg3a_p36": 5.0, "fta": 2.0, "fta_p36": 2.0,
        "ast": 3.0, "ast_p36": 3.0, "reb": 4.0, "reb_p36": 4.0,
        "tag_scoring": 1, "tag_playmaking": 0, "tag_rebounding": 0,
    })
    out, _ = opponent.opp_vs_tag(df)
    v = out["opp_scoring_pts_r36"]
    assert np.isnan(v[0])                    # nothing before the first game
    assert v[1] == v[2] and v[1] > 0         # same-day games share history, exclude each other
    assert v[3] < v[1]                       # day-3 underperformance arrives only on day 5
    df2 = df.copy()
    df2.loc[3, "pts"] = -50.0                # changing the last game changes nothing at or before it
    assert opponent.opp_vs_tag(df2)[0]["opp_scoring_pts_r36"].equals(v)


def test_injury_fallback_uses_last_known_list_but_not_report_ok():
    from propscout import db
    from propscout.features import availability
    con = db.connect(":memory:")
    # last known report (2 days before the game): one player out, one questionable
    con.execute("INSERT INTO injury_reports VALUES ('r1', '2026-11-25 17:00', '2026-11-25 22:00', now()::TIMESTAMP, 2)")
    con.execute("""INSERT INTO injury_status VALUES
        ('r1', '2026-11-25 22:00', '2026-11-25', 'MIA@NYK', 'NYK', 'Anunoby, OG', 'oganunoby', 'Out', 'x'),
        ('r1', '2026-11-25 22:00', '2026-11-25', 'MIA@NYK', 'NYK', 'Hart, Josh', 'joshhart', 'Questionable', 'x')""")
    # a report printed AFTER the cutoff must never be used
    con.execute("INSERT INTO injury_reports VALUES ('r2', '2026-11-27 20:00', '2026-11-28 01:00', now()::TIMESTAMP, 1)")
    con.execute("""INSERT INTO injury_status VALUES
        ('r2', '2026-11-28 01:00', '2026-11-27', 'MIA@NYK', 'NYK', 'Brunson, Jalen', 'jalenbrunson', 'Out', 'x')""")
    tg = pd.DataFrame({"game_id": ["g1"], "team_abbr": ["NYK"], "game_date": [pd.Timestamp("2026-11-27")],
                       "tip_utc": [pd.Timestamp("2026-11-28 00:30")]})
    st = availability.report_statuses(con, tg)
    assert set(st["player_key"]) == {"oganunoby"}            # out carries over; questionable and later reports don't
    assert (st["report_url"] == "fallback").all()             # so report_ok stays 0 and no bet is placed on it
