"""Faults in the learning loop, the as-of features and the injury-report choice that the older tests let through.

Found by mutation testing (Dec 2026). Expected values are worked out by hand in the comments."""
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from propscout import config, db
from propscout.features import availability, base, context, form
from propscout.ingest import injuries
from propscout.learn import registry, retrain, settled
from propscout.models import anchored

TIP = datetime(2026, 11, 28, 0, 30)          # 19:30 ET on 27 November


# ------------------------------------------------------------------ settled lines
def pick_run(root, run_id, line, minutes_before_tip, game="g1"):
    d = root / "agent" / run_id
    d.mkdir(parents=True)
    pd.DataFrame([{"source": "s", "book": "fd", "event_id": "e", "source_player_id": "sp", "market": "player_points",
                   "game_id": game, "player_id": 7, "stat": "pts", "line": line, "over_american": -110,
                   "under_american": -110, "seen_at": TIP - timedelta(minutes=minutes_before_tip), "tip_utc": TIP,
                   "game_date": pd.Timestamp("2026-11-27"), "p_over_model": 0.55, "p_over_fair": 0.5}]
                 ).to_parquet(d / "predictions.parquet")


@pytest.fixture
def final_game(con):
    con.execute("INSERT INTO games VALUES ('g1','2026-27','2026-11-27',?,'NYK','MIA',3, now()::TIMESTAMP)", [TIP])
    con.execute("INSERT INTO player_games (game_id, player_id, game_date, pts, reb, ast) VALUES ('g1', 7, '2026-11-27', 25, 5, 5)")
    return con


def test_a_push_teaches_the_model_nothing(final_game, tmp_path):
    pick_run(tmp_path, "1-pick-a", 25.0, 60)
    assert settled.build(final_game, tmp_path).empty


def test_settled_lines_come_from_the_last_run_before_tip(final_game, tmp_path):
    pick_run(tmp_path, "1-pick-a", 22.5, 90)
    pick_run(tmp_path, "2-pick-b", 26.5, 60)
    pick_run(tmp_path, "3-pick-c", 30.5, -5)       # priced after tip-off
    df = settled.build(final_game, tmp_path)
    assert df["line"].tolist() == [26.5] and df["went_over"].tolist() == [0.0]


# ------------------------------------------------------------------ which segments may be bet
def test_a_segment_must_beat_the_market_with_its_whole_interval_and_enough_rows():
    def seg(name, n, wins):
        """n rows over 10 dates; the anchored 0.55 is right on the first `wins` dates and wrong on the rest."""
        day = np.arange(n) % 10
        return pd.DataFrame({"segment": name, "game_date": pd.Timestamp("2026-12-01") + pd.to_timedelta(day, unit="D"),
                             "p_anchored": 0.55, "p_over_fair": 0.5, "went_over": (day < wins).astype(float)})

    # Right costs ln(0.5/0.55) = -0.0953 a row, wrong +0.1054: 6 dates in 10 average -0.015, but not reliably.
    t = anchored.eligible_segments(pd.concat([seg("solid", 150, 10), seg("small", 149, 10), seg("lucky", 200, 6)]))
    t = t.set_index("segment")
    assert t["delta"].to_dict() == pytest.approx({"solid": -0.09531, "small": -0.09531, "lucky": -0.01504}, abs=1e-5)
    assert t["eligible"].to_dict() == {"solid": True, "small": False, "lucky": False}


# ------------------------------------------------------------------ promotion gate
@pytest.fixture
def gate(con, monkeypatch):
    """challenge() with stubbed models: `diffs` maps a challenger to {player: NLL minus the champion's}."""
    con.execute("INSERT INTO model_registry VALUES ('old','pts','lgbm','{}','2026-11-01',now()::TIMESTAMP,'x','champion','{}')")
    days = pd.date_range("2026-09-01", periods=100, freq="D")
    feats = pd.DataFrame([{"game_date": d, "game_id": f"g{i}", "player_id": p, "pts": 20.0, "pts_l15": 20.0, "min_ewm4": 30.0,
                           "games_szn": 10, "is_warmup": 0} for i, d in enumerate(days) for p in (1, 2, 3)])
    seen = []

    def score(model, train, test, stat):
        seen.append((train["game_date"].max(), test["game_date"].min()))
        return test["player_id"].map(diffs.get(model, {})).fillna(0.0).to_numpy()

    diffs = {}
    monkeypatch.setattr(retrain, "_score", score)
    monkeypatch.setattr(registry, "load_groups", lambda con: {})
    monkeypatch.setattr(registry, "build", lambda t, g, cfg=None: t)
    monkeypatch.setattr(registry, "train_and_register", lambda con, feats, stat, mtype, *a, **k: mtype)
    monkeypatch.setattr(registry, "set_champion", lambda *a, **k: None)

    def run(**d):
        diffs.update({k: dict(zip((1, 2, 3), v)) for k, v in d.items()})
        return retrain.challenge(con, feats, "pts", challengers=[(k, {}) for k in d])

    return run, seen


def test_a_challenger_that_helps_only_some_players_is_not_promoted(gate):
    """Better by 3 for two players and worse by 1 for the third, every night: certain by date (-5/3 each night),
    but all three draws of a player resample are the third one with chance 1/27 = 3.7%, so the upper end is +1."""
    out = gate[0](glm=(-3.0, -3.0, 1.0))
    c = out["challengers"][0]
    assert (c["delta_nll"], c["ci_lo"], c["ci_hi"]) == pytest.approx((-5 / 3, -3.0, 1.0))
    assert out["decision"] == "refreshed" and out["version"] == "lgbm"


def test_the_best_of_several_winners_is_promoted(gate):
    out = gate[0](glm=(-1.0,) * 3, ridge=(-2.0,) * 3)
    assert (out["decision"], out["version"]) == ("promoted", "ridge")


def test_the_gate_never_trains_on_its_holdout(gate):
    run, seen = gate
    run(glm=(0.0,) * 3)
    # The last game is on 9 December; eight weeks earlier is 14 October.
    assert seen == [(pd.Timestamp("2026-10-13"), pd.Timestamp("2026-10-14"))] * 2


# ------------------------------------------------------------------ the injury report in force
def test_an_already_stored_report_printed_after_the_cutoff_is_skipped(con, monkeypatch):
    monkeypatch.setattr(injuries, "get_pdf", lambda *a: None)
    for hour in (16, 17):                                   # the hourly files are printed at half past
        t = datetime(2026, 1, 10, hour, 0)
        injuries._store(con, injuries.report_url(t, "old"), t + timedelta(minutes=30), [])
    at = lambda h, m: injuries.ingest_for_cutoff(con, datetime(2026, 1, 10, h, m, tzinfo=config.ET).astimezone(timezone.utc))
    assert at(17, 15).endswith("_04PM.pdf")
    assert at(17, 30).endswith("_05PM.pdf")


@pytest.mark.parametrize("et, utc", [
    (datetime(2026, 1, 10, 17, 30), datetime(2026, 1, 10, 22, 30)),       # winter: ET + 5
    (datetime(2026, 10, 25, 20, 30), datetime(2026, 10, 26, 0, 30)),      # daylight time: ET + 4
])
def test_report_times_are_stored_in_utc(con, et, utc):
    injuries._store(con, "u", et, [{"game_date": et.date(), "matchup": "MIA@NYK", "team_abbr": "NYK",
                                    "player_name": "Hart, Josh", "status": "Out", "reason": None}])
    assert con.execute("SELECT report_et, report_utc FROM injury_reports").fetchall() == [(et, utc)]
    assert con.execute("SELECT report_utc FROM injury_status").fetchall() == [(utc,)]


def add_report(con, url, printed_utc, player, status="Out"):
    con.execute("INSERT INTO injury_reports VALUES (?, ?, ?, ?, 1)", [url, printed_utc, printed_utc, printed_utc])
    con.execute("INSERT INTO injury_status VALUES (?, ?, '2026-11-27', 'MIA@NYK', 'NYK', ?, ?, ?, NULL)",
                [url, printed_utc, player, player, status])


TEAM_GAME = pd.DataFrame({"game_id": ["g1"], "team_abbr": ["NYK"], "game_date": [pd.Timestamp("2026-11-27")],
                          "tip_utc": [pd.Timestamp(TIP)]})


def test_features_use_the_last_report_at_least_an_hour_before_tip(con):
    add_report(con, "early", TIP - timedelta(minutes=180), "a")
    add_report(con, "in_force", TIP - timedelta(minutes=60), "b")
    add_report(con, "too_late", TIP - timedelta(minutes=45), "c")
    st = availability.report_statuses(con, TEAM_GAME)
    assert list(zip(st["report_url"], st["player_key"])) == [("in_force", "b")]


def test_a_day_old_report_no_longer_counts_as_fresh(con):
    add_report(con, "old", TIP - timedelta(hours=25, minutes=1), "a")          # 24h01 before the cutoff
    assert availability.report_statuses(con, TEAM_GAME)["report_url"].tolist() == ["fallback"]


# ------------------------------------------------------------------ as-of features on a tiny league
@pytest.fixture
def league(con):
    """NYK host MIA on 20, 22 and 24 November. Players 1 and 2 play for NYK; 10, 20, 30 points for player 1."""
    pg, tg = [], []
    for i, d in enumerate(("2026-11-20", "2026-11-22", "2026-11-24")):
        tip = pd.Timestamp(d) + pd.Timedelta(hours=24, minutes=30)
        con.execute("INSERT INTO games VALUES (?, '2026-27', ?, ?, 'NYK', 'MIA', 3, now()::TIMESTAMP)", [f"g{i}", d, tip])
        common = {"game_id": f"g{i}", "season": "2026-27", "season_type": "Regular Season", "game_date": pd.Timestamp(d)}
        for pid, pts, mins in ((1, 10 * (i + 1), 30.0), (2, 8, 20.0)):
            pg.append({**common, "player_id": pid, "player_name": f"P{pid}", "player_key": f"p{pid}", "team_abbr": "NYK",
                       "opp_abbr": "MIA", "is_home": True, "min": mins, "pts": pts, "fga": 10, "fg3a": 2, "fta": 0,
                       **dict.fromkeys(("reb", "ast", "stl", "blk", "tov", "fg3m", "oreb", "dreb", "pf", "fgm", "ftm"), 1)})
        for tid, team, opp in ((1, "NYK", "MIA"), (2, "MIA", "NYK")):
            tg.append({**common, "team_id": tid, "team_abbr": team, "opp_abbr": opp, "is_home": tid == 1, "min": 240.0,
                       "poss": 100.0 + i, "fga": 80, "tov": 10, "fta": 20,
                       **dict.fromkeys(("pts", "reb", "ast", "fg3a", "oreb", "stl", "blk"), 10)})
    db.upsert(con, "player_games", pd.DataFrame(pg))
    db.upsert(con, "team_games", pd.DataFrame(tg))
    return con


def test_as_of_frames_carry_nothing_from_the_day_itself(league):
    d = date(2026, 11, 24)
    assert set(base.load_history(league, d)["game_id"]) == {"g0", "g1"}
    today = base.combined(league, d).query("is_target")
    assert today["game_id"].unique().tolist() == ["g2"] and today["pts"].isna().all()
    s = context.team_schedule(league, d)
    assert set(s.loc[s["poss"].notna(), "game_id"]) == {"g0", "g1"}


def test_expected_players_are_those_whose_last_game_before_the_day_was_for_the_team(league):
    league.execute("UPDATE player_games SET team_abbr = 'BOS' WHERE player_id = 2 AND game_id = 'g2'")   # moves on the day
    t = base.upcoming_targets(league, date(2026, 11, 24))
    assert sorted(t["player_id"]) == [1, 2]
    t = base.upcoming_targets(league, date(2026, 11, 24), recent_days=1)
    assert t.empty                                          # last seen two days earlier


def test_form_of_a_game_excludes_that_game(league):
    df = base.combined(league)
    f, _ = form.player_form(df)
    p1 = f[(df["player_id"] == 1).to_numpy()]
    for col in ("pts_l3", "pts_szn"):                       # 10, then 20, then 30 points
        assert p1[col].tolist() == pytest.approx([np.nan, 10.0, 15.0], nan_ok=True)
    assert p1["games_szn"].tolist() == [0, 1, 2]


def test_minutes_of_missing_teammates_leave_out_the_player_himself(league):
    add = "INSERT INTO injury_status VALUES ('u', ?, '2026-11-24', 'MIA@NYK', 'NYK', 'P1', 'p1', 'Out', NULL)"
    printed = datetime(2026, 11, 24, 23, 0)                 # tip is 00:30 UTC on the 25th
    league.execute("INSERT INTO injury_reports VALUES ('u', ?, ?, ?, 1)", [printed] * 3)
    league.execute(add, [printed])
    df = base.combined(league, date(2026, 11, 24))
    f, _ = form.player_form(df)
    out, _ = availability.attach(league, pd.concat([df, f], axis=1))
    out = out[out["is_target"]].set_index("player_id")
    assert out["tm_out_min"].to_dict() == {1: 0.0, 2: 30.0} and out["tm_out_n"].to_dict() == {1: 0, 2: 1}
    assert out.loc[1, "tm_out_usg"] == 0 and out.loc[2, "tm_out_usg"] > 0
    assert out["own_status_code"].to_dict() == {1: 5, 2: 0} and (out["report_ok"] == 1).all()


@pytest.mark.parametrize("last_game, moved, rotation", [
    ("2026-11-24", False, 2), ("2026-11-24", True, 1),       # player 2's latest game was for another team
    ("2026-12-06", False, 2), ("2026-12-07", False, 0)])     # 14 days since they played, then 15
def test_the_rotation_is_who_played_for_the_team_in_the_last_two_weeks(league, last_game, moved, rotation):
    if moved:
        league.execute("UPDATE player_games SET team_abbr = 'BOS' WHERE player_id = 2 AND game_id = 'g1'")
    for table in ("games", "player_games", "team_games"):
        league.execute(f"UPDATE {table} SET game_date = ? WHERE game_id = 'g2'", [last_game])
    df = base.combined(league)
    f, _ = form.player_form(df)
    out, _ = availability.attach(league, pd.concat([df, f], axis=1))
    out = out[(out["player_id"] == 1)].set_index("game_id")
    assert out.loc["g2", "rot_n"] == rotation and out.loc["g0", "rot_n"] == 0


def _report(con, url, printed, rows):
    con.execute("INSERT INTO injury_reports VALUES (?, ?, ?, ?, 1)", [url, *[printed] * 3])
    for day, team, key, status in rows:
        con.execute("INSERT INTO injury_status VALUES (?, ?, ?, 'MIA@NYK', ?, ?, ?, ?, NULL)",
                    [url, printed, day, team, key, key, status])


def _target(con):
    df = base.combined(con, date(2026, 11, 24))
    f, _ = form.player_form(df)
    out, _ = availability.attach(con, pd.concat([df, f], axis=1))
    return out[out["is_target"]].set_index("player_id")


def test_questionable_minutes_leave_out_the_player_himself(league):
    _report(league, "u", datetime(2026, 11, 24, 23, 0), [("2026-11-24", "NYK", "p1", "Questionable")])
    assert _target(league)["tm_q_min"].to_dict() == {1: 0.0, 2: 30.0}


@pytest.mark.parametrize("own_row, printed, report_ok, out_min", [
    ([], datetime(2026, 11, 24, 23, 0), 1, 0.0),                     # nobody listed: known and empty
    ([], datetime(2026, 11, 24, 5, 0), 1, 0.0),                      # midnight in New York: game day
    ([], datetime(2026, 11, 24, 4, 0), 0, 30.0),                     # 11 PM the evening before: too early to say
    ([("2026-11-24", "NYK", None, "Not Yet Submitted")], datetime(2026, 11, 24, 23, 0), 0, 30.0)])  # not filed: the last known list
def test_a_team_left_out_of_the_report_has_nobody_injured(league, own_row, printed, report_ok, out_min):
    league.execute("CREATE TEMP TABLE m AS SELECT * REPLACE (9 AS player_id, 'p9' AS player_key, 'MIA' AS team_abbr, "
                   "'NYK' AS opp_abbr) FROM player_games WHERE player_id = 2")
    league.execute("INSERT INTO player_games SELECT * FROM m")
    _report(league, "old", datetime(2026, 11, 22, 23, 0), [("2026-11-22", "NYK", "p1", "Out")])
    _report(league, "new", printed, [("2026-11-24", "MIA", "m1", "Out"), *own_row])
    out = _target(league)
    assert out.loc[2, "report_ok"] == report_ok and out.loc[2, "tm_out_min"] == out_min
