"""Bugs found in the December 2026 code reviews.

Don't run test_repeating_price_pages_stop on code from before its fix: it loops and fills memory.
"""
import json
import sys
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest
from test_agent import FACTS, FakeLLM, slate  # noqa: F401  (slate is a fixture)
from test_tick_and_nba import TIP, _games

from propscout import config, db, export, public_demo, tick
from propscout.agent import explain, graph, nodes
from propscout.ingest import http, injuries, lines, nba
from propscout.learn import anchor, loop, recalibrate, registry, retrain, retrospective

MONDAY = datetime(2026, 12, 28, 10, 5)  # 05:05 ET


# ------------------------------------------------------------------ public demo
def test_public_demo_hides_prices_in_text_and_in_the_arithmetic():
    bet = {"side": "under", "line": 2.5, "odds_american": 123, "ev": 0.0817, "stake": 11.4, "pnl": 14.02, "model_p": 0.485,
           "market_p": 0.4482, "edge": 0.0368, "status": "won",
           "explanation": "Under 2.5 at +123 (123 in all): 48.5% vs 44.8%, a 3.7-point edge; pace +10.5%, minutes -100%."}
    out = public_demo.sanitize({"bets": [bet], "summary": {"staked": 1693.0, "pnl": -163.0}})
    assert out["bets"][0] == {
        "side": "under", "line": 2.5, "model_p": 0.485, "market_p": 0.45, "edge": 0.03, "status": "won", "explanation":
        "Under 2.5 at [price hidden] ([price hidden] in all): 48.5% vs 45%, a 3-point edge; pace +10.5%, minutes -100%."}
    assert out["summary"] == {"staked": 1693, "pnl": -163}  # totals stay


def test_public_totals_of_one_or_two_bets_are_hidden():
    small = {"won": 1, "lost": 0, "bets": 2, "staked": 11.4, "pnl": 14.02, "roi": 1.23}
    assert public_demo.sanitize({"by_policy": [small]})["by_policy"][0]["roi"] is None
    day = lambda n, won, lost, pnl: {"game_date": f"2026-12-0{n}", "bets": won + lost, "won": won, "lost": lost,
                                     "staked": 40.0, "pnl": pnl, "units": pnl}
    assert public_demo.sanitize({"days": [day(1, 1, 3, -20.0)]})["days"] == []  # -20 + 3 stakes = the one win
    [joined] = public_demo.sanitize({"days": [day(1, 1, 3, -20.0), day(2, 2, 2, 5.0)]})["days"]
    assert (joined["game_date"], joined["bets"], joined["pnl"]) == ("2026-12-02", 8, -15)


def test_public_averages_of_one_or_two_props_are_hidden():
    bins = {"bins": {"model": [{"n": 1, "mean_pred": .5829}], "market": [{"n": 1, "mean_pred": .5829}, {"n": 9, "mean_pred": .5129}]}}
    out = public_demo.sanitize(bins)["bins"]
    assert out == {"model": [{"n": 1, "mean_pred": .5829}], "market": [{"n": 9, "mean_pred": .51}]}
    assert public_demo.sanitize({"clv": .0123, "n_clv": 1})["clv"] is None


def test_public_text_keeps_rates_when_the_price_is_100():
    bet = {"side": "over", "line": 2.5, "odds_american": 100, "explanation": "at 100, opponent points per 100"}
    assert public_demo.sanitize(bet)["explanation"] == "at [price hidden], opponent points per 100"


@pytest.mark.parametrize("text", ["2026-12-27T00:30:00", "pts-lgbm-20261214100512-ab12", "delta NLL -0.0012", "24-102 record"])
def test_public_demo_leaves_other_text_alone(text):
    assert public_demo.sanitize({"note": text}) == {"note": text}


def test_public_ledger_joins_days_with_few_bets():
    rows, balance = [{"ts": "2026-12-01T10:00:00", "event": "start", "amount": 1000, "balance": 1000}], 1000
    for day, amounts in ((2, [18.2, -20, -20]), (3, [9.1, 8.3, -10]), (4, [5.5])):
        for a in amounts:
            balance += a
            rows.append({"ts": f"2026-12-0{day}T10:00:00", "event": "settle", "amount": a, "balance": balance})
    out = public_demo.sanitize({"ledger": rows})["ledger"]
    assert [(r["ts"][:10], r["amount"], r["balance"], r["settled"]) for r in out] == [
        ("2026-12-01", 1000, 1000, 0), ("2026-12-03", -14, 986, 6)]  # the 4th waits


# ------------------------------------------------------------------ explanations
def test_a_failing_llm_never_breaks_a_run_and_is_logged(caplog):
    def boom(**kw):
        raise TypeError("no API key")
    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=boom)))
    assert explain.explain_all([FACTS], client=client)["b1"][1] == "template"
    assert "no API key" in caplog.text


def test_a_blank_explanation_gets_the_template_and_a_warning(caplog):
    assert explain.explain_all([FACTS], client=FakeLLM("  "))["b1"][1] == "template"
    assert "1 of 1 bets" in caplog.text


# ------------------------------------------------------------------ tick
@pytest.fixture
def quiet_tick(monkeypatch):
    """A tick with the network and side jobs stubbed. Returns the list of price fetches."""
    fetched = []
    monkeypatch.setattr(nba, "ingest_schedule", lambda *a, **k: 0)
    monkeypatch.setattr(lines, "log_lines", lambda con, run_label="manual", **k: fetched.append(run_label) or 1)
    monkeypatch.setattr(injuries, "ingest_for_cutoff", lambda *a, **k: None)
    monkeypatch.setattr(tick, "_export", lambda con: None)
    monkeypatch.setattr(tick, "_run_monitor", lambda con, now: None)
    monkeypatch.setattr(tick, "_done", lambda con, kind, key, real=tick._done: kind in ("logs", "open") or real(con, kind, key))
    return fetched


def test_a_failed_pick_run_is_retried_once(con, monkeypatch, quiet_tick):
    _games(con, TIP)
    runs = []

    def fail(*a, **k):
        runs.append(1)
        raise RuntimeError("down")

    monkeypatch.setattr(graph, "run_agent", fail)
    for minutes in (70, 60, 50, 41):
        tick.run_tick(con, TIP - timedelta(minutes=minutes))
    assert len(runs) == 2 and quiet_tick == ["pick", "pick"]  # prices were still logged each time


def test_a_pick_run_that_recovers_is_not_repeated(con, monkeypatch, quiet_tick):
    _games(con, TIP)
    runs = []

    def flaky(*a, **k):
        runs.append(1)
        if len(runs) == 1:
            raise RuntimeError("down")

    monkeypatch.setattr(graph, "run_agent", flaky)
    for minutes in (70, 60, 50):
        tick.run_tick(con, TIP - timedelta(minutes=minutes))
    assert len(runs) == 2


def test_a_missed_pick_is_logged_once(con, quiet_tick, caplog):
    _games(con, TIP)
    tick.run_tick(con, TIP - timedelta(minutes=25))
    tick.run_tick(con, TIP - timedelta(minutes=21))
    assert caplog.text.count("no pick run") == 1


def test_a_schedule_outage_does_not_cost_the_closing_line(con, monkeypatch, quiet_tick):
    def down(*a, **k):
        raise TimeoutError
    _games(con, TIP)
    monkeypatch.setattr(nba, "ingest_schedule", down)
    tick.run_tick(con, TIP - timedelta(minutes=15))
    assert quiet_tick == ["close"]


def test_nightly_logs_wait_for_the_schedule(con, monkeypatch):
    """Without a fresh schedule last night's games look unfinished and their box scores are dropped."""
    def down(*a, **k):
        raise TimeoutError
    loaded = []
    monkeypatch.setattr(nba, "ingest_schedule", down)
    monkeypatch.setattr(nba, "ingest_season_logs", lambda *a: loaded.append(1))
    monkeypatch.setattr(nba, "ingest_starters", lambda *a: 0)
    monkeypatch.setattr(loop, "nightly", lambda *a, **k: {})
    monkeypatch.setattr(tick, "_export", lambda con: None)
    monkeypatch.setattr(tick, "_run_monitor", lambda con, now: None)
    tick.run_tick(con, datetime(2026, 12, 24, 10, 0))
    assert loaded == []
    monkeypatch.setattr(nba, "ingest_schedule", lambda *a: 0)
    tick.run_tick(con, datetime(2026, 12, 24, 10, 10))
    assert loaded == [1]


def test_a_killed_pick_run_counts_as_a_try(con, monkeypatch, quiet_tick):
    _games(con, TIP)
    runs = []

    def killed(*a, **k):
        runs.append(1)
        raise KeyboardInterrupt

    monkeypatch.setattr(graph, "run_agent", killed)
    for minutes in (70, 60, 50, 41):
        try:
            tick.run_tick(con, TIP - timedelta(minutes=minutes))
        except KeyboardInterrupt:
            pass
    assert len(runs) == 2


@pytest.mark.parametrize("minutes, n_games, n_bets", [(65, 1, 1), (50, 1, 0), (35, 0, 0)])
def test_a_late_pick_run_prices_the_game_but_does_not_bet(slate, minutes, n_games, n_bets):  # noqa: F811
    ctx = nodes.AgentContext(con=slate, fetch=False, explain_client=FakeLLM("unused"))
    out = graph.run_agent(ctx, slate_date=date(2026, 11, 27), run_type="pick", now_utc=TIP - timedelta(minutes=minutes))
    assert (len(out["game_ids"]), out["n_predictions"], len(out["bet_ids"])) == (n_games, n_games, n_bets)


# ------------------------------------------------------------------ weekly job
@pytest.fixture
def weekly(con, monkeypatch):
    """Champions trained last Monday and a stubbed retrain. Returns (stats tried, stats that should fail)."""
    tried, broken = [], set()

    def champion(stat, at):
        con.execute("UPDATE model_registry SET status = 'retired' WHERE stat = ?", [stat])
        con.execute("INSERT INTO model_registry VALUES (?, ?, 'lgbm', '{}', ?, ?, 'x', 'champion', '{}')",
                    [f"{stat}-{at}", stat, at.date(), at])

    def challenge(con, feats, stat):
        tried.append(stat)
        if stat in broken:
            raise RuntimeError("out of memory")
        champion(stat, weekly_now[0])
        return {"stat": stat, "decision": "refreshed", "version": "v"}

    weekly_now = [MONDAY]
    for s in registry.LINED_STATS:
        champion(s, MONDAY - timedelta(days=7))
    from propscout.features import pipeline
    monkeypatch.setattr(pipeline, "build_features", lambda con: (pd.DataFrame(), {}))
    monkeypatch.setattr(pipeline, "save_features", lambda *a: None)
    monkeypatch.setattr(retrain, "challenge", challenge)
    monkeypatch.setattr(recalibrate, "fit", lambda con, s: {"stat": s})
    monkeypatch.setattr(anchor, "fit", lambda con: {})
    monkeypatch.setattr(retrospective, "run", lambda con: {})

    def night(days):
        weekly_now[0] = MONDAY + timedelta(days=days)
        tried.clear()
        return loop.nightly(con, weekly_now[0]), list(tried)

    return night, broken


def test_one_failed_stat_neither_stops_the_others_nor_waits_a_week(weekly):
    night, broken = weekly
    broken.add("reb")
    out, tried = night(0)
    assert tried == ["pts", "reb", "ast", "pra"] and "anchored" in out
    assert night(0)[1] == []          # one try a day
    out, tried = night(1)
    assert tried == ["reb"] and "anchored" not in out  # the follow-up steps run once a week
    broken.clear()
    assert night(2)[1] == ["reb"]
    assert night(3)[1] == [] and night(6)[1] == []
    assert night(7)[1] == ["pts", "reb", "ast", "pra"]


def test_steps_after_the_refits_run_the_next_night_if_the_job_died_before_them(con, weekly, monkeypatch):
    night, _ = weekly

    def killed(con, s):
        raise KeyboardInterrupt
    monkeypatch.setattr(recalibrate, "fit", killed)
    with pytest.raises(KeyboardInterrupt):
        night(0)
    monkeypatch.setattr(recalibrate, "fit", lambda con, s: {"stat": s})
    assert "anchored" not in night(0)[0]
    out, tried = night(1)
    assert "anchored" in out and tried == []
    assert "anchored" not in night(2)[0]


# ------------------------------------------------------------------ loading
def test_empty_box_scores_are_not_cached_and_do_not_block_later_games(con, monkeypatch, tmp_path):
    monkeypatch.setattr(nba, "CACHE", http.DiskCache(tmp_path))
    monkeypatch.setattr(nba, "NBA_LIMITER", SimpleNamespace(wait=lambda: None))
    asked = []

    def box(game_id, timeout):
        asked.append(game_id)
        team = {"players": [{"personId": 1, "position": "G", "comment": ""}]}
        return SimpleNamespace(get_dict=lambda: {"boxScoreTraditional": {"homeTeam": team} if game_id == "g4" else None})

    monkeypatch.setattr(nba.boxscoretraditionalv3, "BoxScoreTraditionalV3", box)
    for i in range(5):
        con.execute("INSERT INTO player_games (game_id, player_id, season, game_date) VALUES (?, 1, '2026-27', '2026-12-01')", [f"g{i}"])
    assert nba.ingest_starters(con, "2026-27") == 1
    asked.clear()
    nba.ingest_starters(con, "2026-27")
    assert asked == ["g0", "g1", "g2", "g3"]


def test_repeating_price_pages_stop(monkeypatch):
    src = lines.SharpAPISource(api_key="x")
    monkeypatch.setattr(src, "_get", lambda params: {"data": [1], "pagination": {"has_more": True, "next_cursor": "same"}})
    assert len(src.fetch(["player_points"])) == 2


def test_a_broken_anthropic_install_gives_the_template(monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", None)  # makes the import fail
    assert explain.explain_all([FACTS])[FACTS["bet_id"]][1] == "template"


# ------------------------------------------------------------------ dashboard export
def test_the_dashboard_keeps_last_season_until_enough_players_qualify(con):
    def add(season, n, minutes):
        db.upsert(con, "player_games", pd.DataFrame([{"game_id": f"{season}-{i}", "player_id": i, "season": season,
                  "game_date": "2027-10-20", "min": minutes} for i in range(n)]))
    add("2026-27", 60, 200)
    add("2027-28", 60, 30)
    assert export._current_season(con) == "2026-27"
    con.execute("UPDATE player_games SET min = 200")
    assert export._current_season(con) == "2027-28"


def test_a_bet_is_shown_with_its_own_book_line_and_edge(con, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    d = tmp_path / "agent" / "r"
    d.mkdir(parents=True)
    base = {"game_id": "g", "player_id": 7, "player_name": "P", "stat": "reb", "tip_utc": TIP, "over_american": -110,
            "under_american": -110, "model_mean": 5.0, "min_ewm4": 32.0, "own_status_code": 0, "report_ok": 1, "p_over_fair": 0.45}
    pd.DataFrame([{**base, "book": "fd", "line": 3.5, "p_over_model": 0.57},
                  {**base, "book": "dk", "line": 2.5, "p_over_model": 0.99}]).to_parquet(d / "predictions.parquet")
    row = dict.fromkeys(con.execute("SELECT * FROM paper_bets LIMIT 0").df().columns)
    row.update(bet_id="b", run_id="r", dry_run=False, game_id="g", player_id=7, stat="reb", side="over", book="fd", line=3.5,
               odds_american=-110, stake=10.0, status="open")
    db.upsert(con, "paper_bets", pd.DataFrame([row]))
    [r] = export.decisions(con, "r")
    assert (r["decision"], r["book"], r["line"], r["model_p"]) == ("bet", "fd", 3.5, 0.57)


def test_today_keeps_earlier_bets_of_the_slate(con, monkeypatch):
    """Each run prices only the next games: the newest run must not hide what earlier ones bet."""
    con.execute("INSERT INTO agent_runs (run_id, run_type, slate_date, started_at) VALUES "
                "('a', 'pick', '2026-12-19', '2026-12-19 22:00'), ('b', 'pick', '2026-12-19', '2026-12-20 00:00'), "
                "('old', 'pick', '2026-12-18', '2026-12-18 22:00'), ('d', 'dry', '2026-12-19', '2026-12-19 12:00')")
    row = lambda player, decision, edge, late=False: {"tip_utc": TIP, "game_id": "g", "player_id": player, "stat": "pts",
                                          "decision": decision, "edge": edge, "late": late}
    by_run = {"a": [row(1, "bet", .1), row(2, "pass", .1), row(3, "pass", .1)],
              "b": [row(1, "pass", .2), row(2, "pass", .3), row(3, "pass", .4, late=True)]}
    monkeypatch.setattr(export, "decisions", lambda con, run_id: by_run[run_id])
    latest = con.execute("SELECT * FROM agent_runs WHERE run_id = 'b'").df().iloc[0]
    assert [(d["player_id"], d["decision"], d["edge"]) for d in export.slate_decisions(con, latest)] == [
        (1, "bet", .1), (2, "pass", .3), (3, "pass", .1)]


def test_start_time_comes_from_the_schedule_when_the_api_omits_it(con):
    from propscout.ingest import lines
    _games(con, TIP)
    home, away = con.execute("SELECT home_abbr, away_abbr FROM games").fetchone()
    con.execute("INSERT INTO games (game_id, home_abbr, away_abbr, tip_utc) VALUES ('later', ?, ?, ?)",
                [home, away, TIP + timedelta(days=2)])
    df = pd.DataFrame([{"event_id": e, "start_utc": None, "home_abbr": h, "away_abbr": away, "seen_at": TIP + timedelta(minutes=m)}
                       for e, h, m in (("e1", home, -120), ("e2", "XXX", -120), ("e3", home, 10))])
    out = lines._fill_start(con, df)["start_utc"]
    assert out[0] == TIP and pd.isna(out[1])
    assert out[2] == TIP  # seen during the game: not the teams' next meeting


def test_sportsbook_nicknames_match_the_box_score():
    from propscout.names import player_key
    assert player_key("Nicolas Claxton") == player_key("Nic Claxton")
    assert player_key("Ron Holland II") == player_key("Ronald Holland II")
    assert player_key("Yang, Hansen") == player_key("Yang Hansen")


@pytest.mark.parametrize("message, skipped", [("IO Error: Could not set lock on file", True),
                                              ("IO Error: file is not a valid DuckDB database file", False)])
def test_only_a_locked_database_skips_the_tick(monkeypatch, message, skipped):
    import duckdb
    from propscout import cli

    def connect(*a, **k):
        raise duckdb.IOException(message)

    monkeypatch.setattr(cli.db, "connect", connect)
    if skipped:
        return cli.cmd_tick(None)
    with pytest.raises(duckdb.IOException):
        cli.cmd_tick(None)


def test_a_calibrator_that_stops_helping_is_retired(con, monkeypatch):
    con.execute("INSERT INTO model_registry (version, stat, model_type, status) VALUES ('old', 'pts', 'calibrator', 'active')")
    n = 1000
    p = [0.2 + 0.6 * (i % 10) / 9 for i in range(n)]
    df = pd.DataFrame({"game_date": [date(2026, 11, 1) + timedelta(days=i // 25) for i in range(n)], "p_raw": p,
                       "went_over": [float((i * 7919) % 1000 / 1000 < q) for i, q in enumerate(p)]})  # already calibrated
    monkeypatch.setattr(recalibrate, "settled_predictions", lambda con, stat: df)
    status = lambda: con.execute("SELECT status FROM model_registry WHERE version = 'old'").fetchone()[0]
    monkeypatch.setattr(recalibrate, "MIN_TEST_DATES", 99)
    assert recalibrate.fit(con, "pts")["decision"] == "skipped" and status() == "active"  # too few dates to tell
    monkeypatch.setattr(recalibrate, "MIN_TEST_DATES", 10)
    assert recalibrate.fit(con, "pts")["decision"] == "kept uncalibrated" and status() == "retired"
