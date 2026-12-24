"""Two things that went wrong live: bets priced from an old snapshot, and lineups never loaded."""
from datetime import date, datetime, timedelta

import pandas as pd
import pytest
from test_agent import NOW, FakeLLM, slate  # noqa: F401  (slate is a fixture)

from propscout import tick
from propscout.agent import graph, nodes
from propscout.ingest import injuries, lines, nba
from propscout.learn import loop


def run_with_fetch(con, monkeypatch, snapshot):
    """A pick run whose price fetch, a few seconds after now_utc, stores `snapshot` rows:
    {source_player_id: (line, over, under)}."""
    monkeypatch.setattr(nba, "ingest_schedule", lambda *a, **k: 0)
    monkeypatch.setattr(injuries, "ingest_for_cutoff", lambda *a, **k: None)

    def log_lines(con, run_label="manual", **k):
        at = NOW + timedelta(seconds=7)
        for pid, (line, over, under) in snapshot.items():
            con.execute("""INSERT INTO prop_lines BY NAME SELECT * REPLACE (? AS source_player_id, ? AS line,
                           ? AS over_american, ? AS under_american, ? AS seen_at, ? AS run_label)
                           FROM prop_lines WHERE run_label = 'pick' LIMIT 1""", [pid, line, over, under, at, run_label])
        return len(snapshot)

    monkeypatch.setattr(lines, "log_lines", log_lines)
    ctx = nodes.AgentContext(con=con, fetch=True, explain_client=FakeLLM("unused"))
    return graph.run_agent(ctx, slate_date=date(2026, 11, 27), run_type="manual", now_utc=NOW)


def test_bets_use_the_price_the_run_just_fetched(slate, monkeypatch):  # noqa: F811
    out = run_with_fetch(slate, monkeypatch, {"jb": (24.5, -115, -105)})  # the stored older price is -110
    assert out["n_lines"] == 1
    line, odds, placed = slate.execute("SELECT line, odds_american, placed_at FROM paper_bets").fetchone()
    assert (line, odds, placed) == (24.5, -115, NOW + timedelta(seconds=7))
    assert slate.execute("SELECT seen_at FROM predictions").fetchall() == [(placed,)]


@pytest.mark.parametrize("snapshot", [{}, {"someone_else": (10.5, -110, -110)}])
def test_a_prop_missing_from_the_new_snapshot_is_not_bet_at_its_old_price(slate, monkeypatch, snapshot):  # noqa: F811
    slate.execute("UPDATE prop_lines SET player_key = 'jalenbrunson'")
    if snapshot:  # another game's prop: a snapshot came back, but without this slate's
        monkeypatch.setattr(nodes.market, "latest_lines", lambda con, at, ids: con.execute(
            "SELECT *, '0022600001' AS game_id FROM prop_lines WHERE source_player_id = 'jb'").df())
    out = run_with_fetch(slate, monkeypatch, snapshot)
    assert out["n_lines"] == 0 and out["bet_ids"] == []
    assert slate.execute("SELECT count(*) FROM paper_bets").fetchone() == (0,)


# ------------------------------------------------------------------ starters
def _games(con, n):
    for i in range(n):
        con.execute("INSERT INTO player_games (game_id, player_id, season, game_date) VALUES (?, 1, '2026-27', '2026-12-01')",
                    [f"g{i}"])


def test_starters_stop_after_repeated_failures_and_catch_up_later(con, monkeypatch):
    _games(con, 6)
    asked = []
    row = lambda g: pd.DataFrame([{"game_id": g, "player_id": 1, "starter": True, "start_position": "G", "dnp_comment": None}])

    def outage(g):
        asked.append(g)
        if len(asked) > 1:
            raise TimeoutError
        return row(g)

    monkeypatch.setattr(nba, "_starters_for_game", outage)
    assert nba.ingest_starters(con, "2026-27") == 1 and len(asked) == 1 + nba.MAX_FAILURES
    monkeypatch.setattr(nba, "_starters_for_game", row)
    assert nba.ingest_starters(con, "2026-27") == 5


@pytest.mark.parametrize("broken", [False, True])
def test_nightly_tick_loads_starters_before_settling_and_survives_an_outage(con, monkeypatch, broken):
    order = []

    def starters(*a):
        order.append("starters")
        if broken:
            raise TimeoutError
        return 10

    monkeypatch.setattr(nba, "ingest_schedule", lambda *a, **k: 0)
    monkeypatch.setattr(nba, "ingest_season_logs", lambda *a, **k: order.append("logs"))
    monkeypatch.setattr(nba, "ingest_starters", starters)
    monkeypatch.setattr(loop, "nightly", lambda *a, **k: order.append("nightly"))
    monkeypatch.setattr(tick, "_export", lambda con: None)
    monkeypatch.setattr(tick, "due_actions", lambda con, now: [("logs", "2026-12-24")])
    tick.run_tick(con, datetime(2026, 12, 24, 10, 0))
    assert order == ["logs", "starters", "nightly"]
    assert con.execute("SELECT count(*) FROM tick_log WHERE kind = 'logs'").fetchone() == (1,)  # marked done
