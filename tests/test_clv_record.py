"""Closing-line value, the betting record and the verdict, on hand-checked examples."""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from propscout import config, db
from propscout.agent import bankroll, clv, record, scorer
from propscout.eval.market import american_to_decimal, american_to_prob, devig

TIP = datetime(2026, 11, 28, 0, 30)
PLACED = TIP - timedelta(minutes=70)
AFTER = TIP + timedelta(hours=6)


def snap(con, player, minutes_before_tip, line, over, under, main=True, start=TIP):
    db.upsert(con, "prop_lines", pd.DataFrame([dict(
        source="s", book="fd", event_id="e", start_utc=start, source_player_id=player, market="player_points",
        line=line, is_main_line=main, over_american=over, under_american=under,
        seen_at=TIP - timedelta(minutes=minutes_before_tip), run_label="t")])
        .astype({"over_american": "Int64", "under_american": "Int64", "start_utc": "datetime64[us]"}))


def bet(con, bid, side="over", line=24.5, odds=-110, market_p=0.5, dry=False, stake=10.0, game="g1", player_id=7):
    row = {c: None for c in con.execute("SELECT * FROM paper_bets LIMIT 0").df().columns}
    row.update(bet_id=bid, run_id="r", dry_run=dry, placed_at=PLACED, game_id=game, tip_utc=TIP, player_id=player_id,
               stat="pts", market="player_points", source="s", book="fd", event_id="e", source_player_id=bid,
               line=line, side=side, odds_american=odds, odds_decimal=float(american_to_decimal(odds)), stake=stake,
               market_p=market_p, policy_version="v2", status="open")
    db.upsert(con, "paper_bets", pd.DataFrame([row]))


@pytest.fixture
def game(con):
    con.execute("INSERT INTO games VALUES ('g1','2026-27','2026-11-27',?,'NYK','MIA',3, now()::TIMESTAMP)", [TIP])
    con.execute("INSERT INTO player_games (game_id, player_id, game_date, pts, reb, ast) "
                "VALUES ('g1', 7, '2026-11-27', 25, 5, 5)")
    bankroll.ensure_started(con, 1000.0)
    return con


def one(con, bid):
    return clv.compute(con, con.execute("SELECT * FROM paper_bets WHERE bet_id = ?", [bid]).df()).iloc[0]


# ------------------------------------------------------------------ odds and CLV math
def test_american_odds_by_hand():
    assert american_to_prob([-150, 130, 100]) == pytest.approx([0.6, 100 / 230, 0.5])
    assert american_to_decimal([-150, 130, 100]) == pytest.approx([1 + 2 / 3, 2.3, 2.0])
    assert float(devig(american_to_prob(-150), american_to_prob(130))) == pytest.approx(0.6 / (0.6 + 100 / 230))


def test_clv_same_line_is_no_vig_close_minus_no_vig_offer(game):
    bet(game, "o", "over", market_p=0.45)
    bet(game, "u", "under", market_p=0.55)
    for p in ("o", "u"):
        snap(game, p, 70, 24.5, -110, -110)   # on offer: 50/50
        snap(game, p, 10, 24.5, -150, 130)    # close: over 0.6 raw, 0.4348 raw under
    fair = 0.6 / (0.6 + 100 / 230)
    o, u = one(game, "o"), one(game, "u")
    assert o["clv_p"] == pytest.approx(fair - 0.5) and u["clv_p"] == pytest.approx(0.5 - fair)
    assert o["clv_recorded_p"] == pytest.approx(fair - 0.45)               # from the price stored on the bet
    assert o["ev_close_offer"] == pytest.approx(fair * (1 + 100 / 110) - 1)  # vig included


def test_line_move_is_converted_not_dropped(game):
    """The line rose two points: good for the over, bad for the under, and by the same amount."""
    for p, side in (("o", "over"), ("u", "under")):
        bet(game, p, side)
        snap(game, p, 70, 24.5, -110, -110)
        snap(game, p, 10, 26.5, -110, -110)
    o, u = one(game, "o"), one(game, "u")
    assert (o["line_move"], u["line_move"]) == (2.0, -2.0)
    assert 0.03 < o["clv_p"] < 0.15 and u["clv_p"] == pytest.approx(-o["clv_p"])


def test_p_over_at_round_trips_and_handles_whole_lines():
    p = clv.p_over_at(0.5, 24.5, 26.5, "pts")
    assert p < 0.5 and clv.p_over_at(p, 26.5, 24.5, "pts") == pytest.approx(0.5, abs=1e-6)
    assert clv.p_over_at(0.4, 5.5, 5.5, "reb") == 0.4
    # On 25 the push is excluded, so P(over) sits between the half-points either side.
    assert clv.p_over_at(0.5, 24.5, 25.5, "pts") < clv.p_over_at(0.5, 24.5, 25.0, "pts") < 0.5


def test_stale_one_sided_and_after_tip_snapshots_are_not_a_close(game):
    bet(game, "x")
    snap(game, "x", 600, 24.5, -110, -110)      # this morning
    snap(game, "x", 70, 24.5, -110, -110)       # on offer
    snap(game, "x", 45, 24.5, -200, 170)        # too old to be the close
    snap(game, "x", 10, 24.5, -200, None)       # one side pulled
    snap(game, "x", -5, 24.5, -300, 250)        # after tip
    r = one(game, "x")
    assert r["missing"] == "close" and r["clv_p"] is None
    snap(game, "x", 20, 24.5, -150, 130)
    assert one(game, "x")["close_odds_american"] == -150


def test_missing_provider_start_time_does_not_hide_the_close(game):
    bet(game, "x")
    snap(game, "x", 70, 24.5, -110, -110, start=None)
    snap(game, "x", 10, 24.5, -150, 130, start=None)
    assert one(game, "x")["missing"] is None


# ------------------------------------------------------------------ settlement
def test_postponed_game_is_void_even_if_played_later(game):
    bet(game, "x")
    game.execute("UPDATE games SET tip_utc = ?", [TIP + timedelta(days=9)])
    r = scorer.settle(game, AFTER)
    assert list(r["status"]) == ["void"] and bankroll.balance(game) == 1000.0
    assert record.record(game)["settled"] == 0


def test_push_void_and_dry_runs_in_the_record(game):
    bet(game, "won"); bet(game, "push", line=25.0); bet(game, "dnp", player_id=8); bet(game, "dry", dry=True)
    scorer.settle(game, AFTER)
    r = record.record(game)
    assert (r["won"], r["lost"], r["push"], r["void"], r["settled"]) == (1, 0, 1, 1, 2)
    assert r["hit_rate"].n == 1 and r["return_stake_weighted"].mean == pytest.approx(0.909, abs=1e-3)
    assert r["return_flat"].mean == pytest.approx((100 / 110) / 2)     # a push returns the stake: 0 on 1 unit


def test_settle_twice_counts_once(game):
    bet(game, "won")
    scorer.settle(game, AFTER)
    before = game.execute("SELECT count(*), sum(amount) FROM bankroll_ledger").fetchone()
    assert scorer.settle(game, AFTER).empty
    assert game.execute("SELECT count(*), sum(amount) FROM bankroll_ledger").fetchone() == before
    assert record.record(game)["settled"] == 1


def test_failed_settlement_leaves_nothing_half_done(game, monkeypatch):
    bet(game, "won")
    with monkeypatch.context() as m:
        m.setattr(bankroll, "post", lambda *a, **k: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            scorer.settle(game, AFTER)
    assert game.execute("SELECT status FROM paper_bets").fetchone() == ("open",)
    scorer.settle(game, AFTER)
    assert bankroll.balance(game) == pytest.approx(1009.09)


def test_recompute_is_explicit_idempotent_and_keeps_old_values(game):
    bet(game, "x")
    snap(game, "x", 70, 24.5, -110, -110)
    snap(game, "x", 10, 24.5, -150, 130)
    game.execute("UPDATE paper_bets SET status = 'won', pnl = 9.09, clv_p = 0.3, close_line = 24.5")
    row = lambda: game.execute("SELECT status, pnl, clv_p FROM paper_bets").fetchone()
    assert clv.recompute(game)["changed"].tolist() == [True] and row()[2] == 0.3       # looking changes nothing
    clv.recompute(game, apply=True)
    first = row()
    assert first[:2] == ("won", 9.09) and first[2] == pytest.approx(0.5798 - 0.5, abs=1e-3)
    assert clv.recompute(game, apply=True)["changed"].tolist() == [False] and row() == first
    assert game.execute("SELECT count(*), max(orig_clv_p) FROM bet_clv").fetchone() == (1, 0.3)


def test_summary_uses_one_set_of_bets_for_clv_and_beat_the_close(game):
    for p, close in (("up", (24.5, -150, 130)), ("down", (22.5, -110, -110)), ("none", None)):
        bet(game, p)
        snap(game, p, 70, 24.5, -110, -110)
        if close:
            snap(game, p, 10, *close)
    scorer.settle(game, AFTER)
    s = scorer.summary(game)
    assert s["clv_n"] == 2 and s["beat_close_rate"] == 0.5


# ------------------------------------------------------------------ verdict
def rec(n=500, clv_mean=0.01, lo=0.01, offer_lo=0.01, clv_n=None):
    E = record.Estimate
    return {"settled": n, "clv": E(n if clv_n is None else clv_n, clv_mean, 0.0, 0.02),
            "return_stake_weighted": E(n, 0.1, lo, 0.2), "return_offer_flat": E(n, 0.1, offer_lo, 0.2)}


def test_verdict_needs_every_condition():
    assert record.verdict(rec()).state == "edge_supported"
    need = config.EDGE_BAR["min_settled_bets"]
    assert record.verdict(rec(n=need)).state == "edge_supported"
    v = record.verdict(rec(n=need - 1))
    assert (v.state, v.n, v.needed) == ("not_enough_bets", need - 1, need)
    assert record.verdict(rec(clv_n=100)).state == "not_enough_bets"        # settled, but CLV unmeasured
    for bad in (dict(clv_mean=0.0), dict(lo=0.0), dict(offer_lo=-0.01), dict(lo=np.nan)):
        v = record.verdict(rec(**bad))
        assert v.state == "no_edge_shown" and len(v.reasons) == 1 and v.state in record.STATES


def test_empty_record_prints(con):
    r = record.record(con)
    v = record.verdict(r)
    assert v.state == "not_enough_bets" and v.n == 0
    assert "VERDICT: not_enough_bets" in record.format_record(r, v)
