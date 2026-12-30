"""Faults in pricing, bet selection, staking and settlement that the older tests let through.

Found by mutation testing (Dec 2026). Expected values are worked out by hand in the comments."""
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from propscout import db
from propscout.agent import bankroll, clv, nodes, record, scorer
from propscout.agent.policy import Policy, candidates, select
from propscout.eval import market

TIP = datetime(2026, 11, 28, 0, 30)          # 19:30 ET on 27 November
PLACED = TIP - timedelta(minutes=70)


def add_game(con, gid="g1", tip=TIP, day="2026-11-27", status=3):
    con.execute("INSERT INTO games VALUES (?, '2026-27', ?, ?, 'NYK', 'MIA', ?, now()::TIMESTAMP)", [gid, day, tip, status])


def add_box(con, gid="g1", pts=25):
    con.execute("INSERT INTO player_games (game_id, player_id, game_date, player_key, pts, reb, ast) "
                "VALUES (?, 7, '2026-11-27', 'p', ?, 5, 5)", [gid, pts])


def add_line(con, minutes_before_tip, line, over=-110, under=-110, main=True, player="sp"):
    db.upsert(con, "prop_lines", pd.DataFrame([dict(
        source="s", book="fd", event_id="e", start_utc=TIP, home_abbr="NY", away_abbr="MIA", source_player_id=player,
        player_key="p", market="player_points", line=line, is_main_line=main, over_american=over, under_american=under,
        seen_at=TIP - timedelta(minutes=minutes_before_tip), run_label="t")])
        .astype({"over_american": "Int64", "under_american": "Int64"}))


def add_bet(con, bid, gid="g1", dry=False, stake=10.0, status="open", pnl=None, odds=-110, line=24.5, clv_p=None):
    row = dict.fromkeys(con.execute("SELECT * FROM paper_bets LIMIT 0").df().columns)
    row.update(bet_id=bid, run_id="r", dry_run=dry, placed_at=PLACED, game_id=gid, tip_utc=TIP, player_id=7, stat="pts",
               market="player_points", source="s", book="fd", event_id="e", source_player_id=bid, line=line, side="over",
               odds_american=odds, odds_decimal=float(market.american_to_decimal(odds)), stake=stake, market_p=0.5,
               policy_version="v2", status=status, pnl=pnl, clv_p=clv_p)
    db.upsert(con, "paper_bets", pd.DataFrame([row]))


def prop(**kw):
    """One prop whose UNDER is a fair bet: model P(under) 0.43 vs market 0.38, at +150."""
    return pd.DataFrame([{"game_id": "g1", "player_id": 7, "stat": "pts", "book": "fd", "p_over_model": 0.57,
                          "p_over_fair": 0.62, "over_american": -200, "under_american": 150, "min_ewm4": 32.0,
                          "own_status_code": 0, "overround": 0.05, "report_ok": 1, **kw}])


# ------------------------------------------------------------------ which price is on offer
def test_latest_lines_is_the_newest_main_line_at_that_moment(con):
    add_game(con, status=1)
    add_box(con, "old")
    add_line(con, 120, 24.5)
    add_line(con, 60, 25.5, -150, 130)
    add_line(con, 45, 29.5, main=False)      # an alternate line
    add_line(con, 30, 26.5)
    add_line(con, -5, 27.5)                  # live, after tip-off
    at = lambda m: market.latest_lines(con, TIP - timedelta(minutes=m))["line"].tolist()
    assert at(130) == [] and at(60) == [25.5] and at(40) == [25.5]
    assert at(-10) == [26.5]
    # -150 / +130 imply 0.6 and 100/230: the fair over is 0.6 / 1.034783 = 0.579832
    assert market.latest_lines(con, TIP - timedelta(minutes=60))["p_over_fair"].iloc[0] == pytest.approx(0.579832, abs=1e-6)


def test_a_one_sided_price_is_not_an_offer(con):
    add_game(con, status=1)
    add_line(con, 60, 24.5, -110, None)
    assert market.latest_lines(con, TIP).empty


def test_lines_match_the_right_meeting_of_two_teams(con):
    add_game(con, "g1", status=1)
    add_game(con, "g2", TIP + timedelta(days=2), "2026-11-29", status=1)
    add_line(con, 60, 24.5)
    assert market.latest_lines(con, TIP)["game_id"].tolist() == ["g1"]


@pytest.mark.parametrize("status, pts, settled, went_over", [
    (3, 25, True, None),       # exactly on the line: a push, neither over nor under
    (3, 24, True, 0.0),
    (2, 30, False, None),      # still being played
])
def test_outcomes_of_pushes_and_unfinished_games(con, status, pts, settled, went_over):
    add_game(con, status=status)
    add_box(con, pts=pts)
    add_line(con, 10, 25.0)
    r = market.lined_rows(con).iloc[0]
    assert r["settled"] == settled
    assert np.isnan(r["went_over"]) if went_over is None else r["went_over"] == went_over


# ------------------------------------------------------------------ choosing and sizing bets
def test_an_under_is_priced_and_sized_from_the_under_side():
    c = candidates(prop(), Policy())
    assert c["side"].tolist() == ["under"]
    r = c.iloc[0]
    assert (r["model_p"], r["market_p"], r["edge"]) == pytest.approx((0.43, 0.38, 0.05))
    assert r["odds_american"] == 150 and r["ev"] == pytest.approx(0.43 * 1.5 - 0.57)     # 0.075
    # Kelly = EV / net odds = 0.075 / 1.5 = 0.05; a quarter of that on 1000 units is 12.50
    assert select(c, 1000.0, 0.0, Policy())["stake"].tolist() == [12.5]


def test_an_edge_that_does_not_pay_for_the_vig_is_not_bet():
    # 0.55 vs 0.50 is a 5-point edge, but at -120 the EV is 0.55 / 1.2 - 0.45 = 0.0083, below 0.02
    p = prop(p_over_model=0.55, p_over_fair=0.50, over_american=-120, under_american=-120)
    assert candidates(p, Policy()).empty
    assert len(candidates(p.assign(over_american=100), Policy())) == 1


def test_props_with_too_much_vig_are_skipped():
    assert len(candidates(prop(overround=0.12), Policy())) == 1
    assert candidates(prop(overround=0.121), Policy()).empty


def test_segment_rule_keeps_only_segments_that_earned_it():
    p = pd.concat([prop(player_id=i, segment_eligible=e) for i, e in enumerate([True, False, None])], ignore_index=True)
    assert candidates(p, Policy(), require_segment=True)["player_id"].tolist() == [0]
    assert candidates(p.drop(columns="segment_eligible"), Policy(), require_segment=True).empty


def test_one_bet_per_prop_at_the_best_price():
    p = pd.concat([prop(book="fd"), prop(book="dk", under_american=155), prop(book="mgm", under_american=145)])
    bets = select(candidates(p, Policy()), 1000.0, 0.0, Policy())
    assert bets["book"].tolist() == ["dk"]


def test_one_bet_per_player_per_game_takes_the_best_ev_stat():
    p = pd.concat([prop(), prop(stat="pra", under_american=155), prop(stat="ast", under_american=145),
                   prop(player_id=99), prop(game_id="another game")])
    bets = select(candidates(p, Policy()), 1000.0, 0.0, Policy())
    first = prop().iloc[0]
    assert sorted(zip(bets["game_id"], bets["player_id"], bets["stat"])) == sorted([
        (first["game_id"], first["player_id"], "pra"), (first["game_id"], 99, first["stat"]),
        ("another game", first["player_id"], first["stat"])])


def test_a_stat_whose_stake_is_too_small_does_not_block_the_next_one():
    # On 40 units, quarter Kelly: at +900 EV 0.10, Kelly 0.0111 -> 0.11; at +240
    # EV 0.088, Kelly 0.0367 -> 0.37. With a 0.2 minimum only the second can be bet, though its EV is lower.
    p = pd.concat([prop(stat="pts", p_over_model=0.89, p_over_fair=0.935, under_american=900),
                   prop(stat="reb", p_over_model=0.68, p_over_fair=0.73, under_american=240)])
    pol = Policy(min_stake=0.2)
    c = candidates(p, pol)
    assert c.sort_values("ev", ascending=False)["stat"].tolist() == ["pts", "reb"]
    assert select(c, 40.0, 0.0, pol)["stat"].tolist() == ["reb"]


def test_an_earlier_bet_on_a_player_blocks_his_other_stats_in_that_game():
    first = prop().iloc[0]
    c = candidates(pd.concat([prop(stat="pra"), prop(stat="ast"), prop(player_id=99)]), Policy())
    bets = select(c, 1000.0, 0.0, Policy(), already_bet={(first["game_id"], first["player_id"])})
    assert bets["player_id"].tolist() == [99]


def test_daily_cap_drops_the_lowest_ev_bets_first():
    p = pd.concat([prop(player_id=i, under_american=o) for i, o in enumerate([150, 160, 155])])
    # Quarter Kelly on 1000 units: at +160 (1.6 * 0.43 - 0.57) / 1.6 = 0.07375 -> 18.44, at +155 0.062258 -> 15.56,
    # at +150 12.50. 65 of the day's 100 are used: 18.44 + 15.56 = 34.00 fits in the last 35, the +150 bet doesn't.
    bets = select(candidates(p, Policy()), 1000.0, 65.0, Policy())
    assert bets["player_id"].tolist() == [1, 2] and bets["stake"].tolist() == [18.44, 15.56]


def test_stakes_below_the_minimum_are_not_placed():
    c = candidates(prop(), Policy())
    assert select(c, 80.0, 0.0, Policy())["stake"].tolist() == [1.0]     # 1.25% of 80
    assert select(c, 79.0, 0.0, Policy()).empty                          # 0.99


# ------------------------------------------------------------------ bankroll
def test_exposure_and_daily_stake_ignore_dry_runs_and_other_days(con):
    add_game(con, "g1")
    add_game(con, "g2", TIP + timedelta(days=1), "2026-11-28")
    add_bet(con, "a", "g1", stake=10)
    add_bet(con, "b", "g1", stake=20, status="lost")
    add_bet(con, "c", "g2", stake=40)
    add_bet(con, "dry", "g1", stake=80, dry=True)
    assert bankroll.open_exposure(con) == 50.0                       # a + c
    assert bankroll.staked_on(con, date(2026, 11, 27)) == 30.0       # a + b, although the tip is 28 Nov in UTC


def test_new_bets_are_sized_on_the_money_not_already_at_risk(con, tmp_path):
    add_game(con, "g1", status=1)
    add_game(con, "g0", TIP - timedelta(days=1), "2026-11-26", status=1)
    bankroll.ensure_started(con, 1000.0)
    add_bet(con, "open", "g0", stake=200)
    extra = dict(tip_utc=TIP, player_name="P", team_abbr="NYK", opp_abbr="MIA", market="player_points", source="s",
                 event_id="e", source_player_id="sp", line=24.5, model_mean=25.0, model_version="m")
    path = tmp_path / "predictions.parquet"
    prop(**extra).to_parquet(path)
    state = {"run_id": "r1", "run_type": "pick", "slate_date": "2026-11-27", "now_utc": PLACED.isoformat(), "predictions_path": str(path)}
    out = nodes.place_bets(state, SimpleNamespace(context=nodes.AgentContext(con=con, fetch=False)))
    # 1.25% of the 800 units that are free, not of 1000
    assert con.execute("SELECT stake FROM paper_bets WHERE bet_id = ?", out["bet_ids"]).fetchall() == [(10.0,)]


# ------------------------------------------------------------------ settlement
def test_a_game_in_progress_is_not_settled(con):
    add_game(con, status=2)
    add_box(con, pts=10)
    add_bet(con, "x")
    assert scorer.settle(con, TIP + timedelta(hours=6)).empty


def test_settlement_waits_four_hours_after_tip(con):
    add_game(con)
    add_box(con)
    add_bet(con, "x")
    assert scorer.settle(con, TIP + timedelta(hours=3, minutes=59)).empty
    assert scorer.settle(con, TIP + timedelta(hours=4))["status"].tolist() == ["won"]


def test_summary_return_leaves_out_refunded_stakes(con):
    add_bet(con, "w", stake=10, status="won", pnl=9.0)
    add_bet(con, "p", stake=30, status="push", pnl=0.0)
    s = scorer.summary(con)
    assert s["staked"] == 10.0 and s["roi"] == pytest.approx(0.9)


def test_return_intervals_span_a_good_and_a_bad_night(con):
    """+10 on 10 one night, -10 on 10 the next. A resample of two nights returns -1, 0 or +1 with chances
    1/4, 1/2, 1/4, so the 95% interval is [-1, 1] around 0."""
    add_game(con, "g1")
    add_game(con, "g2", TIP + timedelta(days=1), "2026-11-28")
    add_bet(con, "w", "g1", status="won", pnl=10.0, odds=100)
    add_bet(con, "l", "g2", status="lost", pnl=-10.0)
    [s] = scorer.summary_by_policy(con)
    assert (s["roi"], s["roi_lo"], s["roi_hi"]) == (0.0, -1.0, 1.0)
    e = record._return_on_stake(pd.Series([10.0, -10.0]), pd.Series([10.0, 10.0]), pd.Series(["d1", "d2"]))
    assert (e.n, e.mean, e.lo, e.hi) == (2, 0.0, -1.0, 1.0)


# ------------------------------------------------------------------ closing-line value
def measured(con, bid):
    return clv.compute(con, con.execute("SELECT * FROM paper_bets WHERE bet_id = ?", [bid]).df()).iloc[0]


def test_the_offer_is_the_nearest_snapshot_and_the_close_is_the_last(con):
    add_bet(con, "x")
    for minutes, over in ((79, -101), (69, -102), (62, -103), (25, -104), (5, -105)):
        add_line(con, minutes, 24.5, over, -110, player="x")
    r = measured(con, "x")
    assert (r["offer_odds_american"], r["close_odds_american"]) == (-102, -105)


def test_expected_return_at_the_recorded_price_uses_the_recorded_odds(con):
    add_bet(con, "x", odds=120)
    add_line(con, 70, 24.5, player="x")
    add_line(con, 10, 24.5, -150, 130, player="x")
    r = measured(con, "x")                                             # fair close 0.579832
    assert r["ev_close_recorded"] == pytest.approx(0.579832 * 2.2 - 1, abs=1e-5)
    assert r["ev_close_offer"] == pytest.approx(0.579832 * (1 + 10 / 11) - 1, abs=1e-5)


def test_a_recompute_that_fails_part_way_changes_nothing(con, monkeypatch):
    for b in ("x", "y"):
        add_bet(con, b, status="won", pnl=9.09, clv_p=0.3)
        add_line(con, 70, 24.5, player=b)
        add_line(con, 10, 24.5, -150, 130, player=b)
    real = clv.store

    def half(con, rows):
        real(con, rows.head(1))
        raise RuntimeError("disk full")

    monkeypatch.setattr(clv, "store", half)
    with pytest.raises(RuntimeError):
        clv.recompute(con, apply=True)
    assert con.execute("SELECT clv_p FROM paper_bets").fetchall() == [(0.3,), (0.3,)]
    assert con.execute("SELECT count(*) FROM bet_clv").fetchone() == (0,)
