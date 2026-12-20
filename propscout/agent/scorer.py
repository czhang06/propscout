"""Nightly scorer: settle open paper bets once box scores are in.

- won / lost / push from the final box score; a player who did not play is a void
  (stake returned), as books treat it.
- P&L at the logged odds; the virtual bankroll ledger is updated (dry-run bets
  are scored but never touch the ledger).
- Closing-line value: the closing line for the same book/player/market. If the
  line did not move, clv_p = no-vig closing P(side) - no-vig P(side) when the bet
  was placed (positive = the market moved toward the bet). line_move is the
  line change in the bet's favour (e.g. +1 = an over at 24.5 closed at 25.5).
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

import duckdb
import numpy as np
import pandas as pd

from ..eval.market import american_to_prob, devig
from . import bankroll

log = logging.getLogger(__name__)
SETTLE_AFTER = timedelta(hours=4)  # after tip-off; logs refresh at 05:00 ET


def settle(con: duckdb.DuckDBPyConnection, now_utc: datetime | None = None) -> pd.DataFrame:
    now = (now_utc or datetime.now(timezone.utc)).replace(tzinfo=None)
    bets = con.execute("""
        SELECT b.*, g.game_status,
               (SELECT count(*) FROM player_games pg WHERE pg.game_id = b.game_id) AS box_rows
        FROM paper_bets b JOIN games g USING (game_id)
        WHERE b.status = 'open' AND b.tip_utc <= ?""", [now - SETTLE_AFTER]).df()
    bets = bets[(bets["game_status"] == 3) & (bets["box_rows"] > 0)]
    if bets.empty:
        return bets
    box = con.execute("""SELECT game_id, player_id, pts, reb, ast, pts + reb + ast AS pra, stl, blk, fg3m
                         FROM player_games WHERE game_id IN (SELECT DISTINCT game_id FROM paper_bets
                                                              WHERE status = 'open')""").df()
    close = con.execute("SELECT source, book, event_id, source_player_id, market, line AS close_line, "
                        "over_american AS c_over, under_american AS c_under FROM prop_close").df()
    bets = bets.drop(columns=["close_line", "close_odds_american", "close_market_p", "clv_p", "line_move", "actual"])
    b = bets.merge(box, on=["game_id", "player_id"], how="left", suffixes=("", "_box"))
    b = b.merge(close, on=["source", "book", "event_id", "source_player_id", "market"], how="left")
    out = []
    for r in b.itertuples():
        actual = getattr(r, r.stat) if pd.notna(getattr(r, r.stat, np.nan)) else np.nan
        if np.isnan(actual):
            status, pnl = "void", 0.0
        elif actual == r.line:
            status, pnl = "push", 0.0
        else:
            won = (actual > r.line) if r.side == "over" else (actual < r.line)
            status = "won" if won else "lost"
            pnl = r.stake * (r.odds_decimal - 1) if won else -r.stake
        cl, co, cm, clv, move = np.nan, None, np.nan, np.nan, np.nan
        if pd.notna(r.close_line) and pd.notna(r.c_over) and pd.notna(r.c_under):
            p_over = float(devig(american_to_prob([r.c_over]), american_to_prob([r.c_under]))[0])
            cl = r.close_line
            co = int(r.c_over if r.side == "over" else r.c_under)
            cm = p_over if r.side == "over" else 1 - p_over
            move = (cl - r.line) * (1 if r.side == "over" else -1)
            if cl == r.line:
                clv = cm - r.market_p
        out.append({"bet_id": r.bet_id, "status": status, "actual": actual, "pnl": round(pnl, 2),
                    "close_line": cl, "close_odds_american": co, "close_market_p": cm, "clv_p": clv,
                    "line_move": move, "dry_run": r.dry_run})
    res = pd.DataFrame(out)
    for r in res.itertuples():
        con.execute("""UPDATE paper_bets SET status = ?, actual = ?, pnl = ?, settled_at = ?, close_line = ?,
                       close_odds_american = ?, close_market_p = ?, clv_p = ?, line_move = ? WHERE bet_id = ?""",
                    [r.status, None if np.isnan(r.actual) else float(r.actual), r.pnl, now,
                     None if np.isnan(r.close_line) else float(r.close_line),
                     None if r.close_odds_american is None or pd.isna(r.close_odds_american) else int(r.close_odds_american),
                     None if np.isnan(r.close_market_p) else float(r.close_market_p),
                     None if np.isnan(r.clv_p) else float(r.clv_p),
                     None if np.isnan(r.line_move) else float(r.line_move), r.bet_id])
        if not r.dry_run and r.pnl != 0:
            bankroll.post(con, "settle", r.bet_id, r.pnl, r.status)
    log.info("settled %d bets: %s", len(res), res["status"].value_counts().to_dict())
    return res


def summary(con: duckdb.DuckDBPyConnection, dry: bool = False) -> dict:
    s = con.execute("""
        SELECT count(*) AS bets, sum((status = 'won')::INT) AS won, sum((status = 'lost')::INT) AS lost,
               sum(stake) FILTER (WHERE status IN ('won', 'lost')) AS staked, sum(pnl) AS pnl,
               avg(clv_p) AS avg_clv_p, avg(line_move) AS avg_line_move,
               avg((line_move > 0)::INT) FILTER (WHERE line_move IS NOT NULL AND line_move <> 0) AS beat_close_rate
        FROM paper_bets WHERE status <> 'open' AND dry_run = ?""", [dry]).df().iloc[0].to_dict()
    s["roi"] = (s["pnl"] / s["staked"]) if s.get("staked") else None
    return s


def summary_by_policy(con: duckdb.DuckDBPyConnection) -> list[dict]:
    """One scoreboard per policy version (bankroll bets only), oldest first, with 95% CIs
    on ROI and CLV resampling game dates. Nothing is reset: each policy is scored on its own bets."""
    from ..eval import harness
    df = con.execute("""SELECT b.policy_version, b.placed_at, b.stake, b.pnl, b.clv_p, b.status, g.game_date
                        FROM paper_bets b JOIN games g USING (game_id) WHERE NOT b.dry_run""").df()
    out = []
    for ver, g in df.groupby("policy_version", sort=False):
        done = g[g["status"].isin(["won", "lost"])]
        row = {"policy_version": ver, "first_bet": g["placed_at"].min(), "last_bet": g["placed_at"].max(),
               "bets": len(done), "open": int((g["status"] == "open").sum()),
               "won": int((done["status"] == "won").sum()), "lost": int((done["status"] == "lost").sum()),
               "staked": float(done["stake"].sum()), "pnl": float(done["pnl"].sum()),
               "roi": None, "roi_lo": None, "roi_hi": None, "clv": None, "clv_lo": None, "clv_hi": None}
        if len(done):
            # ROI as total P&L over total stake, resampled by game date (stake-weighted)
            per = done.groupby("game_date").agg(p=("pnl", "sum"), s=("stake", "sum"))
            rng = np.random.default_rng(0)
            idx = rng.integers(0, len(per), size=(1000, len(per)))
            boots = per["p"].to_numpy()[idx].sum(1) / per["s"].to_numpy()[idx].sum(1)
            row.update(roi=row["pnl"] / row["staked"], roi_lo=float(np.quantile(boots, .025)),
                       roi_hi=float(np.quantile(boots, .975)))
        clv = g[g["clv_p"].notna()]
        if len(clv):
            m, lo, hi = harness.bootstrap_mean(clv["clv_p"].to_numpy(), clv["game_date"].to_numpy())
            row.update(clv=m, clv_lo=lo, clv_hi=hi)
        out.append(row)
    return sorted(out, key=lambda r: r["first_bet"])

