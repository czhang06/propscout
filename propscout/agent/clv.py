"""Closing-line value (CLV): did the market move toward a bet after it was placed?

Three snapshots of the same book/player/market matter for each paper bet:

  recorded  the line and price stored on the bet
  offer     the main line on the book when the bet was placed (the pick-time snapshot,
            within OFFER_MAX_GAP_MINUTES of placed_at)
  close     the last two-sided main line before tip-off, taken after the bet and within
            CLOSE_MAX_AGE_MINUTES of tip. An older one is not a closing line.

clv_p = no-vig P(side) at the close minus no-vig P(side) on offer, both at the offered line.
It is measured from the offer, not from the recorded price, because only the offer could have
been bet. clv_recorded_p is the same number measured from the recorded price.

When the line moved, the closing price is for a different line, so it is converted: find the
negative binomial (per-stat dispersion, config.LINE_DISPERSION) whose P(over closing line)
matches the closing no-vig price, and read P(over bet line) from it. Moved bets are therefore
kept; dropping them would keep only the bets the market did not disagree with.

Everything here is read-only except store() and recompute(apply=True).
"""
from __future__ import annotations

from datetime import timedelta

import duckdb
import numpy as np
import pandas as pd
from scipy import stats as sps

from .. import config
from ..eval.dist import STAT_MAX
from ..eval.market import american_to_decimal, american_to_prob, devig

KEYS = ["source", "book", "event_id", "source_player_id", "market"]
COLS = ["offer_line", "offer_odds_american", "offer_market_p", "offer_seen_at",
        "close_line", "close_odds_american", "close_market_p", "close_seen_at",
        "clv_p", "clv_recorded_p", "ev_close_offer", "ev_close_recorded", "line_move", "missing"]


# ------------------------------------------------------------------ math
def p_over_at(p_over: float, from_line: float, to_line: float, stat: str,
              dispersion: float | None = None) -> float:
    """No-vig P(over to_line) implied by a no-vig P(over from_line). Whole-number lines
    exclude the push, as the prices do. Variance = mean + dispersion * mean^2."""
    if from_line == to_line:
        return float(p_over)
    n = 1.0 / (config.LINE_DISPERSION[stat] if dispersion is None else dispersion)

    def over(mu: float, line: float) -> float:
        p = n / (n + mu)
        k = np.floor(line)
        hi = sps.nbinom.sf(k, n, p)
        return float(hi / (1 - sps.nbinom.pmf(k, n, p)) if line == k else hi)

    lo, hi = 1e-3, float(STAT_MAX[stat])
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if over(mid, from_line) < p_over else (lo, mid)
    return over((lo + hi) / 2, to_line)


def _side(p_over: float, side: str) -> float:
    return p_over if side == "over" else 1.0 - p_over


def measure(bet, offer, close, dispersion: float | None = None) -> dict:
    """CLV fields for one bet. offer / close are snapshot rows (line, over_american,
    under_american, seen_at) or None."""
    out: dict = dict.fromkeys(COLS)
    sign = 1 if bet.side == "over" else -1
    price = lambda s: int(s.over_american if bet.side == "over" else s.under_american)
    fair = lambda s: float(devig(american_to_prob(s.over_american), american_to_prob(s.under_american)))
    if offer is not None:
        out.update(offer_line=float(offer.line), offer_odds_american=price(offer),
                   offer_market_p=_side(fair(offer), bet.side), offer_seen_at=offer.seen_at)
    if close is not None:
        pc = fair(close)
        at = lambda line: _side(p_over_at(pc, float(close.line), float(line), bet.stat, dispersion), bet.side)
        out.update(close_line=float(close.line), close_odds_american=price(close),
                   close_market_p=_side(pc, bet.side), close_seen_at=close.seen_at,
                   line_move=sign * (float(close.line) - bet.line),
                   clv_recorded_p=at(bet.line) - bet.market_p,
                   ev_close_recorded=at(bet.line) * float(american_to_decimal(bet.odds_american)) - 1)
        if offer is not None:
            out.update(clv_p=at(offer.line) - out["offer_market_p"],
                       ev_close_offer=at(offer.line) * float(american_to_decimal(out["offer_odds_american"])) - 1)
    out["missing"] = {(True, True): "offer and close", (True, False): "offer",
                      (False, True): "close"}.get((offer is None, close is None))
    return out


# ------------------------------------------------------------------ data
def _snapshots(con: duckdb.DuckDBPyConnection, bets: pd.DataFrame) -> dict[str, tuple]:
    """bet_id -> (offer, close). Uses the bet's own tip time: the odds provider's start time is
    sometimes missing, which would hide every later snapshot of that game."""
    con.register("_clv_bets", bets[["bet_id", "placed_at", "tip_utc", *KEYS]])
    try:
        s = con.execute(f"""SELECT b.bet_id, b.placed_at, b.tip_utc, l.line, l.over_american, l.under_american, l.seen_at
                            FROM _clv_bets b JOIN prop_lines l USING ({', '.join(KEYS)})
                            WHERE l.is_main_line AND l.over_american IS NOT NULL AND l.under_american IS NOT NULL
                              AND l.seen_at < b.tip_utc ORDER BY l.seen_at""").df()
    finally:
        con.unregister("_clv_bets")
    out = {}
    for bid, g in s.groupby("bet_id"):
        gap = (g["seen_at"] - g["placed_at"]).abs()
        near = g[gap <= timedelta(minutes=config.OFFER_MAX_GAP_MINUTES)]
        offer = near.loc[gap[near.index].idxmin()] if len(near) else None
        after = g[(g["seen_at"] > (g["placed_at"] if offer is None else offer["seen_at"]))
                  & (g["tip_utc"] - g["seen_at"] <= timedelta(minutes=config.CLOSE_MAX_AGE_MINUTES))]
        out[bid] = (offer, after.iloc[-1] if len(after) else None)
    return out


def compute(con: duckdb.DuckDBPyConnection, bets: pd.DataFrame, dispersion: dict | None = None) -> pd.DataFrame:
    """One row of CLV fields per bet (bet_id + COLS). Read-only."""
    if bets.empty:
        return pd.DataFrame(columns=["bet_id", *COLS])
    snaps = _snapshots(con, bets)
    return pd.DataFrame([{"bet_id": b.bet_id, **measure(b, *snaps.get(b.bet_id, (None, None)),
                                                        (dispersion or {}).get(b.stat))}
                         for b in bets.itertuples()])


def store(con: duckdb.DuckDBPyConnection, rows: pd.DataFrame) -> None:
    """Write CLV fields for these bets: details to bet_clv, the headline ones to paper_bets.
    The values paper_bets held before the first store are kept in bet_clv, so nothing is lost."""
    none = lambda v: None if v is None or pd.isna(v) else v
    for r in rows.to_dict("records"):
        con.execute("""INSERT INTO bet_clv (bet_id, orig_close_line, orig_clv_p)
                       SELECT bet_id, close_line, clv_p FROM paper_bets WHERE bet_id = ?
                       ON CONFLICT DO NOTHING""", [r["bet_id"]])
        con.execute(f"UPDATE bet_clv SET {', '.join(f'{c} = ?' for c in COLS)} WHERE bet_id = ?",
                    [none(r[c]) for c in COLS] + [r["bet_id"]])
        con.execute("""UPDATE paper_bets SET close_line = ?, close_odds_american = ?, close_market_p = ?,
                       clv_p = ?, line_move = ? WHERE bet_id = ?""",
                    [none(r[c]) for c in ("close_line", "close_odds_american", "close_market_p", "clv_p",
                                          "line_move")] + [r["bet_id"]])


def recompute(con: duckdb.DuckDBPyConnection, apply: bool = False) -> pd.DataFrame:
    """Re-measure every settled bet and return old vs new. Writes only with apply=True;
    running it again changes nothing. Status, P&L and the bankroll are never touched."""
    bets = con.execute("SELECT * FROM paper_bets WHERE status <> 'open' ORDER BY placed_at, bet_id").df()
    new = compute(con, bets)
    out = bets[["bet_id", "dry_run", "close_line", "clv_p"]].merge(new, on="bet_id", suffixes=("_old", ""))
    diff = lambda a, b: ~((a.astype(float) - b.astype(float)).abs().lt(1e-9) | (a.isna() & b.isna()))
    out["changed"] = diff(out["clv_p_old"], out["clv_p"]) | diff(out["close_line_old"], out["close_line"])
    if apply and len(new):
        con.begin()
        try:
            store(con, new)
            con.commit()
        except Exception:
            con.rollback()
            raise
    return out


# ------------------------------------------------------------------ where the dispersion comes from
def fit_dispersion(con: duckdb.DuckDBPyConnection) -> dict[str, float]:
    """Per-stat dispersion of players' box scores: within player-season, 20+ minutes a game,
    20+ games, seasons before the first bet. The source of config.LINE_DISPERSION."""
    out = {}
    for stat, expr in {"pts": "pts", "reb": "reb", "ast": "ast", "pra": "pts + reb + ast"}.items():
        out[stat] = con.execute(f"""
            WITH s AS (SELECT avg({expr}) m, var_samp({expr}) v, count(*) n FROM player_games
                       WHERE min > 0 AND season_type = 'Regular Season' AND season < '2026-27'
                       GROUP BY player_id, season HAVING avg(min) >= 20 AND count(*) >= 20)
            SELECT sum(n * (v - m)) / sum(n * m * m) FROM s""").fetchone()[0]
    return out


def check_conversion(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Predict DraftKings' no-vig P(over) from FanDuel's when their main lines differ in the same
    near-tip snapshot. 'same_line' is how far the two books sit apart on identical lines."""
    from ..eval.market import MARKET_STAT
    d = con.execute("""
        SELECT a.market, a.line AS l1, b.line AS l2, a.over_american AS o1, a.under_american AS u1,
               b.over_american AS o2, b.under_american AS u2
        FROM prop_lines a JOIN prop_lines b USING (source, event_id, source_player_id, market, seen_at)
        WHERE a.book = 'draftkings' AND b.book = 'fanduel' AND a.is_main_line AND b.is_main_line
          AND a.run_label = 'close' AND a.over_american IS NOT NULL AND a.under_american IS NOT NULL
          AND b.over_american IS NOT NULL AND b.under_american IS NOT NULL""").df()
    d["stat"] = d["market"].map(MARKET_STAT)
    d["p1"] = devig(american_to_prob(d["o1"]), american_to_prob(d["u1"]))
    d["p2"] = devig(american_to_prob(d["o2"]), american_to_prob(d["u2"]))
    rows = []
    for stat, g in d.groupby("stat"):
        same, g = g[g["l1"] == g["l2"]], g[g["l1"] != g["l2"]]
        conv = np.array([p_over_at(r.p2, r.l2, r.l1, stat) for r in g.itertuples()])
        rows.append({"stat": stat, "n": len(g), "same_line": (same["p1"] - same["p2"]).abs().mean(),
                     "unconverted": (g["p1"] - g["p2"]).abs().mean(), "converted": np.abs(conv - g["p1"]).mean()})
    return pd.DataFrame(rows)
