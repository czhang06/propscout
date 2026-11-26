"""Baseline B, the market: no-vig probabilities from logged prop prices.

Logged lines (prop_open / prop_close views) are matched to nba_api games by team
codes and start time, and to players by name key; the outcome comes from the box
score once the game is final. A player who did not play is a void (no outcome).
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

MARKET_STAT = {
    "player_points": "pts",
    "player_rebounds": "reb",
    "player_assists": "ast",
    "player_points_+_rebounds_+_assists": "pra",
    "player_threes": "fg3m",
    "player_steals": "stl",
    "player_blocks": "blk",
}
# Odds-provider team codes that differ from nba_api tricodes.
ABBR_ALIASES = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "PHO": "PHX", "UTAH": "UTA",
                "WSH": "WAS", "BRK": "BKN", "CHO": "CHA", "NOR": "NOP"}


def american_to_prob(odds) -> np.ndarray:
    a = np.asarray(odds, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):  # np.where evaluates both branches
        return np.where(a < 0, -a / (-a + 100.0), 100.0 / (a + 100.0))


def american_to_decimal(odds) -> np.ndarray:
    a = np.asarray(odds, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(a < 0, 1 + 100.0 / -a, 1 + a / 100.0)


def devig(p_over_raw, p_under_raw, method: str = "multiplicative") -> np.ndarray:
    """Fair P(over) from the two raw implied probabilities (which sum to > 1)."""
    po = np.asarray(p_over_raw, dtype=float)
    pu = np.asarray(p_under_raw, dtype=float)
    if method == "multiplicative":
        return po / (po + pu)
    if method == "power":  # solve po^k + pu^k = 1 for k (k > 1 when there is vig)
        lo, hi = np.full_like(po, 0.5), np.full_like(po, 5.0)
        for _ in range(60):
            k = (lo + hi) / 2
            s = po ** k + pu ** k
            lo = np.where(s > 1, k, lo)
            hi = np.where(s > 1, hi, k)
        return po ** ((lo + hi) / 2)
    raise ValueError(method)


def latest_lines(con: duckdb.DuckDBPyConnection, before_utc, game_ids: list[str] | None = None) -> pd.DataFrame:
    """The most recent two-sided main line per (book, player, market) seen at or before
    before_utc (naive UTC) and before tip-off, matched to game and player. What a bet
    placed at before_utc could actually have been placed at."""
    lines = con.execute("""
        SELECT * FROM prop_lines
        WHERE is_main_line AND seen_at <= ? AND seen_at < start_utc
          AND over_american IS NOT NULL AND under_american IS NOT NULL
        QUALIFY row_number() OVER (PARTITION BY source, book, event_id, source_player_id, market
                                   ORDER BY seen_at DESC) = 1""", [before_utc]).df()
    df = _match(con, lines)
    if game_ids is not None and not df.empty:
        df = df[df["game_id"].isin(game_ids)]
    return df


def _match(con: duckdb.DuckDBPyConnection, lines: pd.DataFrame) -> pd.DataFrame:
    """Attach game_id / player_id and no-vig probabilities to raw line rows."""
    if lines.empty:
        return lines
    lines = lines.copy()
    lines["stat"] = lines["market"].map(MARKET_STAT)
    lines = lines[lines["stat"].notna()].copy()
    for c in ("home_abbr", "away_abbr"):
        lines[c] = lines[c].replace(ABBR_ALIASES)
    con.register("_lines", lines)
    try:
        df = con.execute("""
            WITH g AS (SELECT game_id, tip_utc, home_abbr, away_abbr, game_status FROM games),
            p AS (SELECT player_key, arg_max(player_id, game_date) AS player_id FROM player_games GROUP BY 1)
            SELECT l.*, g.game_id, g.tip_utc, g.game_status, p.player_id
            FROM _lines l
            JOIN g ON g.home_abbr = l.home_abbr AND g.away_abbr = l.away_abbr
                  AND abs(date_diff('minute', g.tip_utc, l.start_utc)) <= 360
            LEFT JOIN p ON p.player_key = l.player_key
        """).df()
    finally:
        con.unregister("_lines")
    po, pu = american_to_prob(df["over_american"]), american_to_prob(df["under_american"])
    df["p_over_raw"], df["p_under_raw"] = po, pu
    df["overround"] = po + pu - 1
    df["p_over_fair"] = devig(po, pu)
    df["p_over_fair_power"] = devig(po, pu, "power")
    return df


def lined_rows(con: duckdb.DuckDBPyConnection, which: str = "close") -> pd.DataFrame:
    """One row per (book, player, market) main line, matched to game, player and outcome."""
    view = {"close": "prop_close", "open": "prop_open"}[which]
    lines = con.execute(f"SELECT * FROM {view} WHERE over_american IS NOT NULL AND under_american IS NOT NULL").df()
    df = _match(con, lines)
    if df.empty:
        return df
    return _attach_outcomes(con, df)


def _attach_outcomes(con: duckdb.DuckDBPyConnection, df: pd.DataFrame) -> pd.DataFrame:
    """Outcomes from the box score (final games only); no row = did not play = void."""
    out = con.execute("""
        SELECT game_id, player_id, pts, reb, ast, stl, blk, fg3m, pts + reb + ast AS pra
        FROM player_games WHERE game_id IN (SELECT game_id FROM games WHERE game_status = 3)
    """).df()
    df = df.merge(out, on=["game_id", "player_id"], how="left", suffixes=("", "_y"))
    df["actual"] = [r[s] if pd.notna(s) else np.nan for r, s in zip(df.to_dict("records"), df["stat"])]
    df["settled"] = df["game_status"].eq(3) & df["actual"].notna()
    df["went_over"] = np.where(df["settled"], (df["actual"] > df["line"]).astype(float), np.nan)
    df.loc[df["settled"] & (df["actual"] == df["line"]), "went_over"] = np.nan  # push
    return df
