"""The row frame every feature module works on, plus leakage-safe rolling helpers.

One row per (player, game). In batch mode the rows are every appearance in the
box scores. In as-of mode (as_of=D) the history is truncated to games before D
and the rows for D are *expected* players for D's scheduled games, with no stats.

The leakage rule is enforced by construction: every per-player statistic is
computed on values shifted by one appearance (so a row never sees its own game),
and every per-team / per-opponent statistic is joined strictly before the game
date. tests/test_leakage.py checks this by rebuilding features as of past dates.
"""
from __future__ import annotations

from datetime import date

import duckdb
import numpy as np
import pandas as pd
from pandas.api.indexers import BaseIndexer

BOX_STATS = ["min", "pts", "reb", "ast", "stl", "blk", "fg3m", "fg3a", "fga", "fta", "tov", "oreb", "dreb"]
TARGETS = ["pts", "reb", "ast", "stl", "blk", "fg3m", "pra"]
KEYS = ["game_id", "player_id", "player_name", "player_key", "season", "season_type", "game_date",
        "tip_utc", "team_abbr", "opp_abbr", "is_home"]
_SEASON_TYPE = {"002": "Regular Season", "004": "Playoffs", "005": "PlayIn"}


def load_history(con: duckdb.DuckDBPyConnection, before: date | None = None) -> pd.DataFrame:
    cols = ", ".join(f"pg.{c}" for c in BOX_STATS)
    return con.execute(f"""
        SELECT pg.game_id, pg.player_id, pg.player_name, pg.player_key, pg.season, pg.season_type,
               pg.game_date, g.tip_utc, pg.team_abbr, pg.opp_abbr, pg.is_home, {cols},
               pg.pf, pg.fgm, pg.ftm, ps.starter, tg.min AS tm_min, tg.fga AS tm_fga, tg.fta AS tm_fta, tg.tov AS tm_tov
        FROM player_games pg
        JOIN games g USING (game_id)
        LEFT JOIN player_starts ps USING (game_id, player_id)
        LEFT JOIN team_games tg ON tg.game_id = pg.game_id AND tg.team_abbr = pg.team_abbr
        WHERE ?::DATE IS NULL OR pg.game_date < ?::DATE
    """, [before, before]).df()


def upcoming_targets(con: duckdb.DuckDBPyConnection, d: date, recent_days: int = 21) -> pd.DataFrame:
    """Expected players for games scheduled on d: anyone whose latest appearance
    before d was for that team within the last `recent_days` days."""
    df = con.execute("""
        WITH g AS (SELECT * FROM games WHERE game_date = ?::DATE),
        tm AS (
            SELECT game_id, season, tip_utc, home_abbr AS team_abbr, away_abbr AS opp_abbr, TRUE AS is_home FROM g
            UNION ALL
            SELECT game_id, season, tip_utc, away_abbr, home_abbr, FALSE FROM g),
        last_app AS (
            SELECT player_id, arg_max(team_abbr, game_date) AS team_abbr, max(game_date) AS last_date,
                   arg_max(player_name, game_date) AS player_name, arg_max(player_key, game_date) AS player_key
            FROM player_games WHERE game_date < ?::DATE GROUP BY player_id)
        SELECT tm.game_id, la.player_id, la.player_name, la.player_key, tm.season, tm.tip_utc,
               tm.team_abbr, tm.opp_abbr, tm.is_home
        FROM tm JOIN last_app la USING (team_abbr)
        WHERE la.last_date >= ?::DATE - INTERVAL (?) DAY
    """, [d, d, d, recent_days]).df()
    df["game_date"] = pd.Timestamp(d)
    df["season_type"] = df["game_id"].str[:3].map(_SEASON_TYPE)
    return df


def combined(con: duckdb.DuckDBPyConnection, as_of: date | None = None) -> pd.DataFrame:
    if as_of is None:
        df = load_history(con)
        df["is_target"] = True
    else:
        hist = load_history(con, before=as_of)
        hist["is_target"] = False
        df = pd.concat([hist, upcoming_targets(con, as_of)], ignore_index=True)
        df["is_target"] = df["is_target"].fillna(True).astype(bool)
    df["game_date"] = pd.to_datetime(df["game_date"])
    df["pra"] = df["pts"] + df["reb"] + df["ast"]
    num = df["fga"] + 0.44 * df["fta"] + df["tov"]
    tm_num = df["tm_fga"] + 0.44 * df["tm_fta"] + df["tm_tov"]
    with np.errstate(divide="ignore", invalid="ignore"):
        df["usg_share"] = np.where(df["min"] > 0, num * (df["tm_min"] / 5) / (df["min"] * tm_num), np.nan)
    df["usg_num"] = num
    df["usg_min"] = df["usg_share"] * df["min"]
    df["starter_f"] = df["starter"].astype(float)
    df = df.sort_values(["player_id", "game_date"]).reset_index(drop=True)
    return df


# ---------------------------------------------------------------- rolling helpers
# All take values that are ALREADY shifted (see shift()), so row i only sees rows < i.

def shift(df: pd.DataFrame, cols: list[str], by: str | list = "player_id") -> pd.DataFrame:
    return df.groupby(by, sort=False)[cols].shift(1)


class _Windows(BaseIndexer):
    """Rolling windows given as ready-made start and end positions."""

    def get_window_bounds(self, num_values=0, min_periods=None, center=None, closed=None, step=None):
        return self.start, self.end


def roll(shifted: pd.DataFrame, keys: pd.Series, window: int, how: str = "mean") -> pd.DataFrame:
    """Same numbers as shifted.groupby(keys).rolling(window), which works out every group's windows
    again for each column. Here they are worked out once and never reach into another group."""
    codes = pd.factorize(keys.values)[0]
    order = np.argsort(codes, kind="stable")  # a no-op for frames already sorted by key
    x, codes = shifted.iloc[order], codes[order]
    i = np.arange(len(codes), dtype=np.int64)
    group_start = np.searchsorted(codes, codes)
    windows = _Windows(start=np.maximum(i - window + 1, group_start), end=i + 1)
    return getattr(x.rolling(windows, min_periods=1), how)().reindex(shifted.index)


def ewm(shifted: pd.DataFrame, keys: pd.Series, halflife: float, how: str = "mean") -> pd.DataFrame:
    r = getattr(shifted.groupby(keys.values, sort=False).ewm(halflife=halflife, min_periods=1), how)()
    return r.reset_index(level=0, drop=True).reindex(shifted.index)


def expanding_mean(shifted: pd.DataFrame, keys: list[pd.Series]) -> pd.DataFrame:
    cs = shifted.groupby(keys, sort=False).cumsum()
    n = shifted.notna().astype(int).groupby(keys, sort=False).cumsum()
    return cs / n.where(n > 0)


def safe_div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((b != 0) & pd.notna(b), a / b, np.nan)
