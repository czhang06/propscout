"""Comparable players: nearest neighbours in the role-profile space.

Leakage: a player's comparables for season S come from full-season profiles of
season S-1, which are complete before S starts. The model feature then looks
only at the comparables' games against tonight's opponent *before* tonight
("players like him have gone +1.8 pts/36 against this defence").

The same neighbours (plus a current-season set for display) are saved to
player_comparables for the dashboard.
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .. import base
from .cluster import AXES

K = 10
MIN_MINUTES = 500
LOOKBACK_DAYS = 730
SHRINK_GAMES = 3.0
FEATURES = [c for a in ("scoring", "playmaking", "rebounding") for c in AXES[a]]
STATS = ["pts", "reb", "ast", "fg3a"]


def _season_profiles(con: duckdb.DuckDBPyConnection, season: str, min_minutes: float = MIN_MINUTES) -> pd.DataFrame:
    from .llm_label import season_profiles
    return season_profiles(con, season, min_minutes=min_minutes)


def neighbours(prof: pd.DataFrame, k: int = K) -> pd.DataFrame:
    p = prof.dropna(subset=FEATURES)
    if len(p) <= k:
        return pd.DataFrame(columns=["player_id", "comp_id", "rank", "dist"])
    Z = StandardScaler().fit_transform(p[FEATURES].to_numpy())
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Z)
    dist, idx = nn.kneighbors(Z)
    ids = p["player_id"].to_numpy()
    rows = []
    for i in range(len(p)):
        r = 0
        for d, j in zip(dist[i], idx[i]):
            if j == i:
                continue
            r += 1
            rows.append((ids[i], ids[j], r, float(d)))
            if r == k:
                break
    return pd.DataFrame(rows, columns=["player_id", "comp_id", "rank", "dist"])


def build_table(con: duckdb.DuckDBPyConnection, seasons: list[str]) -> pd.DataFrame:
    """Neighbours used for season S, computed from season S-1 (basis_season)."""
    parts = []
    seasons = sorted(seasons)
    for prev, cur in zip(seasons, seasons[1:]):
        nb = neighbours(_season_profiles(con, prev))
        nb["season"], nb["basis_season"] = cur, prev
        parts.append(nb)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def save_table(con: duckdb.DuckDBPyConnection, model_table: pd.DataFrame, current_season: str) -> int:
    """Persist neighbours for the dashboard: the per-season sets the model used, plus a
    display-only set from the current season so far (never used as a feature)."""
    disp = neighbours(_season_profiles(con, current_season, min_minutes=150))
    disp["season"], disp["basis_season"] = "current", current_season
    allnb = pd.concat([model_table, disp], ignore_index=True)
    con.register("_nb", allnb[["season", "basis_season", "player_id", "comp_id", "rank", "dist"]])
    try:
        con.execute("CREATE OR REPLACE TABLE player_comparables AS SELECT * FROM _nb")
    finally:
        con.unregister("_nb")
    return len(allnb)


def opp_features(con: duckdb.DuckDBPyConnection, df: pd.DataFrame, table: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """For each row: similarity-weighted, shrunk mean residual (per 36) of the player's
    comparables in their games against the same opponent before this game date."""
    cols = [f"comp_opp_{s}_r36" for s in STATS] + ["comp_opp_games"]
    out = pd.DataFrame(np.nan, index=df.index, columns=cols)
    if table.empty:
        return out, cols
    res = pd.DataFrame({"comp_id": df["player_id"], "opp_abbr": df["opp_abbr"], "game_date": df["game_date"],
                        "min": df["min"]})
    for s in STATS:
        res[f"r_{s}"] = base.safe_div(df[s] * 36, df["min"]) - df[f"{s}_p36"]
    res = res[(res["min"] >= 5) & res["r_pts"].notna()]
    rows = pd.DataFrame({"row_id": df.index, "player_id": df["player_id"], "season": df["season"],
                         "opp_abbr": df["opp_abbr"], "game_date": df["game_date"]})
    con.register("_cmp_rows", rows)
    con.register("_cmp_res", res)
    con.register("_cmp_nb", table[["season", "player_id", "comp_id", "dist"]])
    try:
        agg = ", ".join(
            f"sum(r.r_{s} * r.min * w.w) / (sum(r.min * w.w) + 36 * {SHRINK_GAMES}) AS comp_opp_{s}_r36" for s in STATS)
        got = con.execute(f"""
            WITH w AS (SELECT season, player_id, comp_id, 1.0 / (1.0 + dist) AS w FROM _cmp_nb)
            SELECT t.row_id, {agg}, count(*) AS comp_opp_games
            FROM _cmp_rows t
            JOIN w ON w.season = t.season AND w.player_id = t.player_id
            JOIN _cmp_res r ON r.comp_id = w.comp_id AND r.opp_abbr = t.opp_abbr
                 AND r.game_date < t.game_date AND r.game_date >= t.game_date - INTERVAL {LOOKBACK_DAYS} DAY
            GROUP BY t.row_id
        """).df().set_index("row_id")
    finally:
        for v in ("_cmp_rows", "_cmp_res", "_cmp_nb"):
            con.unregister(v)
    out.loc[got.index, cols] = got[cols].to_numpy()
    has_comps = df["player_id"].astype(str) + "|" + df["season"]
    known = set(table["player_id"].astype(str) + "|" + table["season"])
    out.loc[has_comps.isin(known) & out["comp_opp_games"].isna(), "comp_opp_games"] = 0
    return out, cols
