"""Settled lines: every prop the agent priced at pick time, with what happened.

This is the dataset the market-anchored layer learns from. One row per
(game, player, stat, book), taken from the latest real pick run before tip-off.

Pick-time only: model and market numbers come from each run's saved
predictions.parquet (exactly what the agent saw), the open line from the first
logged snapshot, and nothing else. The box-score columns that happen to sit in
that parquet are dropped; the outcome is joined from player_games afterwards.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .. import config
from ..eval.market import american_to_prob, devig

log = logging.getLogger(__name__)

STATS = ("pts", "reb", "ast", "pra")
# Box-score columns that may be present in a run's parquet; never read as inputs.
OUTCOME_COLS = ("pts", "reb", "ast", "stl", "blk", "fg3m", "pra", "min", "fga", "fg3a", "fta", "tov", "game_status")
# Context the anchored layer may use (all known at pick time), in "over" direction.
CONTEXT = ("line_move", "book_gap", "line_vs_recent", "min_trend", "tm_out_min", "b2b")
FAMILY_UNKNOWN = "unknown"


def _pick_runs(data_dir: Path) -> pd.DataFrame:
    parts = []
    for f in sorted((data_dir / "agent").glob("*-pick-*/predictions.parquet")):
        df = pd.read_parquet(f)
        if df.empty or "p_over_model" not in df:
            continue
        df = df.drop(columns=[c for c in OUTCOME_COLS if c in df.columns])
        parts.append(df.assign(run_id=f.parent.name))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _families(con: duckdb.DuckDBPyConnection) -> dict[int, str]:
    try:
        rows = con.execute("""SELECT name, tag_ids FROM role_families WHERE axis = 'archetype'
                              QUALIFY dense_rank() OVER (ORDER BY created_at DESC) = 1""").fetchall()
    except duckdb.Error:
        return {}
    return {int(t): name for name, tags in rows for t in (json.loads(tags) if isinstance(tags, str) else tags)}


def _open_lines(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    df = con.execute("""SELECT source, book, event_id, source_player_id, market, line AS open_line,
                               over_american AS open_over, under_american AS open_under FROM prop_open""").df()
    po, pu = american_to_prob(df["open_over"]), american_to_prob(df["open_under"])
    df["open_p_over_fair"] = devig(po, pu)
    return df.drop(columns=["open_over", "open_under"])


def _outcomes(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.execute("""SELECT pg.game_id, pg.player_id, pg.pts, pg.reb, pg.ast, pg.pts + pg.reb + pg.ast AS pra
                          FROM player_games pg JOIN games g USING (game_id) WHERE g.game_status = 3""").df()


def add_context(df: pd.DataFrame, families: dict[int, str]) -> pd.DataFrame:
    """Pick-time context columns. Works on a run's predictions frame (live) or on history."""
    df = df.copy()
    recent = np.select([df["stat"] == s for s in STATS], [df.get(f"{s}_ewm4", np.nan) for s in STATS], np.nan)
    df["line_vs_recent"] = df["line"] - recent
    df["min_trend"] = df.get("min_l3", np.nan) - df.get("min_szn", np.nan)
    df["tm_out_min"] = df.get("tm_out_min", 0.0)
    df["b2b"] = df.get("b2b", 0.0)
    if "open_line" in df:
        df["line_move"] = df["line"] - df["open_line"]
    else:
        df["line_move"] = 0.0
    key = ["game_id", "player_id", "stat"]
    df["book_gap"] = df["line"] - df.groupby(key)["line"].transform("mean")
    arch = df["tag_archetype"] if "tag_archetype" in df else pd.Series(-1, index=df.index)
    df["family"] = arch.fillna(-1).astype(int).map(families).fillna(FAMILY_UNKNOWN)
    df["segment"] = df["family"] + ":" + df["stat"]
    for c in CONTEXT:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float).fillna(0.0)
    return df


def build(con: duckdb.DuckDBPyConnection, data_dir: Path | None = None) -> pd.DataFrame:
    """All settled props priced in real pick runs, with pick-time context and the outcome."""
    data_dir = Path(data_dir or config.DATA_DIR)
    df = _pick_runs(data_dir)
    if df.empty:
        return df
    df = df[df["stat"].isin(STATS) & df["p_over_model"].notna() & df["p_over_fair"].notna()]
    df = df[pd.to_datetime(df["seen_at"]) < pd.to_datetime(df["tip_utc"])]
    key = ["game_id", "player_id", "stat", "book"]
    df = df.sort_values("seen_at").drop_duplicates(key, keep="last")
    opens = _open_lines(con)
    df = df.merge(opens, on=["source", "book", "event_id", "source_player_id", "market"], how="left")
    df = add_context(df, _families(con))
    out = _outcomes(con)
    df = df.merge(out, on=["game_id", "player_id"], how="inner")
    df["actual"] = np.select([df["stat"] == s for s in STATS], [df[s] for s in STATS], np.nan)
    df = df[df["actual"].notna() & (df["actual"] != df["line"])].copy()
    df["went_over"] = (df["actual"] > df["line"]).astype(float)
    df["game_date"] = pd.to_datetime(df["game_date"])
    keep = ["run_id", "game_id", "game_date", "tip_utc", "seen_at", "player_id", "player_name", "team_abbr",
            "opp_abbr", "stat", "book", "line", "over_american", "under_american", "p_over_model", "p_over_raw",
            "p_over_fair", "open_line", "open_p_over_fair", "family", "segment", *CONTEXT, "min_ewm4",
            "own_status_code", "report_ok", "overround", "actual", "went_over"]
    return df[[c for c in keep if c in df.columns]].sort_values(["game_date", "game_id"]).reset_index(drop=True)
