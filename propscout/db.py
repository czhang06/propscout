"""DuckDB connection and schema. One local file under data/ (not committed)."""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS games (
    game_id      VARCHAR PRIMARY KEY,
    season       VARCHAR,
    game_date    DATE,          -- local (ET) calendar date
    tip_utc      TIMESTAMP,     -- naive UTC
    home_abbr    VARCHAR,
    away_abbr    VARCHAR,
    game_status  INTEGER,       -- 1 scheduled, 2 live, 3 final
    updated_at   TIMESTAMP
);

CREATE TABLE IF NOT EXISTS player_games (
    game_id VARCHAR, player_id BIGINT,
    season VARCHAR, season_type VARCHAR, game_date DATE,
    player_name VARCHAR, player_key VARCHAR,
    team_id BIGINT, team_abbr VARCHAR, opp_abbr VARCHAR, is_home BOOLEAN,
    min DOUBLE, pts INTEGER, reb INTEGER, ast INTEGER, stl INTEGER, blk INTEGER,
    tov INTEGER, fgm INTEGER, fga INTEGER, fg3m INTEGER, fg3a INTEGER,
    ftm INTEGER, fta INTEGER, oreb INTEGER, dreb INTEGER, pf INTEGER,
    plus_minus DOUBLE,
    PRIMARY KEY (game_id, player_id)
);

CREATE TABLE IF NOT EXISTS team_games (
    game_id VARCHAR, team_id BIGINT,
    season VARCHAR, season_type VARCHAR, game_date DATE,
    team_abbr VARCHAR, opp_abbr VARCHAR, is_home BOOLEAN,
    min DOUBLE, pts INTEGER, fgm INTEGER, fga INTEGER, fg3m INTEGER, fg3a INTEGER,
    ftm INTEGER, fta INTEGER, oreb INTEGER, dreb INTEGER, reb INTEGER,
    ast INTEGER, stl INTEGER, blk INTEGER, tov INTEGER, pf INTEGER,
    poss DOUBLE,  -- FGA - OREB + TOV + 0.44 * FTA
    PRIMARY KEY (game_id, team_id)
);

CREATE TABLE IF NOT EXISTS player_starts (
    game_id VARCHAR, player_id BIGINT,
    starter BOOLEAN, start_position VARCHAR, dnp_comment VARCHAR,
    PRIMARY KEY (game_id, player_id)
);

CREATE TABLE IF NOT EXISTS injury_reports (
    report_url  VARCHAR PRIMARY KEY,
    report_et   TIMESTAMP,   -- report time printed on the PDF (ET, naive)
    report_utc  TIMESTAMP,
    fetched_at  TIMESTAMP,   -- when we downloaded it (UTC)
    n_rows      INTEGER
);

CREATE TABLE IF NOT EXISTS injury_status (
    report_url VARCHAR, report_utc TIMESTAMP,
    game_date DATE, matchup VARCHAR, team_abbr VARCHAR,
    player_name VARCHAR, player_key VARCHAR,
    status VARCHAR, reason VARCHAR
);

-- One row per (book, player, market, line) per snapshot. Open/close are views.
CREATE TABLE IF NOT EXISTS prop_lines (
    source VARCHAR, book VARCHAR, event_id VARCHAR,
    start_utc TIMESTAMP, home_team VARCHAR, away_team VARCHAR,
    home_abbr VARCHAR, away_abbr VARCHAR,
    source_player_id VARCHAR, player_name VARCHAR, player_key VARCHAR,
    market VARCHAR, line DOUBLE, is_main_line BOOLEAN,
    over_american INTEGER, under_american INTEGER,
    over_decimal DOUBLE, under_decimal DOUBLE,
    price_updated_at TIMESTAMP,
    seen_at TIMESTAMP,       -- when we fetched it (UTC)
    run_label VARCHAR,
    PRIMARY KEY (source, book, event_id, source_player_id, market, line, seen_at)
);

CREATE TABLE IF NOT EXISTS api_usage (
    source VARCHAR, ts TIMESTAMP, requests INTEGER, units INTEGER, remaining INTEGER
);

CREATE TABLE IF NOT EXISTS tick_log (
    kind VARCHAR, key VARCHAR, ts TIMESTAMP, PRIMARY KEY (kind, key)
);

-- Role tags: LLM names (cached by input hash), LLM-flagged players, human edits/overrides.
CREATE TABLE IF NOT EXISTS role_labels (
    version VARCHAR, axis VARCHAR, tag_id INTEGER,
    name VARCHAR, description VARCHAR, prop_implications VARCHAR,
    model VARCHAR, input_hash VARCHAR, created_at TIMESTAMP,
    PRIMARY KEY (version, axis, tag_id)
);
CREATE TABLE IF NOT EXISTS role_flags (
    version VARCHAR, axis VARCHAR, player_id BIGINT, player_name VARCHAR,
    current_tag INTEGER, suggested_tag INTEGER, reason VARCHAR, input_hash VARCHAR
);
CREATE TABLE IF NOT EXISTS role_label_edits (
    version VARCHAR, axis VARCHAR, tag_id INTEGER, name VARCHAR, accepted BOOLEAN, edited_at TIMESTAMP,
    PRIMARY KEY (version, axis, tag_id)
);
CREATE TABLE IF NOT EXISTS role_families (
    version VARCHAR, axis VARCHAR, family_id INTEGER, name VARCHAR, tag_ids VARCHAR,
    input_hash VARCHAR, created_at TIMESTAMP, PRIMARY KEY (version, axis, family_id)
);
CREATE TABLE IF NOT EXISTS role_overrides (
    version VARCHAR, axis VARCHAR, player_id BIGINT, player_name VARCHAR, tag_id INTEGER,
    effective_from DATE, note VARCHAR, created_at TIMESTAMP
);

-- Phase 5: models, agent runs, paper bets, bankroll, learning loop.
CREATE TABLE IF NOT EXISTS model_registry (
    version VARCHAR PRIMARY KEY, stat VARCHAR, model_type VARCHAR, config VARCHAR,
    trained_through DATE, trained_at TIMESTAMP, path VARCHAR, status VARCHAR, metrics VARCHAR
);
CREATE TABLE IF NOT EXISTS agent_runs (
    run_id VARCHAR PRIMARY KEY, run_type VARCHAR, slate_date DATE, started_at TIMESTAMP, finished_at TIMESTAMP,
    status VARCHAR, n_games INTEGER, n_lines INTEGER, n_predictions INTEGER, n_bets INTEGER,
    report_path VARCHAR, notes VARCHAR
);
CREATE TABLE IF NOT EXISTS predictions (
    run_id VARCHAR, game_id VARCHAR, player_id BIGINT, player_name VARCHAR, stat VARCHAR, book VARCHAR,
    line DOUBLE, over_american INTEGER, under_american INTEGER, seen_at TIMESTAMP,
    model_version VARCHAR, model_mean DOUBLE, p_over_model DOUBLE, p_over_fair DOUBLE, edge_over DOUBLE,
    PRIMARY KEY (run_id, game_id, player_id, stat, book)
);
ALTER TABLE predictions ADD COLUMN IF NOT EXISTS p_over_raw DOUBLE;  -- before calibration
ALTER TABLE predictions ADD COLUMN IF NOT EXISTS p_over_anchored DOUBLE;  -- market-anchored (shadow)
ALTER TABLE predictions ADD COLUMN IF NOT EXISTS segment VARCHAR;  -- archetype family : stat
ALTER TABLE predictions ADD COLUMN IF NOT EXISTS segment_eligible BOOLEAN;  -- segment earned bets (policy v3)
CREATE TABLE IF NOT EXISTS paper_bets (
    bet_id VARCHAR PRIMARY KEY, run_id VARCHAR, dry_run BOOLEAN, placed_at TIMESTAMP,
    game_id VARCHAR, tip_utc TIMESTAMP, player_id BIGINT, player_name VARCHAR, team_abbr VARCHAR,
    opp_abbr VARCHAR, stat VARCHAR, market VARCHAR, source VARCHAR, book VARCHAR, event_id VARCHAR,
    source_player_id VARCHAR, line DOUBLE, side VARCHAR, odds_american INTEGER, odds_decimal DOUBLE,
    model_mean DOUBLE, model_p DOUBLE, market_p DOUBLE, edge DOUBLE, ev DOUBLE, kelly_f DOUBLE, stake DOUBLE,
    model_version VARCHAR, policy_version VARCHAR, factors VARCHAR, explanation VARCHAR,
    status VARCHAR, actual DOUBLE, pnl DOUBLE, settled_at TIMESTAMP,
    close_line DOUBLE, close_odds_american INTEGER, close_market_p DOUBLE, clv_p DOUBLE, line_move DOUBLE
);
-- How each settled bet compares with the price on offer and the closing price (agent/clv.py).
-- orig_* = what paper_bets held before clv.store first recomputed it.
CREATE TABLE IF NOT EXISTS bet_clv (
    bet_id VARCHAR PRIMARY KEY, orig_close_line DOUBLE, orig_clv_p DOUBLE,
    offer_line DOUBLE, offer_odds_american INTEGER, offer_market_p DOUBLE, offer_seen_at TIMESTAMP,
    close_line DOUBLE, close_odds_american INTEGER, close_market_p DOUBLE, close_seen_at TIMESTAMP,
    clv_p DOUBLE, clv_recorded_p DOUBLE, ev_close_offer DOUBLE, ev_close_recorded DOUBLE,
    line_move DOUBLE, missing VARCHAR
);
CREATE TABLE IF NOT EXISTS bankroll_ledger (
    ts TIMESTAMP, event VARCHAR, bet_id VARCHAR, amount DOUBLE, balance DOUBLE, note VARCHAR
);
CREATE TABLE IF NOT EXISTS changelog (
    ts TIMESTAMP, kind VARCHAR, subject VARCHAR, detail VARCHAR, evidence VARCHAR
);
CREATE TABLE IF NOT EXISTS hypotheses (
    created_at TIMESTAMP, source VARCHAR, hypothesis VARCHAR, evidence VARCHAR, status VARCHAR,
    tested_at TIMESTAMP, result VARCHAR
);

-- Weekly monitoring (monitor/): one row per week x stat x model x metric. Rescoring a week replaces its rows.
CREATE TABLE IF NOT EXISTS monitor_metrics (
    week_start DATE, stat VARCHAR, model_version VARCHAR,
    source VARCHAR,          -- 'live' or 'backfill'
    metric VARCHAR,          -- nll, mae, coverage80, ece_over, logloss_over
    value DOUBLE, n INTEGER, computed_at TIMESTAMP,
    PRIMARY KEY (week_start, stat, model_version, source, metric)
);

CREATE OR REPLACE VIEW team_game_pace AS
SELECT t.*, o.poss AS opp_poss,
       48.0 * ((t.poss + o.poss) / 2.0) / (t.min / 5.0) AS pace
FROM team_games t
JOIN team_games o ON o.game_id = t.game_id AND o.team_id <> t.team_id;

-- Main-line prices only. Opening = first snapshot; closing = last snapshot before tip.
CREATE OR REPLACE VIEW prop_open AS
SELECT * FROM prop_lines WHERE is_main_line
QUALIFY row_number() OVER (PARTITION BY source, book, event_id, source_player_id, market
                           ORDER BY seen_at) = 1;

CREATE OR REPLACE VIEW prop_close AS
SELECT * FROM prop_lines WHERE is_main_line AND seen_at < start_utc
QUALIFY row_number() OVER (PARTITION BY source, book, event_id, source_player_id, market
                           ORDER BY seen_at DESC) = 1;
"""


def connect(path: Path | str | None = None, retry_seconds: float = 0) -> duckdb.DuckDBPyConnection:
    """Open the database. retry_seconds > 0 waits out another process's write lock
    (the scheduled tick holds it for a few seconds every 10 minutes)."""
    import time
    path = Path(path) if path else config.DB_PATH
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + retry_seconds
    while True:
        try:
            con = duckdb.connect(str(path))
            break
        except duckdb.IOException:
            if time.monotonic() >= deadline:
                raise
            time.sleep(3)
    con.execute("SET TimeZone = 'UTC'")
    con.execute(SCHEMA)
    return con


def _register(con: duckdb.DuckDBPyConnection, name: str, df: pd.DataFrame) -> None:
    """register() fails if an earlier query's result was only partly fetched (DuckDB 2);
    finish it and retry."""
    try:
        con.register(name, df)
    except duckdb.Error as e:
        if "unfinished result" not in str(e):
            raise
        con.execute("SELECT 1").fetchall()
        con.register(name, df)


def upsert(con: duckdb.DuckDBPyConnection, table: str, df: pd.DataFrame) -> int:
    """INSERT OR REPLACE a DataFrame into a table with a primary key."""
    if df.empty:
        return 0
    cols = ", ".join(df.columns)
    _register(con, "_upsert_df", df)
    try:
        con.execute(f"INSERT OR REPLACE INTO {table} ({cols}) SELECT {cols} FROM _upsert_df")
    finally:
        con.unregister("_upsert_df")
    return len(df)


def insert(con: duckdb.DuckDBPyConnection, table: str, df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    cols = ", ".join(df.columns)
    _register(con, "_insert_df", df)
    try:
        con.execute(f"INSERT INTO {table} ({cols}) SELECT {cols} FROM _insert_df")
    finally:
        con.unregister("_insert_df")
    return len(df)
