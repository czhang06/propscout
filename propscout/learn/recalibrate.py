"""Recalibrate P(over) from settled predictions, only when it demonstrably helps.

Inputs: the last prediction a scheduled run made for each prop on a real logged line
(predictions table), one row per prop, once its game has finished. An isotonic map from
model P(over) to the observed over rate is fit on the older 70% of game dates and kept only
if it lowers log loss on the newer 30% with the whole bootstrap interval below zero. If it
doesn't, an older active calibrator is retired too: it no longer has evidence behind it.
The agent applies the active calibrator in its predict node.
"""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from ..eval import harness, metrics
from . import registry

log = logging.getLogger(__name__)
MIN_ROWS = 400
MIN_TEST_DATES = 10  # the interval resamples dates; in simulation a "95%" one covered only 79% with 4 dates


def settled_predictions(con: duckdb.DuckDBPyConnection, stat: str) -> pd.DataFrame:
    df = con.execute("""
        WITH p AS (SELECT predictions.* FROM predictions JOIN agent_runs USING (run_id)
                   WHERE stat = ? AND run_type = 'pick'
                   QUALIFY row_number() OVER (PARTITION BY game_id, player_id ORDER BY seen_at DESC, book) = 1)
        SELECT p.*, g.game_date, pg.pts, pg.reb, pg.ast, pg.pts + pg.reb + pg.ast AS pra
        FROM p JOIN games g USING (game_id)
        JOIN player_games pg ON pg.game_id = p.game_id AND pg.player_id = p.player_id
        WHERE g.game_status = 3""", [stat]).df()
    if df.empty:
        return df
    df["p_raw"] = df["p_over_raw"].fillna(df["p_over_model"])  # fit on uncalibrated output
    df["went_over"] = (df[stat] > df["line"]).astype(float)
    return df[df[stat] != df["line"]].sort_values("game_date")


def fit(con: duckdb.DuckDBPyConnection, stat: str, min_rows: int = MIN_ROWS) -> dict:
    df = settled_predictions(con, stat)
    if len(df) < min_rows:
        return {"stat": stat, "decision": "skipped", "reason": f"{len(df)} settled predictions (< {min_rows})"}
    dates = sorted(df["game_date"].unique())
    first_test = dates[int(len(dates) * 0.7)]
    old, new = df[df["game_date"] < first_test], df[df["game_date"] >= first_test]
    if new["game_date"].nunique() < MIN_TEST_DATES:
        return {"stat": stat, "decision": "skipped",
                "reason": f"{new['game_date'].nunique()} game dates to test on (< {MIN_TEST_DATES})"}
    iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit(old["p_raw"], old["went_over"])
    raw = metrics.binary_logloss(new["p_raw"], new["went_over"])
    cal = metrics.binary_logloss(iso.predict(new["p_raw"]), new["went_over"])
    m, lo, hi = harness.bootstrap_mean(cal - raw, new["game_date"].to_numpy())
    evidence = {"n_fit": len(old), "n_test": len(new), "n_test_dates": int(new["game_date"].nunique()),
                "delta_logloss": m, "ci": [lo, hi]}
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    if hi >= 0:
        retired = con.execute("UPDATE model_registry SET status = 'retired' WHERE stat = ? AND model_type = 'calibrator' "
                              "AND status = 'active' RETURNING version", [stat]).fetchall()
        for (version,) in retired:
            con.execute("INSERT INTO changelog VALUES (?, 'calibrator', ?, ?, ?)",
                        [now, version, "retired: calibration no longer beats the raw model", json.dumps(evidence)])
        return {"stat": stat, "decision": "kept uncalibrated", **evidence}
    iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit(df["p_raw"], df["went_over"])
    version = f"{stat}-calibrator-{now:%Y%m%d%H%M%S}-{uuid.uuid4().hex[:4]}"
    path = registry.MODEL_DIR / f"{version}.joblib"
    joblib.dump(iso, path)
    con.execute("UPDATE model_registry SET status = 'retired' WHERE stat = ? AND model_type = 'calibrator' "
                "AND status = 'active'", [stat])
    con.execute("INSERT INTO model_registry VALUES (?, ?, 'calibrator', '{}', ?, ?, ?, 'active', ?)",
                [version, stat, df["game_date"].max(), now, path.name, json.dumps(evidence)])
    con.execute("INSERT INTO changelog VALUES (?, 'calibrator', ?, ?, ?)",
                [now, version, f"isotonic calibration on {len(df)} settled predictions", json.dumps(evidence)])
    return {"stat": stat, "decision": "activated", "version": version, **evidence}


def active(con: duckdb.DuckDBPyConnection, stat: str):
    """The active calibrator, or None. One accepted on fewer than MIN_TEST_DATES dates isn't applied
    (the rule was added on 2026-12-27; those activated before it had four)."""
    row = con.execute("""SELECT path, metrics FROM model_registry WHERE stat = ? AND model_type = 'calibrator'
                         AND status = 'active' ORDER BY trained_at DESC LIMIT 1""", [stat]).fetchone()
    if row is None or json.loads(row[1] or "{}").get("n_test_dates", 0) < MIN_TEST_DATES:
        return None
    return joblib.load(registry.model_file(row[0]))
