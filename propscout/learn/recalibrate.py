"""Recalibrate P(over) from settled predictions, only when it demonstrably helps.

Inputs: every prediction the agent made on a real logged line (predictions
table) whose game has finished. An isotonic map from model P(over) to the
observed over rate is fit on the older 70% and kept only if it lowers log loss on
the newer 30% with the whole bootstrap interval below zero. The agent applies the
active calibrator in its predict node.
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


def settled_predictions(con: duckdb.DuckDBPyConnection, stat: str) -> pd.DataFrame:
    df = con.execute("""
        WITH p AS (SELECT * FROM predictions WHERE stat = ?
                   QUALIFY row_number() OVER (PARTITION BY game_id, player_id, stat, book ORDER BY seen_at DESC) = 1)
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
    cut = int(len(df) * 0.7)
    old, new = df.iloc[:cut], df.iloc[cut:]
    iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit(old["p_raw"], old["went_over"])
    raw = metrics.binary_logloss(new["p_raw"], new["went_over"])
    cal = metrics.binary_logloss(iso.predict(new["p_raw"]), new["went_over"])
    m, lo, hi = harness.bootstrap_mean(cal - raw, new["game_date"].to_numpy())
    evidence = {"n_fit": len(old), "n_test": len(new), "delta_logloss": m, "ci": [lo, hi]}
    if hi >= 0:
        return {"stat": stat, "decision": "kept uncalibrated", **evidence}
    iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit(df["p_raw"], df["went_over"])
    now = datetime.now(timezone.utc).replace(tzinfo=None)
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
    row = con.execute("""SELECT path FROM model_registry WHERE stat = ? AND model_type = 'calibrator'
                         AND status = 'active' ORDER BY trained_at DESC LIMIT 1""", [stat]).fetchone()
    return joblib.load(registry.model_file(row[0])) if row else None
