"""Tables, the status file and the log line. monitor_metrics itself is declared in db.py."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from .. import config, db
from . import rules

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS monitor_drift (
    week_start DATE, source VARCHAR, feature VARCHAR, psi DOUBLE, n INTEGER, n_ref INTEGER,
    computed_at TIMESTAMP, PRIMARY KEY (week_start, source, feature));
CREATE TABLE IF NOT EXISTS monitor_alerts (
    week_start DATE, source VARCHAR, stat VARCHAR, rule VARCHAR, feature VARCHAR,
    value DOUBLE, threshold DOUBLE, n INTEGER, message VARCHAR, computed_at TIMESTAMP,
    PRIMARY KEY (week_start, source, stat, rule, feature));
"""
STATUS_FILE = "monitor_status.json"


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def save(con: duckdb.DuckDBPyConnection, source: str, metrics: pd.DataFrame, drift: pd.DataFrame,
         t: rules.Thresholds = rules.THRESHOLDS) -> pd.DataFrame:
    """Store the weeks present in `metrics` and return their alerts. Those weeks are replaced as a
    whole in one transaction, so a rerun never duplicates or mixes rows; other weeks are untouched."""
    con.execute(SCHEMA)
    if metrics.empty:
        return pd.DataFrame(columns=rules.ALERT_COLS)
    now = _now()
    weeks = sorted(pd.to_datetime(metrics["week_start"]).dt.date.unique())
    marks = ",".join("?" * len(weeks))
    con.execute("BEGIN")
    try:
        for table in ("monitor_metrics", "monitor_drift", "monitor_alerts"):
            con.execute(f"DELETE FROM {table} WHERE source = ? AND week_start IN ({marks})", [source, *weeks])
        db.insert(con, "monitor_metrics", metrics.assign(source=source, computed_at=now))
        db.insert(con, "monitor_drift", drift.assign(source=source, computed_at=now))
        hist = con.execute("SELECT * FROM monitor_metrics WHERE source = ?", [source]).df()
        dr = con.execute("SELECT * FROM monitor_drift WHERE source = ?", [source]).df()
        alerts = rules.evaluate(hist, dr, t)
        alerts = alerts[alerts["week_start"].dt.date.isin(weeks)].reset_index(drop=True)
        db.insert(con, "monitor_alerts", alerts.assign(computed_at=now))
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return alerts


def write_status(con: duckdb.DuckDBPyConnection, data_dir: Path | None = None, error: str | None = None,
                 **extra) -> dict:
    """data/monitor_status.json: the newest live week and its alerts. status is ok, alert, no_data
    or error."""
    status: dict = {"checked_at": _now().isoformat(timespec="seconds"), "week_start": None, "alerts": [], **extra}
    if error:
        status.update(status="error", error=error)
    else:
        con.execute(SCHEMA)
        wk = con.execute("SELECT max(week_start) FROM monitor_metrics WHERE source = 'live'").fetchone()[0]
        status["status"] = "no_data"
        if wk:
            a = con.execute("""SELECT stat, rule, feature, value, threshold, n, message FROM monitor_alerts
                               WHERE source = 'live' AND week_start = ? ORDER BY rule, stat, feature""", [wk]).df()
            status.update(week_start=str(wk), alerts=a.to_dict("records"), status="alert" if len(a) else "ok")
    path = Path(data_dir or config.DATA_DIR) / STATUS_FILE
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)
    return status


def log_alerts(alerts: pd.DataFrame) -> None:
    for a in alerts.itertuples():
        log.warning("MONITOR ALERT week of %s: %s (n=%d, limit %.3f)", f"{a.week_start:%Y-%m-%d}", a.message, a.n,
                    a.threshold)
