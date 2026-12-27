"""The scheduled job: once a week, after Monday's nightly run, score the week that just ended.

Called at the very end of a tick, after settlement, retraining and picks, and never raises: a
failure is logged, written to the status file and retried the next day.
"""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import duckdb
import pandas as pd

from .. import config

log = logging.getLogger(__name__)
REDO_WEEKS = 2  # the newest weeks are always rescored, to pick up late box scores


def last_complete_week(now_utc: datetime) -> date:
    """Monday of the latest week whose games are all over (ET)."""
    today = now_utc.replace(tzinfo=timezone.utc).astimezone(config.ET).date()
    return today - timedelta(days=today.weekday() + 7)


def run(con: duckdb.DuckDBPyConnection, now_utc: datetime | None = None, since: date | None = None,
        data_dir: Path | None = None) -> dict:
    """Score every complete week since the last stored one (or since `since`)."""
    from . import live, store
    now = now_utc or datetime.now(timezone.utc).replace(tzinfo=None)
    last = last_complete_week(now)
    if since is None:
        done = con.execute("SELECT max(week_start) FROM monitor_metrics WHERE source = 'live'").fetchone()[0]
        since = min(done + timedelta(days=7), last - timedelta(weeks=REDO_WEEKS - 1)) if done else date(2026, 11, 23)
    since -= timedelta(days=since.weekday())
    res = live.score(con, since, last + timedelta(days=7), data_dir)
    alerts = store.save(con, "live", res["metrics"], res["drift"])
    new = alerts[alerts["week_start"] == pd.Timestamp(last)]
    store.log_alerts(new)
    status = store.write_status(con, data_dir, max_mean_diff=res["max_mean_diff"], rows_skipped=res["skipped"])
    if res["max_mean_diff"] is not None and res["max_mean_diff"] > 0.01:
        log.warning("monitor: rebuilt means differ from the saved ones by up to %.3f", res["max_mean_diff"])
    weeks = res["metrics"]["week_start"].nunique() if len(res["metrics"]) else 0
    log.info("monitor: %d week(s) scored, status %s, %d alert(s)", weeks, status["status"], len(new))
    return {"weeks": weeks, "alerts": alerts, "status": status}


def run_if_due(con: duckdb.DuckDBPyConnection, now_utc: datetime) -> bool:
    """True if the job ran. Waits for today's 'logs' action, which loads last night's box scores.
    Every tick calls this, so the scoring code (scipy, the models) is imported only when it is due."""
    try:
        et = now_utc.replace(tzinfo=timezone.utc).astimezone(config.ET).date().isoformat()
        week = last_complete_week(now_utc).isoformat()
        rows = {tuple(r) for r in con.execute(
            "SELECT kind, key FROM tick_log WHERE kind IN ('logs', 'monitor', 'monitor_try')").fetchall()}
        if ("logs", et) not in rows or ("monitor", week) in rows or ("monitor_try", et) in rows:
            return False
        # Recorded first: if the run dies outright (out of memory), the next try is tomorrow,
        # not ten minutes later.
        con.execute("INSERT OR REPLACE INTO tick_log VALUES ('monitor_try', ?, ?)", [et, now_utc])
        run(con, now_utc)
        con.execute("INSERT OR REPLACE INTO tick_log VALUES ('monitor', ?, ?)", [week, now_utc])
        return True
    except Exception as e:
        log.exception("weekly monitor failed")
        try:
            from . import store
            store.write_status(con, error=f"{type(e).__name__}: {e}")
        except Exception:
            log.exception("could not write the monitor status file")
        return False
