"""Nightly job: settle yesterday's paper bets; weekly, run the learning loop.

    every night  : scorer.settle
    weekly (Mon) : rebuild features -> champion/challenger retrain per stat
                   -> recalibration check -> market-anchored layer refit
                   -> LLM retrospective (hypotheses only)

Each stat is checked on its own, so one that failed or was cut off on Monday is retried on the
following nights, at most one try a day; the stats already refitted are left alone. The steps
after the refits run once a week.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

import duckdb

from .. import config
from ..agent import scorer
from . import anchor, recalibrate, registry, retrain, retrospective

log = logging.getLogger(__name__)


def _monday(now_utc: datetime) -> datetime:
    """00:00 ET on this week's Monday, as naive UTC."""
    et = now_utc.replace(tzinfo=timezone.utc).astimezone(config.ET)
    monday = datetime(et.year, et.month, et.day, tzinfo=config.ET) - timedelta(days=et.weekday())
    return monday.astimezone(timezone.utc).replace(tzinfo=None)


def due_stats(con: duckdb.DuckDBPyConnection, now_utc: datetime) -> list[str]:
    """Stats with no champion, or none trained since this week began (every weekly check
    stores a newly trained champion, promoted or refreshed)."""
    last = dict(con.execute("SELECT stat, max(trained_at) FROM model_registry WHERE status = 'champion' GROUP BY 1").fetchall())
    cutoff = _monday(now_utc)
    return [s for s in registry.LINED_STATS if s not in last or last[s] < cutoff]


def _logged(con: duckdb.DuckDBPyConnection, kind: str, key: str) -> bool:
    return con.execute("SELECT 1 FROM tick_log WHERE kind = ? AND key = ?", [kind, key]).fetchone() is not None


def _log(con: duckdb.DuckDBPyConnection, kind: str, key: str, now: datetime) -> None:
    con.execute("INSERT OR REPLACE INTO tick_log VALUES (?, ?, ?)", [kind, key, now])


def _failed(what: str, e: Exception) -> dict:
    log.exception("%s failed", what)
    return {"decision": "failed", "reason": str(e)}


def nightly(con: duckdb.DuckDBPyConnection, now_utc: datetime | None = None, force_weekly: bool = False) -> dict:
    now = (now_utc or datetime.now(timezone.utc)).replace(tzinfo=None)
    out: dict = {"settled": len(scorer.settle(con, now))}
    week, day = _monday(now).date().isoformat(), now.replace(tzinfo=timezone.utc).astimezone(config.ET).date().isoformat()
    stats = list(registry.LINED_STATS) if force_weekly else due_stats(con, now)
    # The steps after the refits, if an earlier try this week began but never got to them.
    finished = _logged(con, "weekly_done", week) and not force_weekly
    rest = _logged(con, "weekly", week) and not finished
    if not (stats or rest) or (_logged(con, "weekly_try", day) and not force_weekly):
        return out
    # Recorded first: if the job dies outright (out of memory), the next try is tomorrow, not the next tick.
    _log(con, "weekly_try", day, now)
    _log(con, "weekly", week, now)
    if stats:
        out["retrain"] = _retrain(con, stats)
    if finished:  # only a stat that failed earlier in the week was left
        return out
    out["recalibrate"] = []
    for s in registry.LINED_STATS:
        try:
            out["recalibrate"].append(recalibrate.fit(con, s))
        except Exception as e:
            out["recalibrate"].append({"stat": s, **_failed(f"recalibrating {s}", e)})
    try:
        out["anchored"] = anchor.fit(con)
    except Exception as e:
        out["anchored"] = _failed("anchored refit", e)
    try:
        out["retrospective"] = retrospective.run(con)
    except Exception as e:  # an LLM outage must not block retraining or settlement
        out["retrospective"] = _failed("retrospective", e)
    _log(con, "weekly_done", week, now)
    return out


def _retrain(con: duckdb.DuckDBPyConnection, stats: list[str]) -> list:
    from ..features.pipeline import build_features, save_features
    feats, groups = build_features(con)
    save_features(con, feats, groups)
    have = {s for (s,) in con.execute("SELECT DISTINCT stat FROM model_registry WHERE status = 'champion'").fetchall()}
    done: list = []
    for stat in stats:
        try:
            if stat not in have:
                done += registry.bootstrap_champions(con, feats, stats=(stat,))
            else:
                done.append({k: v for k, v in retrain.challenge(con, feats, stat).items()
                             if k in ("stat", "decision", "version")})
        except Exception as e:
            done.append({"stat": stat, **_failed(f"retraining {stat}", e)})
    return done
