"""Nightly job: settle yesterday's paper bets; weekly, run the learning loop.

    every night  : scorer.settle
    weekly (Mon) : rebuild features -> champion/challenger retrain per stat
                   -> recalibration check -> market-anchored layer refit
                   -> LLM retrospective (hypotheses only)
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

import duckdb

from .. import config
from ..agent import scorer
from . import anchor, recalibrate, registry, retrain, retrospective

log = logging.getLogger(__name__)


def weekly_due(con: duckdb.DuckDBPyConnection, now_utc: datetime) -> bool:
    last = con.execute("SELECT max(trained_at) FROM model_registry WHERE status = 'champion'").fetchone()[0]
    et = now_utc.replace(tzinfo=timezone.utc).astimezone(config.ET)
    return last is None or (et.weekday() == 0 and now_utc - last > timedelta(days=5)) or now_utc - last > timedelta(days=9)


def nightly(con: duckdb.DuckDBPyConnection, now_utc: datetime | None = None, force_weekly: bool = False) -> dict:
    now = (now_utc or datetime.now(timezone.utc)).replace(tzinfo=None)
    out: dict = {"settled": len(scorer.settle(con, now))}
    if not (force_weekly or weekly_due(con, now)):
        return out
    from ..features.pipeline import build_features, save_features
    feats, groups = build_features(con)
    save_features(con, feats, groups)
    have = {s for (s,) in con.execute("SELECT DISTINCT stat FROM model_registry WHERE status = 'champion'").fetchall()}
    out["retrain"] = []
    for stat in registry.LINED_STATS:
        if stat not in have:
            out["retrain"] += registry.bootstrap_champions(con, feats, stats=(stat,))
        else:
            out["retrain"].append({k: v for k, v in retrain.challenge(con, feats, stat).items()
                                   if k in ("stat", "decision", "version")})
    out["recalibrate"] = [recalibrate.fit(con, s) for s in registry.LINED_STATS]
    try:
        out["anchored"] = anchor.fit(con)
    except Exception as e:
        log.exception("anchored refit failed")
        out["anchored"] = {"decision": "failed", "reason": str(e)}
    try:
        out["retrospective"] = retrospective.run(con)
    except Exception as e:  # an LLM outage must not block retraining or settlement
        log.exception("retrospective failed")
        out["retrospective"] = {"decision": "failed", "reason": str(e)}
    return out
