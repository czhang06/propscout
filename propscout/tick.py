"""The scheduled job. Run every ~10 minutes; it decides what (if anything) to fetch.

  open    first tick after 09:00 ET each day: snapshot every prop line
  pick    just before each game's cutoff (tip - CUTOFF_MINUTES): the full agent run
          (fresh lines and injury report, predict, bet)
  close   just before tip (tip - CLOSE_MINUTES): line snapshot (closing line)
  logs    first tick after 05:00 ET: refresh current-season game logs, starters and schedule,
          then learn.loop.nightly (settle bets; weekly learning loop)
  monitor once a week, after that week's last 'logs': score the finished week (monitor/)
Each action is recorded in tick_log so it runs once per key.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

import duckdb

from . import config
from .ingest import injuries, lines, nba

log = logging.getLogger(__name__)


def _done(con, kind: str, key: str) -> bool:
    return con.execute("SELECT 1 FROM tick_log WHERE kind = ? AND key = ?", [kind, key]).fetchone() is not None


def _mark(con, kind: str, key: str, now: datetime) -> None:
    con.execute("INSERT OR REPLACE INTO tick_log VALUES (?, ?, ?)", [kind, key, now])


def due_actions(con: duckdb.DuckDBPyConnection, now_utc: datetime) -> list[tuple[str, str]]:
    """Pure decision step (no network), so it can be unit tested."""
    now_et = now_utc.replace(tzinfo=timezone.utc).astimezone(config.ET)
    today = now_et.date().isoformat()
    due: list[tuple[str, str]] = []
    if now_et.hour >= 5 and not _done(con, "logs", today):
        due.append(("logs", today))
    if now_et.hour >= 9 and not _done(con, "open", today):
        due.append(("open", today))
    tips = [t for (t,) in con.execute(
        "SELECT DISTINCT tip_utc FROM games WHERE tip_utc BETWEEN ? AND ? ORDER BY 1",
        [now_utc - timedelta(minutes=5), now_utc + timedelta(hours=2)]).fetchall()]
    for tip in tips:
        key = tip.isoformat()
        cutoff = tip - timedelta(minutes=config.CUTOFF_MINUTES)
        if cutoff - timedelta(minutes=15) <= now_utc < cutoff and not _done(con, "pick", key):
            due.append(("pick", key))
        close_at = tip - timedelta(minutes=config.CLOSE_MINUTES)
        if close_at - timedelta(minutes=12) <= now_utc < tip - timedelta(minutes=2) and not _done(con, "close", key):
            due.append(("close", key))
    return due


def _export(con: duckdb.DuckDBPyConnection) -> None:
    """Refresh the dashboard's JSON snapshots; never let it break the tick."""
    try:
        from .export import export_all
        export_all(con)
    except Exception:
        log.exception("dashboard export failed")


def _run_pick_agent(con: duckdb.DuckDBPyConnection, now_utc: datetime) -> bool:
    """Run the agent for games tipping in the next window. On failure, fall back to
    plain logging so the line and injury data are still captured."""
    from .agent.graph import run_agent
    from .agent.nodes import AgentContext
    try:
        run_agent(AgentContext(con=con, window_minutes=config.CUTOFF_MINUTES + 20), run_type="pick",
                  now_utc=now_utc)
        _export(con)
        return True
    except Exception:
        log.exception("agent pick run failed; logging lines and injuries only")
        try:
            lines.log_lines(con, run_label="pick")
            injuries.ingest_for_cutoff(con, now_utc)
            return True
        except Exception:
            log.exception("fallback logging failed too")
            return False


def _run_monitor(con: duckdb.DuckDBPyConnection, now_utc: datetime) -> None:
    """Weekly model monitoring, last in the tick so it can't hold up or break anything else."""
    try:
        from .monitor import weekly
        if weekly.run_if_due(con, now_utc):
            _export(con)
    except Exception:
        log.exception("monitor failed")


def run_tick(con: duckdb.DuckDBPyConnection, now_utc: datetime | None = None) -> list[tuple[str, str]]:
    now_utc = now_utc or datetime.now(timezone.utc).replace(tzinfo=None)
    season = config.season_for(now_utc.date())
    nba.ingest_schedule(con, season)  # cached ~30 min
    due = due_actions(con, now_utc)
    snapshot_done = False
    # A pick window runs the agent, which logs lines and the injury report itself.
    if any(k == "pick" for k, _ in due):
        snapshot_done = _run_pick_agent(con, now_utc)
    for kind, key in due:
        try:
            if kind == "logs":
                nba.ingest_season_logs(con, season)
                try:  # who started: a model input; must not block settlement or retraining
                    log.info("starters: %d rows", nba.ingest_starters(con, season))
                except Exception:
                    log.exception("loading starters failed")
                from .learn import loop
                log.info("nightly: %s", loop.nightly(con, now_utc))
                _export(con)
            elif kind in ("open", "pick", "close"):
                # Several tips can be due at once; one snapshot covers all of them.
                # (pick windows were handled by _run_pick_agent above, including injuries)
                if not snapshot_done:
                    lines.log_lines(con, run_label=kind)
                    snapshot_done = True
            _mark(con, kind, key, now_utc)
        except Exception:
            log.exception("tick action %s %s failed", kind, key)
    if not due:
        log.debug("tick: nothing due")
    _run_monitor(con, now_utc)
    return due
