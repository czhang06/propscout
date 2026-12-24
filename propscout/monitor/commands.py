"""`propscout monitor ...`"""
from __future__ import annotations

import json
import logging
import time
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from .. import config, db
from ..learn import registry
from . import backfill, live, rules, store, weekly

log = logging.getLogger(__name__)
STALE_DAYS = 9


def _champion_maker(con):
    """The production model type and config for each stat, unfitted."""
    groups = registry.load_groups(con)
    rows = con.execute("SELECT stat, model_type, config FROM model_registry WHERE status = 'champion'").fetchall()
    cfg = {s: (t, json.loads(c or "{}")) for s, t, c in rows}
    return lambda stat: (cfg[stat][0], registry.build(cfg[stat][0], groups, cfg[stat][1]))


def _backfill(args) -> None:
    import warnings
    warnings.filterwarnings("ignore", category=UserWarning)
    t0 = time.time()
    con = db.connect(retry_seconds=300)
    feats = con.execute("SELECT * FROM features").df()
    make = _champion_maker(con)
    con.close()  # training is slow; don't block the scheduled tick meanwhile
    end = weekly.last_complete_week(datetime.now(timezone.utc)) + timedelta(days=7)
    res = backfill.run(feats, make, registry.LINED_STATS, args.refit_months, end=end)
    backfill.write_csv(res)
    _load_backfill()
    print(f"({time.time() - t0:.0f}s)")


def _load_backfill() -> None:
    con = db.connect(retry_seconds=300)
    m, d = backfill.read_csv()
    alerts = store.save(con, "backfill", m, d)
    print(f"{m['week_start'].nunique()} backfill weeks stored, {len(alerts)} alerts")


def _report() -> None:
    con = db.connect(retry_seconds=300)
    con.execute(store.SCHEMA)
    t = rules.THRESHOLDS
    for source in ("backfill", "live"):
        m = con.execute("SELECT * FROM monitor_metrics WHERE source = ?", [source]).df()
        a = con.execute("SELECT * FROM monitor_alerts WHERE source = ? ORDER BY week_start, rule, stat, feature",
                        [source]).df()
        if m.empty:
            print(f"== {source}: nothing stored")
            continue
        print(f"== {source}: {m['week_start'].nunique()} weeks, {len(a)} alerts")
        if source == "backfill":
            print(backfill.summarize_alerts(m, a, t.min_n).to_string())
        else:
            p = rules.pooled(m)
            print(p.pivot_table(index=["week_start", "stat"], columns="metric", values="value").round(4).to_string())
            print(p.pivot_table(index=["week_start", "stat"], columns="metric", values="n").astype(int).to_string())
        if len(a):
            print(a[["week_start", "stat", "rule", "feature", "value", "threshold", "n"]].to_string(index=False, float_format="{:.3f}".format))
    for s in backfill.SCENARIOS[1:]:
        print(f"== simulated fault {s!r}: backfill weeks in which each rule fires")
        print(backfill.detection(s).to_string())


def main(args) -> None:
    if args.action == "backfill":
        _backfill(args)
    elif args.action == "load-backfill":
        _load_backfill()
    elif args.action == "report":
        _report()
    elif args.action == "run":
        t0 = time.time()
        con = db.connect(retry_seconds=300)
        out = weekly.run(con, since=date.fromisoformat(args.since) if args.since else None)
        print(f"{out['weeks']} week(s) scored in {time.time() - t0:.0f}s")
        print(json.dumps(out["status"], indent=2, default=str))
    elif args.action == "check-run":
        d = live.check_run(db.connect(retry_seconds=300), args.run_id)
        print(d.drop(columns="week_start").round(3).to_string(index=False))
        # one slate is a small sample, so the minimum-n rule is waived here
        a = rules.evaluate(pd.DataFrame(), d.assign(source="run", n=rules.THRESHOLDS.min_n))
        print("over the limit:", ", ".join(a["feature"]) or "none")
    elif args.action == "status":
        path = config.DATA_DIR / store.STATUS_FILE
        if not path.exists():
            raise SystemExit("the monitor has not run yet")
        s = json.loads(path.read_text(encoding="utf-8"))
        print(json.dumps(s, indent=2))
        age = datetime.now(timezone.utc).replace(tzinfo=None) - datetime.fromisoformat(s["checked_at"])
        if age > timedelta(days=STALE_DAYS):
            raise SystemExit(f"stale: last checked {age.days} days ago")
        if s["status"] in ("alert", "error"):
            raise SystemExit(1)
