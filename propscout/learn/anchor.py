"""Weekly refit of the market-anchored layer and of which segments may be bet.

Every week: rebuild the settled pick-time lines, run the walk-forward test to get
out-of-sample evidence per segment, then fit the layer on all settled lines and
save it with the segment table. The agent applies the active layer at pick time
(shadow mode: stored next to the current policy's decision, not bet on).
"""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone

import duckdb
import joblib
import pandas as pd

from ..models import anchored as A
from . import registry, settled

log = logging.getLogger(__name__)
MIN_ROWS = 2000
CONTEXT: tuple[str, ...] = ()   # no context feature helped in the Dec walk-forward ablation


def fit(con: duckdb.DuckDBPyConnection, data_dir=None, min_rows: int = MIN_ROWS) -> dict:
    d = settled.build(con, data_dir)
    if len(d) < min_rows:
        return {"decision": "skipped", "reason": f"{len(d)} settled props (< {min_rows})"}
    wf = A.walk_forward(d, CONTEXT)
    overall = A.compare(wf).iloc[0].to_dict() if not wf.empty else {}
    segs = A.eligible_segments(wf)
    model = A.Anchored(context=CONTEXT).fit(d)
    table = segs.merge(model.segment_table(), on="segment", how="outer")
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    version = f"anchored-{now:%Y%m%d%H%M%S}-{uuid.uuid4().hex[:4]}"
    path = registry.MODEL_DIR / f"{version}.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    raw = A.compare(wf, "p_over_model").iloc[0].to_dict() if not wf.empty else {}
    evidence = {"n_settled": len(d), "n_test": len(wf), "overall": overall, "raw_model": raw,
                "eligible": sorted(table.loc[table["eligible"].fillna(False).astype(bool), "segment"]),
                "segments": table.round(5).to_dict("records")}
    con.execute("UPDATE model_registry SET status = 'retired' WHERE model_type = 'anchored' AND status = 'active'")
    con.execute("INSERT INTO model_registry VALUES (?, 'all', 'anchored', ?, ?, ?, ?, 'active', ?)",
                [version, json.dumps({"context": list(CONTEXT)}), d["game_date"].max().date(), now, path.name,
                 json.dumps(evidence, default=float)])
    n_ok = len(evidence["eligible"])
    con.execute("INSERT INTO changelog VALUES (?, 'anchored', ?, ?, ?)",
                [now, version, f"market-anchored layer on {len(d)} settled props; {n_ok} of {len(table)} segments "
                 f"eligible for bets", json.dumps({k: v for k, v in evidence.items() if k != "segments"}, default=float)])
    return {"decision": "fitted", "version": version, "eligible": evidence["eligible"], "overall": overall}


def active(con: duckdb.DuckDBPyConnection) -> tuple[A.Anchored, set[str], dict] | None:
    row = con.execute("""SELECT path, metrics FROM model_registry WHERE model_type = 'anchored' AND status = 'active'
                         ORDER BY trained_at DESC LIMIT 1""").fetchone()
    if not row:
        return None
    ev = json.loads(row[1] or "{}")
    return joblib.load(registry.model_file(row[0])), set(ev.get("eligible", [])), ev


def apply(con: duckdb.DuckDBPyConnection, preds: pd.DataFrame) -> pd.DataFrame:
    """Add p_over_anchored, segment and segment_eligible to a run's predictions (shadow)."""
    out = preds.assign(p_over_anchored=float("nan"), segment=None, segment_eligible=False)
    act = active(con)
    if act is None or preds.empty:
        return out
    model, eligible, _ = act
    ctx = preds.merge(settled._open_lines(con), on=["source", "book", "event_id", "source_player_id", "market"],
                      how="left") if "source_player_id" in preds else preds
    ctx = settled.add_context(ctx, settled._families(con))
    out["segment"] = ctx["segment"].to_numpy()
    out["p_over_anchored"] = model.predict(ctx)
    out["segment_eligible"] = out["segment"].isin(eligible)
    return out
