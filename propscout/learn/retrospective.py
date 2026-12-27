"""Weekly LLM retrospective over settled paper bets.

Code computes results by segment (stat, side, edge bucket, rest, home/away,
book); Claude reads only that table and proposes testable hypotheses ("unders on
back-to-backs lose"). Hypotheses are stored as 'proposed'. They change nothing by
themselves: a hypothesis only affects the model after it is tested on the
harness and passes the promotion gate like any other challenger.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import duckdb
import numpy as np
import pandas as pd

from ..agent.explain import numbers_ok

if TYPE_CHECKING:  # slow to import, so loaded only when a call is made
    import anthropic

log = logging.getLogger(__name__)
MODEL = "claude-sonnet-5-5"
MIN_BETS = 50
SYSTEM = """You review results of PropScout's paper bets (simulated stakes used to evaluate an NBA prop model). \
You get a table of results by segment computed by code. Propose up to 5 hypotheses that could be tested on \
historical data with the evaluation harness, e.g. a segment where the model looks systematically wrong.

Rules: use only numbers from the table, exactly as written; say how many bets each claim rests on; small \
samples are weak evidence, so say so; never recommend real betting."""


def segments(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    has_feats = con.execute("SELECT count(*) FROM duckdb_tables() WHERE table_name = 'features'").fetchall()[0][0]
    ctx_cols = "f.b2b, f.is_home_i" if has_feats else "NULL AS b2b, NULL AS is_home_i"
    join = "LEFT JOIN features f ON f.game_id = b.game_id AND f.player_id = b.player_id" if has_feats else ""
    b = con.execute(f"""
        SELECT b.*, {ctx_cols} FROM paper_bets b {join}
        WHERE b.status IN ('won', 'lost') AND NOT b.dry_run""").df()
    if b.empty:
        return b
    b["edge_bucket"] = pd.cut(b["edge"], [0, 0.06, 0.09, 1], labels=["4-6%", "6-9%", "9%+"]).astype(str)
    rows = []
    for col in ("stat", "side", "edge_bucket", "b2b", "is_home_i", "book"):
        for k, g in b.groupby(col, dropna=False):
            rows.append({"segment": f"{col}={k}", "bets": len(g), "win_rate": round(float((g.status == 'won').mean()), 3),
                         "roi": round(float(g.pnl.sum() / g.stake.sum()), 3),
                         "avg_model_p": round(float(g.model_p.mean()), 3),
                         "avg_clv_p": None if g.clv_p.isna().all() else round(float(g.clv_p.mean()), 4)})
    return pd.DataFrame(rows)


def run(con: duckdb.DuckDBPyConnection, client: anthropic.Anthropic | None = None, min_bets: int = MIN_BETS) -> dict:
    seg = segments(con)
    n = int(seg[seg.segment.str.startswith("stat=")]["bets"].sum()) if not seg.empty else 0
    if n < min_bets:
        return {"decision": "skipped", "reason": f"{n} settled bets (< {min_bets})"}
    table = seg.to_dict("records")
    schema = {"type": "object", "additionalProperties": False, "required": ["hypotheses"], "properties": {
        "hypotheses": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                                  "required": ["hypothesis", "evidence"],
                                                  "properties": {"hypothesis": {"type": "string"},
                                                                 "evidence": {"type": "string"}}}}}}
    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    resp = client.beta.messages.create(
        model=MODEL, max_tokens=16000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        system=SYSTEM, output_config={"effort": "medium", "format": {"type": "json_schema", "schema": schema}},
        messages=[{"role": "user", "content": "Results by segment:\n" + json.dumps(table, indent=1)}])
    if resp.stop_reason in ("refusal", "max_tokens"):
        return {"decision": "failed", "reason": resp.stop_reason}
    hyps = json.loads(next(b.text for b in resp.content if b.type == "text"))["hypotheses"]
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    kept = 0
    for h in hyps:
        if not numbers_ok(h["hypothesis"] + " " + h["evidence"], {"table": table, "n": n}):
            log.warning("dropping hypothesis with numbers not in the table: %s", h["hypothesis"])
            continue
        con.execute("INSERT INTO hypotheses VALUES (?, 'llm_retrospective', ?, ?, 'proposed', NULL, NULL)",
                    [now, h["hypothesis"], h["evidence"]])
        kept += 1
    return {"decision": "proposed", "n_bets": n, "n_hypotheses": kept}
