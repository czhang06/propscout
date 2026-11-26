"""The daily agent: a LangGraph workflow with SQLite checkpointing.

    load_slate -> fetch_injuries -> fetch_lines -> build_features -> predict
               -> place_bets -> explain_bets -> report

The order is fixed, so this is a workflow, not a tool-choosing agent; only the
explain node uses an LLM. Network nodes retry. Each run is one checkpoint thread
(thread_id = run_id): if a run fails part-way, run_agent(resume=run_id) continues
from the failed node without repeating earlier side effects.
"""
from __future__ import annotations

import logging
import uuid
from datetime import date, datetime, timezone

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

from .. import config
from . import nodes
from .nodes import AgentContext, RunState

log = logging.getLogger(__name__)
CHECKPOINTS = config.DATA_DIR / "agent_checkpoints.sqlite"
ORDER = ["load_slate", "fetch_injuries", "fetch_lines", "build_features", "predict", "place_bets",
         "explain_bets", "report"]
NETWORK = {"load_slate", "fetch_injuries", "fetch_lines"}


def build_graph():
    g = StateGraph(RunState, context_schema=AgentContext)
    for name in ORDER:
        retry = RetryPolicy(max_attempts=3, initial_interval=5.0) if name in NETWORK else None
        g.add_node(name, getattr(nodes, name), retry_policy=retry)
    g.add_edge(START, ORDER[0])
    for a, b in zip(ORDER, ORDER[1:]):
        g.add_edge(a, b)
    g.add_edge(ORDER[-1], END)
    return g


def run_agent(ctx: AgentContext, slate_date: date | None = None, run_type: str = "manual",
              resume: str | None = None, now_utc: datetime | None = None) -> dict:
    CHECKPOINTS.parent.mkdir(parents=True, exist_ok=True)
    now_utc = (now_utc or datetime.now(timezone.utc)).replace(tzinfo=None, microsecond=0)
    slate_date = slate_date or now_utc.replace(tzinfo=timezone.utc).astimezone(config.ET).date()
    run_id = resume or f"{slate_date:%Y%m%d}-{run_type}-{uuid.uuid4().hex[:6]}"
    with SqliteSaver.from_conn_string(str(CHECKPOINTS)) as saver:
        app = build_graph().compile(checkpointer=saver)
        cfg = {"configurable": {"thread_id": run_id}}
        inp = None if resume else {"run_id": run_id, "run_type": run_type, "slate_date": slate_date.isoformat(),
                                   "now_utc": now_utc.isoformat(), "notes": []}
        out = app.invoke(inp, cfg, context=ctx)
    log.info("agent run %s: %d bets, report %s", run_id, len(out.get("bet_ids", [])), out.get("report_path"))
    return out
