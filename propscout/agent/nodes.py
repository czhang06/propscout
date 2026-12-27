"""Nodes of the daily agent graph. Each node is deterministic code except explain,
which asks Claude to word explanations from facts the code computed.

Large intermediate frames are written to data/agent/<run_id>/ as parquet; graph
state only carries ids, counts and paths, so checkpoints stay small. Every write
is idempotent per run (bet ids are deterministic), so a resumed run never places
the same paper bet twice.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import TypedDict

import duckdb
import numpy as np
import pandas as pd
from langgraph.runtime import Runtime

from .. import config, db
from ..eval import market
from ..learn import registry
from . import bankroll, explain
from .policy import Policy

log = logging.getLogger(__name__)
RUN_DIR = config.DATA_DIR / "agent"


class RunState(TypedDict, total=False):
    run_id: str
    run_type: str               # "pick" (scheduled, at cutoff) | "manual" | "dry"
    slate_date: str
    now_utc: str
    game_ids: list[str]
    injury_report: str | None
    lines_at: str               # when this run's own price snapshot was taken (unset with fetch off)
    n_lines: int
    features_path: str
    predictions_path: str
    n_predictions: int
    bet_ids: list[str]
    n_explained: int
    report_path: str
    notes: list[str]


@dataclass
class AgentContext:
    con: duckdb.DuckDBPyConnection
    fetch: bool = True          # hit the network for schedule / injuries / lines
    dry_run: bool = False       # bets are recorded as dry and never touch the bankroll
    window_minutes: int | None = None  # pick runs: only games tipping within this many minutes
    policy: Policy = field(default_factory=Policy)
    explain_client: object | None = None


def _now(state: RunState) -> datetime:
    return datetime.fromisoformat(state["now_utc"])


def _lines(ctx: AgentContext, state: RunState) -> pd.DataFrame:
    """The prices this run may bet. With fetch on, only the snapshot the run took itself: it is
    stamped a few seconds after now_utc, and a prop missing from it is no longer on offer, so an
    older price must not stand in for it."""
    if not ctx.fetch:
        return market.latest_lines(ctx.con, _now(state), state["game_ids"])
    if not state.get("lines_at"):
        return pd.DataFrame()
    at = datetime.fromisoformat(state["lines_at"])
    df = market.latest_lines(ctx.con, at, state["game_ids"])
    return df[df["seen_at"] == at] if not df.empty else df


def _dir(state: RunState) -> Path:
    d = RUN_DIR / state["run_id"]
    d.mkdir(parents=True, exist_ok=True)
    return d


# ------------------------------------------------------------------ nodes
def load_slate(state: RunState, runtime: Runtime[AgentContext]) -> dict:
    ctx = runtime.context
    from ..ingest import nba
    if ctx.fetch:
        try:
            nba.ingest_schedule(ctx.con, config.season_for(date.fromisoformat(state["slate_date"])))
        except Exception:
            log.exception("schedule refresh failed; using the stored games")
    now = _now(state)
    q = "SELECT game_id, tip_utc FROM games WHERE game_date = ? AND tip_utc > ?"
    # A scheduled run can take half an hour: leave out games that could tip off before it ends.
    first = now + timedelta(minutes=config.PICK_LATEST_MINUTES) if state["run_type"] == "pick" else now
    params: list = [state["slate_date"], first]
    if ctx.window_minutes:
        q += " AND tip_utc <= ?"
        params.append(now + timedelta(minutes=ctx.window_minutes))
    games = ctx.con.execute(q + " ORDER BY tip_utc", params).fetchall()
    return {"game_ids": [g for g, _ in games],
            "notes": state.get("notes", []) + [f"{len(games)} games not yet tipped"]}


def fetch_injuries(state: RunState, runtime: Runtime[AgentContext]) -> dict:
    ctx = runtime.context
    if not ctx.fetch or not state["game_ids"]:
        return {"injury_report": None}
    from ..ingest import injuries
    now = _now(state)
    if state["run_type"] == "pick":  # a late run: features use the report in force at each game's cutoff
        for (tip,) in ctx.con.execute(f"SELECT DISTINCT tip_utc FROM games WHERE game_id IN ({','.join('?' * len(state['game_ids']))})",
                                      state["game_ids"]).fetchall():
            cutoff = tip - timedelta(minutes=config.CUTOFF_MINUTES)
            if cutoff < now:
                injuries.ingest_for_cutoff(ctx.con, cutoff)
    return {"injury_report": injuries.ingest_for_cutoff(ctx.con, now)}


def fetch_lines(state: RunState, runtime: Runtime[AgentContext]) -> dict:
    ctx = runtime.context
    if not state["game_ids"]:
        return {"n_lines": 0}
    out: dict = {}
    if ctx.fetch:
        from ..ingest import lines
        label = f"agent:{state['run_type']}"
        if lines.log_lines(ctx.con, run_label=label):
            at = ctx.con.execute("SELECT max(seen_at) FROM prop_lines WHERE run_label = ?", [label]).fetchone()[0]
            out["lines_at"] = at.isoformat()
        else:
            log.warning("no prices came back; this run places no bets")
    return {**out, "n_lines": len(_lines(ctx, {**state, **out}))}


def build_features(state: RunState, runtime: Runtime[AgentContext]) -> dict:
    ctx = runtime.context
    from ..features.pipeline import build_features as build
    path = _dir(state) / "features.parquet"
    if state["game_ids"] and state["n_lines"]:
        df, _ = build(ctx.con, as_of=date.fromisoformat(state["slate_date"]))
        df[df["game_id"].isin(state["game_ids"])].to_parquet(path)
    else:
        pd.DataFrame().to_parquet(path)
    return {"features_path": str(path)}


def predict(state: RunState, runtime: Runtime[AgentContext]) -> dict:
    ctx = runtime.context
    feats = pd.read_parquet(state["features_path"])
    path = _dir(state) / "predictions.parquet"
    lines = _lines(ctx, state)
    if feats.empty or lines.empty:
        pd.DataFrame().to_parquet(path)
        return {"predictions_path": str(path), "n_predictions": 0}
    lines = lines[lines["player_id"].notna()].astype({"player_id": "int64"})
    j = lines.merge(feats, on=["game_id", "player_id"], how="inner", suffixes=("", "_f"))
    parts = []
    for stat, g in j.groupby("stat"):
        champ = registry.champion(ctx.con, stat)
        if champ is None:
            log.warning("no champion model for %s; skipping its lines", stat)
            continue
        version, model = champ
        d = model.predict(g, stat)
        raw = d.p_over(g["line"].to_numpy())
        from ..learn import recalibrate
        cal = recalibrate.active(ctx.con, stat)
        p = cal.predict(raw) if cal is not None else raw
        g = g.assign(model_version=version, model_mean=d.mean(), p_over_raw=raw, p_over_model=p)
        parts.append(g)
    preds = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if not preds.empty:
        preds["edge_over"] = preds["p_over_model"] - preds["p_over_fair"]
        try:  # shadow: the market-anchored probability and whether its segment has earned bets
            from ..learn import anchor
            preds = anchor.apply(ctx.con, preds)
        except Exception:
            log.exception("anchored layer failed; continuing without it")
        cols = ["game_id", "player_id", "player_name", "stat", "book", "line", "over_american", "under_american",
                "seen_at", "model_version", "model_mean", "p_over_model", "p_over_fair", "edge_over", "p_over_raw"]
        cols += [c for c in ("p_over_anchored", "segment", "segment_eligible") if c in preds]
        db.upsert(ctx.con, "predictions", preds[cols].assign(run_id=state["run_id"])[["run_id"] + cols])
    preds.to_parquet(path)
    return {"predictions_path": str(path), "n_predictions": len(preds)}


def bet_id(run_id: str, r) -> str:
    key = f"{r['game_id']}|{r['player_id']}|{r['stat']}|{r['side']}|{r['book']}|{r['line']}"
    return f"{run_id}-{hashlib.sha1(key.encode()).hexdigest()[:10]}"


def place_bets(state: RunState, runtime: Runtime[AgentContext]) -> dict:
    ctx = runtime.context
    pol = ctx.policy
    preds = pd.read_parquet(state["predictions_path"])
    if state["run_type"] == "pick" and not preds.empty:
        # Past the cutoff the market may know injury news that the features, frozen at the cutoff, don't.
        # Those edges would be false, so a late game is priced for the record but not bet.
        on_time = preds["tip_utc"] > _now(state) + timedelta(minutes=config.CUTOFF_MINUTES)
        if not on_time.all():
            log.warning("pick run started too late to bet on %d games", preds.loc[~on_time, "game_id"].nunique())
        preds = preds[on_time]
    if preds.empty:
        return {"bet_ids": []}
    from .policy import candidates, select
    bankroll.ensure_started(ctx.con, pol.start_bankroll)
    bal = bankroll.balance(ctx.con) - bankroll.open_exposure(ctx.con)
    taken = {tuple(r) for r in ctx.con.execute(
        "SELECT game_id, player_id, stat FROM paper_bets WHERE dry_run = ?", [ctx.dry_run]).fetchall()}
    staked = 0.0 if ctx.dry_run else bankroll.staked_on(ctx.con, state["slate_date"])
    bets = select(candidates(preds, pol), bal, staked, pol, already_bet=taken)
    if bets.empty:
        return {"bet_ids": []}
    now = datetime.fromisoformat(state["lines_at"]) if state.get("lines_at") else _now(state)
    bets["bet_id"] = [bet_id(state["run_id"], r) for _, r in bets.iterrows()]
    rows = pd.DataFrame({
        "bet_id": bets["bet_id"], "run_id": state["run_id"], "dry_run": ctx.dry_run, "placed_at": now,
        "game_id": bets["game_id"], "tip_utc": bets["tip_utc"], "player_id": bets["player_id"],
        "player_name": bets["player_name"], "team_abbr": bets["team_abbr"], "opp_abbr": bets["opp_abbr"],
        "stat": bets["stat"], "market": bets["market"], "source": bets["source"], "book": bets["book"],
        "event_id": bets["event_id"], "source_player_id": bets["source_player_id"], "line": bets["line"],
        "side": bets["side"], "odds_american": bets["odds_american"].astype(int),
        "odds_decimal": bets["odds_decimal"], "model_mean": bets["model_mean"], "model_p": bets["model_p"],
        "market_p": bets["market_p"], "edge": bets["edge"], "ev": bets["ev"], "kelly_f": bets["kelly_f"],
        "stake": bets["stake"], "model_version": bets["model_version"], "policy_version": pol.version,
        "factors": None, "explanation": None, "status": "open", "actual": np.nan, "pnl": np.nan,
        "settled_at": pd.NaT, "close_line": np.nan, "close_odds_american": pd.NA, "close_market_p": np.nan,
        "clv_p": np.nan, "line_move": np.nan,
    })
    db.upsert(ctx.con, "paper_bets", rows)
    return {"bet_ids": list(rows["bet_id"])}


def _out_teammates(con, game_id: str, team: str, report_url: str | None, feats: pd.DataFrame) -> list[str]:
    if not report_url:
        return []
    # Only rotation players (recent minutes) are worth naming; long-term absences are
    # already in everyone's recent form.
    rot = set(feats.loc[(feats["team_abbr"] == team) & (feats["min_ewm4"] >= 15), "player_key"])
    rows = con.execute("""SELECT player_name, player_key FROM injury_status WHERE report_url = ? AND team_abbr = ?
                          AND status IN ('Out', 'Doubtful')""", [report_url, team]).fetchall()
    names = []
    for name, key in rows:
        if key in rot:
            last, _, first = name.partition(",")
            names.append(f"{first.strip()} {last.strip()}".strip())
    return names


def explain_bets(state: RunState, runtime: Runtime[AgentContext]) -> dict:
    ctx = runtime.context
    ids = state.get("bet_ids", [])
    if not ids:
        return {"n_explained": 0}
    bets = ctx.con.execute(f"SELECT * FROM paper_bets WHERE bet_id IN ({','.join('?' * len(ids))}) "
                           "AND explanation IS NULL", ids).df()
    if bets.empty:
        return {"n_explained": 0}
    feats = pd.read_parquet(state["features_path"])
    raw = pd.read_parquet(state["predictions_path"]).drop_duplicates(["game_id", "player_id", "stat", "book", "line"]) \
        .set_index(["game_id", "player_id", "stat", "book", "line"])["p_over_raw"]
    from ..features.roles import llm_label
    names = llm_label.tag_names(ctx.con)
    glms = {s: registry.explainer(ctx.con, s) for s in bets["stat"].unique()}
    facts = []
    for _, b in bets.iterrows():
        row = feats[(feats["game_id"] == b["game_id"]) & (feats["player_id"] == b["player_id"])].head(1)
        outs = _out_teammates(ctx.con, b["game_id"], b["team_abbr"], state.get("injury_report"), feats)
        p_over = raw.get((b["game_id"], b["player_id"], b["stat"], b["book"], b["line"]))
        p_raw = None if p_over is None else float(p_over if b["side"] == "over" else 1 - p_over)
        facts.append(explain.facts_for(b, row, glms.get(b["stat"]), outs, names, p_raw=p_raw))
    texts = explain.explain_all(facts, client=ctx.explain_client)
    for f in facts:
        text, source = texts[f["bet_id"]]
        ctx.con.execute("UPDATE paper_bets SET explanation = ?, factors = ? WHERE bet_id = ?",
                        [text, json.dumps({"facts": f, "source": source}, default=str), f["bet_id"]])
    return {"n_explained": len(facts)}


def report(state: RunState, runtime: Runtime[AgentContext]) -> dict:
    ctx = runtime.context
    from . import reporting
    path = reporting.write_run_report(ctx.con, state)
    db.upsert(ctx.con, "agent_runs", pd.DataFrame([{
        "run_id": state["run_id"], "run_type": state["run_type"], "slate_date": date.fromisoformat(state["slate_date"]),
        "started_at": _now(state), "finished_at": datetime.now(timezone.utc).replace(tzinfo=None),
        "status": "done", "n_games": len(state.get("game_ids", [])), "n_lines": state.get("n_lines", 0),
        "n_predictions": state.get("n_predictions", 0), "n_bets": len(state.get("bet_ids", [])),
        "report_path": str(path), "notes": "; ".join(state.get("notes", []))}]))
    return {"report_path": str(path)}
