"""Markdown report for each agent run (data/reports/<run_id>.md)."""
from __future__ import annotations

from pathlib import Path

import duckdb

from .. import config
from . import bankroll

REPORT_DIR = config.DATA_DIR / "reports"


def write_run_report(con: duckdb.DuckDBPyConnection, state: dict) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / f"{state['run_id']}.md"
    ids = state.get("bet_ids", [])
    bets = con.execute(f"SELECT * FROM paper_bets WHERE bet_id IN ({','.join('?' * len(ids))}) ORDER BY ev DESC",
                       ids).df() if ids else None
    dry = state.get("run_type") == "dry"
    lines = [f"# PropScout run {state['run_id']}", "",
             f"- Slate: {state['slate_date']} ({len(state.get('game_ids', []))} games not yet tipped)",
             f"- Lines matched: {state.get('n_lines', 0)}, predictions: {state.get('n_predictions', 0)}",
             f"- Paper bets: {len(ids)}{' (dry run: not on the bankroll)' if dry else ''}",
             f"- Virtual bankroll: {bankroll.balance(con):.2f} units, open exposure {bankroll.open_exposure(con):.2f}",
             "", "Paper bets only: simulated stakes used to measure the model, not wagers.", ""]
    if bets is not None and len(bets):
        lines += ["| Player | Bet | Odds | Model P | Market P | Edge | Stake |", "|---|---|---|---|---|---|---|"]
        for b in bets.itertuples():
            lines.append(f"| {b.player_name} | {b.side} {b.line:g} {b.stat} | {b.odds_american:+d} | "
                         f"{b.model_p:.1%} | {b.market_p:.1%} | {b.edge:+.1%} | {b.stake:.2f} |")
        lines += ["", "## Why", ""]
        for b in bets.itertuples():
            lines.append(f"- **{b.player_name} {b.side} {b.line:g} {b.stat}**: {b.explanation or '(no explanation)'}")
    else:
        lines.append("No bets passed the policy on this run.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
