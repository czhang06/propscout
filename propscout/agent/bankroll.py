"""Virtual bankroll ledger for paper bets (units, not money)."""
from __future__ import annotations

from datetime import datetime, timezone

import duckdb


def _now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def ensure_started(con: duckdb.DuckDBPyConnection, start: float) -> None:
    if con.execute("SELECT count(*) FROM bankroll_ledger").fetchall()[0][0] == 0:
        con.execute("INSERT INTO bankroll_ledger VALUES (?, 'start', NULL, ?, ?, 'virtual bankroll (units)')",
                    [_now(), start, start])


def balance(con: duckdb.DuckDBPyConnection) -> float:
    r = (con.execute("SELECT balance FROM bankroll_ledger ORDER BY ts DESC, rowid DESC LIMIT 1").fetchall() or [None])[0]
    return float(r[0]) if r else 0.0


def open_exposure(con: duckdb.DuckDBPyConnection) -> float:
    return float(con.execute("SELECT coalesce(sum(stake), 0) FROM paper_bets "
                             "WHERE status = 'open' AND NOT dry_run").fetchall()[0][0])


def staked_on(con: duckdb.DuckDBPyConnection, slate_date) -> float:
    return float(con.execute("""SELECT coalesce(sum(b.stake), 0) FROM paper_bets b JOIN games g USING (game_id)
                                WHERE g.game_date = ? AND NOT b.dry_run""", [slate_date]).fetchall()[0][0])


def post(con: duckdb.DuckDBPyConnection, event: str, bet_id: str | None, amount: float, note: str = "") -> float:
    new = balance(con) + amount
    con.execute("INSERT INTO bankroll_ledger VALUES (?, ?, ?, ?, ?, ?)", [_now(), event, bet_id, amount, new, note])
    return new
