"""Per-policy scoreboard: each policy is scored only on its own settled bankroll bets."""
from datetime import date, datetime

import duckdb
import pytest

from propscout.agent import scorer


def test_summary_by_policy_separates_versions_and_skips_dry_runs():
    con = duckdb.connect()
    con.execute("CREATE TABLE games (game_id VARCHAR, game_date DATE)")
    con.execute("""CREATE TABLE paper_bets (game_id VARCHAR, policy_version VARCHAR, dry_run BOOLEAN,
                   placed_at TIMESTAMP, stake DOUBLE, pnl DOUBLE, clv_p DOUBLE, status VARCHAR)""")
    con.executemany("INSERT INTO games VALUES (?, ?)", [("g1", date(2026, 12, 1)), ("g2", date(2026, 12, 2))])
    rows = [("g1", "v2", False, datetime(2026, 12, 1, 18), 10, 9, 0.02, "won"),
            ("g2", "v2", False, datetime(2026, 12, 2, 18), 10, -10, 0.00, "lost"),
            ("g2", "v3-shadow", False, datetime(2026, 12, 2, 18), 5, 4.5, 0.01, "won"),
            ("g2", "v3-shadow", False, datetime(2026, 12, 2, 19), 5, None, None, "open"),
            ("g1", "v2", True, datetime(2026, 12, 1, 18), 99, 90, 0.5, "won")]          # practice run: ignored
    con.executemany("INSERT INTO paper_bets VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
    s = {r["policy_version"]: r for r in scorer.summary_by_policy(con)}
    assert list(s) == ["v2", "v3-shadow"]
    assert (s["v2"]["bets"], s["v2"]["won"], s["v2"]["lost"]) == (2, 1, 1)
    assert s["v2"]["roi"] == pytest.approx(-1 / 20) and s["v2"]["clv"] == pytest.approx(0.01)
    assert s["v3-shadow"]["bets"] == 1 and s["v3-shadow"]["open"] == 1
    assert s["v3-shadow"]["roi"] == pytest.approx(0.9)
