"""The player page takes the last prediction per stat as "latest", so the export must put it last."""
from datetime import date, datetime

import duckdb

from propscout.export import player_predictions


def test_newest_slate_comes_last_and_only_the_newest_price_per_prop_is_kept():
    con = duckdb.connect()
    con.execute("CREATE TABLE agent_runs (run_id VARCHAR, slate_date DATE)")
    con.execute("CREATE TABLE predictions (run_id VARCHAR, game_id VARCHAR, player_id BIGINT, stat VARCHAR, line DOUBLE, seen_at TIMESTAMP)")
    con.executemany("INSERT INTO agent_runs VALUES (?, ?)",
                    [("new", date(2026, 12, 23)), ("old", date(2026, 12, 6)), ("old2", date(2026, 12, 6))])
    con.executemany("INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?)", [
        ("new", "g9", 1, "reb", 10.5, datetime(2026, 12, 23, 16)),
        ("old", "g1", 1, "reb", 12.5, datetime(2026, 12, 6, 15)),
        ("old2", "g1", 1, "reb", 11.5, datetime(2026, 12, 6, 23)),
        ("new", "g8", 2, "reb", 4.5, datetime(2026, 12, 23, 16)),
        ("old", "g0", 2, "reb", 5.5, datetime(2026, 12, 6, 15)),
    ])
    p = player_predictions(con)
    assert p[p.player_id == 1]["line"].tolist() == [11.5, 10.5]
    assert p[p.player_id == 2]["line"].tolist() == [5.5, 4.5]
