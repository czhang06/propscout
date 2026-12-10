"""The Today page's "next pick run" needs upcoming tips even when the newest run was an earlier slate."""
from datetime import datetime, timedelta, timezone

import duckdb

from propscout.export import upcoming_tips


def test_upcoming_tips_only_future_unfinished_games_grouped_by_tip():
    con = duckdb.connect()
    con.execute("CREATE TABLE games (game_id VARCHAR, tip_utc TIMESTAMP, game_status INTEGER)")
    now = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)
    rows = [("past", now - timedelta(hours=3), 3),
            ("a", now + timedelta(hours=5), 1), ("b", now + timedelta(hours=5), 1),
            ("c", now + timedelta(hours=8), 1),
            ("far", now + timedelta(days=9), 1)]
    con.executemany("INSERT INTO games VALUES (?, ?, ?)", rows)
    up = upcoming_tips(con)
    assert [u["games"] for u in up] == [2, 1]
    assert up[0]["tip_utc"] == now + timedelta(hours=5)
