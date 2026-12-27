import subprocess
import sys
from datetime import datetime, timedelta

import pandas as pd

from propscout import db
from propscout.ingest import nba
from propscout.tick import due_actions

TIP = datetime(2026, 11, 28, 0, 30)  # 7:30 PM ET


def _games(con, *tips, status=1):
    df = pd.DataFrame([{"game_id": f"00226{i:05d}", "season": "2026-27", "game_date": t.date(), "tip_utc": t,
                        "home_abbr": "NYK", "away_abbr": "MIA", "game_status": status, "updated_at": t}
                       for i, t in enumerate(tips)])
    db.upsert(con, "games", df)


def kinds(due):
    return [k for k, _ in due]


def test_pick_window_is_before_cutoff(con):
    _games(con, TIP)
    assert "pick" not in kinds(due_actions(con, TIP - timedelta(minutes=80)))
    assert "pick" in kinds(due_actions(con, TIP - timedelta(minutes=70)))
    assert "pick" in kinds(due_actions(con, TIP - timedelta(minutes=45)))      # a slow tick used up the window
    assert "pick" not in kinds(due_actions(con, TIP - timedelta(minutes=40)))  # the run could end after tip-off


def test_close_window_and_dedupe(con):
    _games(con, TIP, TIP)  # two games, same tip: one key
    now = TIP - timedelta(minutes=15)
    due = [d for d in due_actions(con, now) if d[0] == "close"]
    assert len(due) == 1
    con.execute("INSERT INTO tick_log VALUES ('close', ?, ?)", [due[0][1], now])
    assert "close" not in kinds(due_actions(con, TIP - timedelta(minutes=8)))


def test_open_and_logs_once_per_et_day(con):
    morning = datetime(2026, 11, 27, 14, 30)  # 9:30 AM ET
    assert {"logs", "open"} <= set(kinds(due_actions(con, morning)))
    early = datetime(2026, 11, 27, 9, 0)  # 4:00 AM ET
    assert not {"logs", "open"} & set(kinds(due_actions(con, early)))


def test_unfinished_games_are_dropped(con):
    _games(con, TIP, status=2)
    df = pd.DataFrame({"GAME_ID": ["0022600000", "0022600999"], "x": [1, 2]})
    assert list(nba._drop_unfinished(con, df).GAME_ID) == ["0022600999"]


def test_pace_view(con):
    rows = []
    for team, opp, poss in (("NYK", "MIA", 100.0), ("MIA", "NYK", 102.0)):
        rows.append({"game_id": "g1", "team_id": hash(team) % 1000, "team_abbr": team, "opp_abbr": opp,
                     "min": 265.0, "poss": poss})  # one overtime
    db.upsert(con, "team_games", pd.DataFrame(rows))
    pace = con.execute("SELECT pace FROM team_game_pace").fetchall()
    assert all(abs(p - 48 * 101 / 53) < 1e-9 for (p,) in pace)


def test_matchup_parsing():
    assert nba._split_matchup("MIA vs. PHI") == (True, "PHI")
    assert nba._split_matchup("MIA @ PHI") == (False, "PHI")


def test_a_tick_with_nothing_due_does_not_load_the_model_code():
    code = ("import sys; from datetime import datetime; from propscout import db, tick; "
            "tick.nba.ingest_schedule = lambda *a, **k: 0; "
            "tick.run_tick(db.connect(':memory:'), datetime(2026, 12, 20, 8, 0)); "
            "print([m for m in ('scipy.stats', 'sklearn', 'lightgbm', 'anthropic') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
