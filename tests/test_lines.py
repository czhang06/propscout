from datetime import datetime

import pandas as pd

from propscout import db
from propscout.ingest import lines


def sel(side, odds, line=17.5, player="Landry Shamet", book="fanduel", main=True, **kw):
    return {
        "sportsbook": book, "event_id": "nba_heat_knicks_2026-11-27_b3",
        "event_start_time": "2026-11-28T00:00Z", "home_team": "New York Knicks", "away_team": "Miami Heat",
        "home": {"abbreviation": "NYK"}, "away": {"abbreviation": "MIA"},
        "market_type": "player_points_+_rebounds_+_assists", "selection_type": side,
        "odds_american": odds, "odds_decimal": round(1 + (100 / -odds if odds < 0 else odds / 100), 3),
        "line": line, "player_name": player, "player_id": "basketball_nba_" + player.lower().replace(" ", "_"),
        "is_player_prop": True, "is_live": False, "is_active": True, "is_main_line": main,
        "price_updated_at": "2026-11-26T04:22:05Z", **kw,
    }


SEEN = datetime(2026, 11, 26, 4, 40)


def test_pairs_over_and_under():
    df = lines.pair_selections([sel("over", -125), sel("under", -106)], "sharpapi", SEEN)
    assert len(df) == 1
    r = df.iloc[0]
    assert (r.over_american, r.under_american, r.line, r.player_key) == (-125, -106, 17.5, "landryshamet")
    assert r.start_utc == datetime(2026, 11, 28, 0, 0) and r.home_abbr == "NYK"


def test_drops_live_and_inactive_and_keeps_alt_lines_flagged():
    raw = [sel("over", -125), sel("under", -106), sel("over", 150, line=24.5, main=False),
           sel("over", -110, is_live=True, line=30.5), sel("under", -110, is_active=False, line=31.5)]
    df = lines.pair_selections(raw, "sharpapi", SEEN)
    assert sorted(df.line) == [17.5, 24.5]
    alt = df[df.line == 24.5].iloc[0]
    assert not alt.is_main_line and pd.isna(alt.under_american)


class FakeSource:
    name = "fake"
    requests_made = 1
    remaining = 11

    def __init__(self, raw):
        self.raw = raw

    def fetch(self, markets):
        return self.raw


def test_open_and_close_views(con):
    def snap(over, under, seen, line=17.5):
        df = lines.pair_selections([sel("over", over, line=line), sel("under", under, line=line)], "fake", seen)
        df["run_label"] = "t"
        db.upsert(con, "prop_lines", df)

    snap(-115, -105, datetime(2026, 11, 27, 14, 0))             # open
    snap(-125, -106, datetime(2026, 11, 27, 22, 55))
    snap(-140, 110, datetime(2026, 11, 27, 23, 50), line=18.5)  # last before tip = close
    snap(-200, 150, datetime(2026, 11, 28, 0, 5), line=18.5)    # after tip: ignored
    o = con.execute("SELECT line, over_american FROM prop_open").fetchall()
    c = con.execute("SELECT line, over_american FROM prop_close").fetchall()
    assert o == [(17.5, -115)] and c == [(18.5, -140)]


def test_log_lines_records_usage(con):
    n = lines.log_lines(con, FakeSource([sel("over", -125), sel("under", -106)]), run_label="open")
    assert n == 1
    assert con.execute("SELECT source, requests, units, remaining FROM api_usage").fetchall() == [("fake", 1, 1, 11)]
