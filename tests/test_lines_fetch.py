"""SharpAPISource paging against a fake API that follows the documented limit/cursor/filter rules."""
import logging

import pytest

from propscout import config
from propscout.ingest import lines


class FakeResponse:
    status_code = 200
    headers = {"X-Ratelimit-Remaining": "7"}

    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


class FakeAPI:
    """limit defaults to 50 and is capped (with a warning) at max_limit; market is comma-separated."""

    def __init__(self, rows, max_limit=200):
        self.rows, self.max_limit, self.calls = rows, max_limit, []

    def get(self, url, params, timeout):
        self.calls.append(dict(params))
        rows = [r for r in self.rows if r["market_type"] in params["market"].split(",")]
        for f in ("is_main_line", "is_live"):
            if f in params:
                rows = [r for r in rows if r[f] == (params[f] == "true")]
        asked = int(params.get("limit", 50))
        limit = min(asked, self.max_limit)
        start = int(params.get("cursor", 0))
        more = start + limit < len(rows)
        pg = {"limit": limit, "has_more": more, "next_cursor": str(start + limit) if more else None}
        if asked > limit:
            pg["warning"] = f"limit capped at {limit}"
        return FakeResponse({"data": rows[start:start + limit], "pagination": pg})


def board():
    """Per market: 30 main lines (two-sided), 470 one-sided alternates, 5 live rows."""
    rows = []
    for m in config.PROP_MARKETS:
        def add(n, side, main, live=False):
            rows.append({"id": len(rows), "market_type": m, "sportsbook": "fanduel", "event_id": "e",
                         "player_name": f"P {n}", "player_id": f"p{n}", "line": 10.5 if main else 11.5 + n,
                         "selection_type": side, "odds_american": -110, "odds_decimal": 1.909,
                         "is_player_prop": True, "is_main_line": main, "is_live": live})
        for n in range(30):
            add(n, "over", True)
            add(n, "under", True)
        for n in range(470):
            add(n, "over", False)
        for n in range(5):
            add(n, "over", True, live=True)
    return rows


def source(api, **kw):
    src = lines.SharpAPISource(api_key="x", min_interval=0, **kw)
    src.session = api
    return src


@pytest.fixture(autouse=True)
def no_env(monkeypatch):
    monkeypatch.delenv("PROPSCOUT_LINES_MAIN_ONLY", raising=False)


def test_default_asks_for_full_pages_and_gets_every_row():
    api = FakeAPI(board())
    src = source(api)
    got = src.fetch(config.PROP_MARKETS)
    assert [r["id"] for r in got] == [r["id"] for r in api.rows]  # nothing lost or repeated
    assert src.requests_made == len(api.calls) == 4 * 3           # 535 rows a market; 11 pages each at 50
    assert {c["limit"] for c in api.calls} == {200}
    assert not any("is_main_line" in c or "is_live" in c for c in api.calls)
    assert [c["market"] for c in api.calls[::3]] == list(config.PROP_MARKETS)


def test_a_lower_cap_is_logged_and_still_returns_every_row(caplog):
    api = FakeAPI(board(), max_limit=50)
    with caplog.at_level(logging.WARNING):
        got = source(api).fetch(config.PROP_MARKETS[:1])
    assert len(got) == 535 and len(api.calls) == 11
    assert caplog.text.count("limit capped at 50") == 1


def test_main_only_keeps_exactly_the_main_lines_the_full_fetch_would_store():
    api = FakeAPI(board())
    src = source(api, main_only=True)
    lean = src.fetch(config.PROP_MARKETS)
    assert src.requests_made == 2  # 240 rows in one query
    assert {c["market"] for c in api.calls} == {",".join(config.PROP_MARKETS)}
    seen = lines.datetime(2026, 12, 10, 23, 20)
    full = lines.pair_selections(source(FakeAPI(board())).fetch(config.PROP_MARKETS), "sharpapi", seen)
    want = full[full["is_main_line"]].reset_index(drop=True)
    got = lines.pair_selections(lean, "sharpapi", seen)
    assert len(got) == 120 and got.equals(want)


@pytest.mark.parametrize("value, on", [("", False), ("0", False), ("1", True), ("true", True)])
def test_main_only_is_off_unless_the_setting_is_on(monkeypatch, value, on):
    monkeypatch.setenv("PROPSCOUT_LINES_MAIN_ONLY", value)
    assert source(FakeAPI([])).main_only is on


def test_no_markets_makes_no_request():
    api = FakeAPI(board())
    assert source(api, main_only=True).fetch([]) == [] and api.calls == []
