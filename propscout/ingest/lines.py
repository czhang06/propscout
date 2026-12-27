"""Prop line logging. Providers implement LineSource; snapshots go to prop_lines.

Every snapshot is stored with the time we saw it. Opening and closing lines are
derived later (views prop_open / prop_close), never overwritten.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Iterable, Protocol

import duckdb
import pandas as pd
import requests

from .. import config, db
from ..names import player_key
from .http import RateLimiter, retry

log = logging.getLogger(__name__)


class LineSource(Protocol):
    name: str

    def fetch(self, markets: Iterable[str]) -> list[dict]:
        """Raw selection rows (one per over/under price)."""


def _ts(s: str | None) -> datetime | None:
    if not s:
        return None
    return pd.Timestamp(s).tz_convert("UTC").tz_localize(None).to_pydatetime()


class SharpAPISource:
    """sharpapi.io. Free tier: 12 req/min, DraftKings + FanDuel, 60s delay."""

    name = "sharpapi"
    URL = "https://api.sharpapi.io/api/v1/odds"
    PAGE_SIZE = 200  # the documented maximum (the API's default is 50)

    def __init__(self, api_key: str | None = None, min_interval: float = 5.5, main_only: bool | None = None):
        self.session = requests.Session()
        self.session.headers["X-API-Key"] = api_key or config.sharpapi_key()
        self.limiter = RateLimiter(min_interval)
        self.main_only = config.lines_main_only() if main_only is None else main_only
        self.requests_made = 0
        self.remaining: int | None = None

    def _get(self, params: dict) -> dict:
        def call():
            self.limiter.wait()
            r = self.session.get(self.URL, params=params, timeout=30)
            self.requests_made += 1
            rem = r.headers.get("X-Ratelimit-Remaining")
            self.remaining = int(rem) if rem and rem.isdigit() else self.remaining
            if r.status_code == 429:
                raise RuntimeError("rate limited (429)")
            r.raise_for_status()
            return r.json()
        return retry(call, tries=3, base_delay=12, what="sharpapi")

    def fetch(self, markets: Iterable[str]) -> list[dict]:
        """Every page for these markets. With main_only, alternate lines are left out on the server
        and all markets share one query, so there are fewer part-filled pages."""
        rows: list[dict] = []
        base = {"sport": "basketball", "league": "NBA", "limit": self.PAGE_SIZE}
        queries = list(markets)
        if self.main_only:
            base.update(is_main_line="true", is_live="false")
            queries = [",".join(queries)] if queries else []
        for market in queries:
            params = {**base, "market": market}
            seen: set[str] = set()
            while True:
                d = self._get(params)
                rows.extend(d.get("data", []))
                pg = d.get("pagination") or {}
                if not seen and pg.get("warning"):  # e.g. the page size was capped
                    log.warning("%s: %s: %s", self.name, market, pg["warning"])
                if not pg.get("has_more") or not pg.get("next_cursor"):
                    break
                if pg["next_cursor"] in seen:  # would loop until the job is killed
                    log.warning("%s: %s pages repeat; stopping at %d", self.name, market, len(seen) + 1)
                    break
                seen.add(pg["next_cursor"])
                params = {**params, "cursor": pg["next_cursor"]}
        return rows


def pair_selections(raw: list[dict], source: str, seen_at: datetime) -> pd.DataFrame:
    """Collapse over/under selection rows into one row per (book, player, market, line)."""
    keep = [r for r in raw if r.get("is_player_prop") and not r.get("is_live")
            and r.get("is_active", True) and r.get("line") is not None]
    out: dict[tuple, dict] = {}
    for r in keep:
        k = (r["sportsbook"], r["event_id"], r.get("player_id") or r.get("player_name"),
             r["market_type"], float(r["line"]))
        row = out.setdefault(k, {
            "source": source, "book": r["sportsbook"], "event_id": r["event_id"],
            "start_utc": _ts(r.get("event_start_time") or r.get("start_time")),
            "home_team": r.get("home_team"), "away_team": r.get("away_team"),
            "home_abbr": (r.get("home") or {}).get("abbreviation"),
            "away_abbr": (r.get("away") or {}).get("abbreviation"),
            "source_player_id": r.get("player_id") or r.get("player_name"),
            "player_name": r.get("player_name"),
            "player_key": player_key(r.get("player_name") or ""),
            "market": r["market_type"], "line": float(r["line"]),
            "is_main_line": bool(r.get("is_main_line", not r.get("is_alternate_line", False))),
            "over_american": None, "under_american": None,
            "over_decimal": None, "under_decimal": None,
            "price_updated_at": None, "seen_at": seen_at,
        })
        side = (r.get("selection_type") or r.get("selection") or "").lower()
        if side not in ("over", "under"):
            continue
        row[f"{side}_american"] = r.get("odds_american")
        row[f"{side}_decimal"] = r.get("odds_decimal")
        upd = _ts(r.get("price_updated_at"))
        if upd and (row["price_updated_at"] is None or upd > row["price_updated_at"]):
            row["price_updated_at"] = upd
    df = pd.DataFrame(list(out.values()))
    if not df.empty:
        for c in ("over_american", "under_american"):
            df[c] = df[c].astype("Int64")
    return df


def _fill_start(con: duckdb.DuckDBPyConnection, df: pd.DataFrame) -> pd.DataFrame:
    """Start times from our own schedule for rows that came without one: the next meeting of the
    two teams, or one that began in the last 4 hours (SharpAPI announced it will
    drop event_start_time from odds rows on 2027-01-20)."""
    missing = df["start_utc"].isna()
    if not missing.any():
        return df
    from ..eval.market import ABBR_ALIASES
    df = df.copy()
    for i, r in df[missing].drop_duplicates("event_id").iterrows():
        teams = [ABBR_ALIASES.get(t, t) for t in (r["home_abbr"], r["away_abbr"])]
        tip = con.execute("SELECT min(tip_utc) FROM games WHERE home_abbr = ? AND away_abbr = ? AND tip_utc > ?",
                          [*teams, r["seen_at"] - timedelta(hours=4)]).fetchone()[0]
        df.loc[missing & (df["event_id"] == r["event_id"]), "start_utc"] = tip
    left = df.loc[df["start_utc"].isna(), "event_id"].nunique()
    if left:
        log.error("%d events have no start time; their prices can't be used", left)
    df["start_utc"] = pd.to_datetime(df["start_utc"])
    return df


def log_lines(con: duckdb.DuckDBPyConnection, source: LineSource | None = None,
              markets: Iterable[str] = config.PROP_MARKETS, run_label: str = "manual") -> int:
    source = source or SharpAPISource()
    seen_at = datetime.now(timezone.utc).replace(tzinfo=None)
    raw = source.fetch(markets)
    df = pair_selections(raw, source.name, seen_at)
    if not df.empty:
        df = _fill_start(con, df)
        df["run_label"] = run_label
        db.upsert(con, "prop_lines", df)
    db.insert(con, "api_usage", pd.DataFrame([{
        "source": source.name, "ts": seen_at, "requests": getattr(source, "requests_made", None),
        "units": len(df), "remaining": getattr(source, "remaining", None)}]))
    log.info("%s: %d prop lines (%d raw selections) [%s]", source.name, len(df), len(raw), run_label)
    return len(df)
