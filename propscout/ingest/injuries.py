"""Official NBA injury report: find the report in force at a cutoff, parse it, store it.

Reports are PDFs at ak-static.cms.nba.com. Two URL formats exist:
  old (to late 2025): Injury-Report_2022-01-10_05PM.pdf     (hourly)
  new:                Injury-Report_2026-11-25_05_00PM.pdf  (every 15 minutes)
For leakage safety we only ever use a report whose *printed* time is at or
before the cutoff, and we store both the printed time and when we fetched it.
"""
from __future__ import annotations

import io
import logging
import re
from datetime import datetime, timedelta, timezone

import duckdb
import pandas as pd
import pdfplumber
import requests
from nba_api.stats.static import teams as static_teams

from .. import config, db
from ..names import player_key
from .http import DiskCache, RateLimiter

log = logging.getLogger(__name__)

BASE = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_"
STATUSES = ("Out", "Doubtful", "Questionable", "Probable", "Available")
CDN_LIMITER = RateLimiter(min_interval=0.3, jitter=0.2)
CACHE = DiskCache()
_session = requests.Session()
_session.headers["User-Agent"] = "Mozilla/5.0 (propscout research)"

# --------------------------------------------------------------------------- URLs


def _ampm(t: datetime) -> tuple[int, str]:
    h = t.hour % 12 or 12
    return h, ("AM" if t.hour < 12 else "PM")


def report_url(t_et: datetime, fmt: str) -> str:
    h, ap = _ampm(t_et)
    if fmt == "new":
        return f"{BASE}{t_et:%Y-%m-%d}_{h:02d}_{t_et.minute:02d}{ap}.pdf"
    return f"{BASE}{t_et:%Y-%m-%d}_{h:02d}{ap}.pdf"


def candidate_urls(cutoff_et: datetime, lookback_hours: int = 12):
    """Report URLs that could be in force at cutoff_et, newest first."""
    t = cutoff_et.replace(second=0, microsecond=0, minute=cutoff_et.minute - cutoff_et.minute % 15)
    end = cutoff_et - timedelta(hours=lookback_hours)
    while t >= end:
        yield report_url(t, "new")
        if t.minute == 0:
            yield report_url(t, "old")
        t -= timedelta(minutes=15)


def _fetch_pdf(url: str) -> bytes | None:
    CDN_LIMITER.wait()
    r = _session.get(url, timeout=30)
    if r.status_code in (403, 404):
        return None
    r.raise_for_status()
    if not r.content.startswith(b"%PDF"):
        return None
    return r.content


def get_pdf(url: str, url_time_et: datetime | None = None) -> bytes | None:
    # Misses for times well in the past are permanent; recent ones may still be published.
    old = url_time_et is not None and datetime.now(config.ET) - url_time_et > timedelta(hours=3)
    return CACHE.get_bytes("injury_pdf", {"url": url}, lambda: _fetch_pdf(url),
                           ttl=None if old else 120)


# --------------------------------------------------------------------------- parsing

_TEAMS = sorted(static_teams.get_teams(), key=lambda t: -len(t["nickname"]))
_TITLE = re.compile(r"Injury Report:\s*(\d{2}/\d{2}/\d{2})\s+(\d{1,2}:\d{2})\s*([AP]M)")
_PAGE = re.compile(r"^Page\s*\d+\s*of\s*\d+$", re.I)


def team_abbr(team_text: str) -> str | None:
    s = re.sub(r"[^a-z0-9]", "", team_text.lower())
    for t in _TEAMS:  # longest nickname first, so 'hornets' wins over 'nets'
        if re.sub(r"[^a-z0-9]", "", t["nickname"].lower()) in s:
            return t["abbreviation"]
    return None


def _header_columns(words: list[dict]) -> list[tuple[str, float]]:
    cols: list[tuple[str, float]] = []
    seen_game = 0
    for w in sorted(words, key=lambda w: w["x0"]):
        txt = w["text"]
        if txt.startswith("Game"):
            cols.append(("date" if seen_game == 0 else "time", w["x0"]))
            seen_game += 1
        elif txt.startswith("Matchup"):
            cols.append(("matchup", w["x0"]))
        elif txt == "Team":
            cols.append(("team", w["x0"]))
        elif txt.startswith("Player"):
            cols.append(("player", w["x0"]))
        elif txt.startswith("Current"):
            cols.append(("status", w["x0"]))
        elif txt.startswith("Reason"):
            cols.append(("reason", w["x0"]))
    return cols


def _lines(words: list[dict], tol: float = 2.5) -> list[tuple[float, list[dict]]]:
    out: list[tuple[float, list[dict]]] = []
    for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if out and abs(out[-1][0] - w["top"]) <= tol:
            out[-1][1].append(w)
        else:
            out.append((w["top"], [w]))
    return out


def _split_status(player: str, status: str) -> tuple[str, str]:
    """Guard against a status word that landed in the player column (or vice versa)."""
    if not status:
        for s in STATUSES:
            if player.endswith(" " + s) or player == s:
                return player[: -len(s)].strip(), s
    return player, status


def parse_report(pdf_bytes: bytes) -> tuple[datetime | None, list[dict]]:
    """Returns (printed report time in ET, rows). Rows carry game/team context forward."""
    report_et = None
    rows: list[dict] = []
    ctx = {"date": None, "time": None, "matchup": None, "team": None}
    cols: list[tuple[str, float]] = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            words = page.extract_words(x_tolerance=1.5, y_tolerance=2)
            lines = _lines(words)
            anchors: list[dict] = []
            orphans: list[tuple[float, str]] = []
            # Later pages may not repeat the header; then every line is data.
            header_top = -1.0
            for top, ws in lines:
                text = " ".join(w["text"] for w in ws)
                if _TITLE.search(text):
                    if report_et is None:
                        m = _TITLE.search(text)
                        report_et = datetime.strptime(f"{m[1]} {m[2]} {m[3]}", "%m/%d/%y %I:%M %p")
                    continue
                if any(w["text"].startswith("Matchup") for w in ws):
                    cols = _header_columns(ws) or cols
                    header_top = top
                    continue
                if not cols or top <= header_top or _PAGE.match(text.replace(" ", "")):
                    continue
                cells: dict[str, list[str]] = {}
                for w in ws:
                    name = cols[0][0]
                    for cname, x in cols:
                        if w["x0"] + 4 >= x:
                            name = cname
                    cells.setdefault(name, []).append(w["text"])
                cell = {k: " ".join(v) for k, v in cells.items()}
                for k in ("date", "time", "matchup", "team"):
                    if cell.get(k):
                        ctx[k] = cell[k]
                player, status = _split_status(cell.get("player", ""), cell.get("status", ""))
                reason = cell.get("reason", "")
                not_submitted = "NOT YET SUBMITTED" in text.upper().replace(" ", " ")
                if player or status or not_submitted:
                    anchors.append({"top": top, **ctx, "player": player, "status": status,
                                    "reason_parts": [(top, reason)] if reason else [],
                                    "not_submitted": not_submitted})
                elif reason:
                    orphans.append((top, reason))
            # Wrapped reasons are centred around the row: attach each fragment to the
            # nearest row, preferring rows whose own line had no reason text.
            for top, frag in orphans:
                if not anchors:
                    continue
                best = min(anchors, key=lambda a: abs(a["top"] - top) - (3 if not a["reason_parts"] or
                                                                          a.get("_wrapped") else 0))
                best["_wrapped"] = True
                best["reason_parts"].append((top, frag))
            rows.extend(anchors)
    out = []
    for a in rows:
        reason = " ".join(t for _, t in sorted(a["reason_parts"]))
        matchup = (a["matchup"] or "").replace(" ", "")
        out.append({
            "game_date": datetime.strptime(a["date"], "%m/%d/%Y").date() if a["date"] else None,
            "matchup": matchup,
            "team_abbr": team_abbr(a["team"] or ""),
            "player_name": a["player"] or None,
            "status": a["status"] or ("Not Yet Submitted" if a["not_submitted"] else None),
            "reason": reason or None,
        })
    return report_et, out


# --------------------------------------------------------------------------- ingest


def _store(con: duckdb.DuckDBPyConnection, url: str, report_et: datetime, rows: list[dict]) -> None:
    report_utc = report_et.replace(tzinfo=config.ET).astimezone(timezone.utc).replace(tzinfo=None)
    con.execute("DELETE FROM injury_status WHERE report_url = ?", [url])
    df = pd.DataFrame(rows)
    if not df.empty:
        df["player_key"] = df["player_name"].map(lambda n: player_key(n) if isinstance(n, str) and n else None)
        df["report_url"] = url
        df["report_utc"] = report_utc
        db.insert(con, "injury_status", df[["report_url", "report_utc", "game_date", "matchup", "team_abbr",
                                            "player_name", "player_key", "status", "reason"]])
    db.upsert(con, "injury_reports", pd.DataFrame([{
        "report_url": url, "report_et": report_et, "report_utc": report_utc,
        "fetched_at": datetime.now(timezone.utc).replace(tzinfo=None), "n_rows": len(rows)}]))


def ingest_for_cutoff(con: duckdb.DuckDBPyConnection, cutoff_utc: datetime) -> str | None:
    """Store the latest report printed at or before cutoff_utc. Returns its URL."""
    if cutoff_utc.tzinfo is None:
        cutoff_utc = cutoff_utc.replace(tzinfo=timezone.utc)
    cutoff_et = cutoff_utc.astimezone(config.ET)
    for url in candidate_urls(cutoff_et):
        known = con.execute("SELECT report_et FROM injury_reports WHERE report_url = ?", [url]).fetchone()
        if known:
            if known[0] <= cutoff_et.replace(tzinfo=None):
                return url
            continue
        m = re.search(r"_(\d{4}-\d{2}-\d{2})_(\d{2})(?:_(\d{2}))?([AP]M)\.pdf$", url)
        url_t = datetime.strptime(f"{m[1]} {m[2]}:{m[3] or '00'} {m[4]}", "%Y-%m-%d %I:%M %p").replace(tzinfo=config.ET)
        pdf = get_pdf(url, url_t)
        if pdf is None:
            continue
        report_et, rows = parse_report(pdf)
        if report_et is None:
            log.warning("could not read report time from %s", url)
            continue
        _store(con, url, report_et, rows)
        if report_et <= cutoff_et.replace(tzinfo=None):
            return url
    log.warning("no injury report found before %s", cutoff_et)
    return None


def ingest_history(con: duckdb.DuckDBPyConnection, season: str) -> int:
    """One report per distinct game cutoff (tip - CUTOFF_MINUTES) in a season, up to now."""
    cutoffs = con.execute(f"""
        SELECT DISTINCT tip_utc - INTERVAL {config.CUTOFF_MINUTES} MINUTE AS c
        FROM games WHERE season = ? AND tip_utc < now()::TIMESTAMP ORDER BY c""", [season]).fetchall()
    found = 0
    for i, (c,) in enumerate(cutoffs, 1):
        try:
            found += ingest_for_cutoff(con, c) is not None
        except Exception as e:
            log.error("injury report for cutoff %s failed: %s", c, e)
        if i % 50 == 0:
            log.info("injuries %s: %d/%d cutoffs, %d found", season, i, len(cutoffs), found)
    return found
