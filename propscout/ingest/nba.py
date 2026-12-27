"""stats.nba.com ingest via nba_api: schedule, player/team game logs, starters.

Every call goes through one rate limiter and the disk cache. Finished seasons are
cached forever; the current season is refreshed after a few hours.
"""
from __future__ import annotations

import logging
from datetime import date, datetime, timezone
from io import StringIO

import duckdb
import pandas as pd
from nba_api.stats.endpoints import boxscoretraditionalv3, leaguegamelog, scheduleleaguev2
from nba_api.stats.library.http import NBAStatsHTTP

from .. import config, db
from ..names import player_key
from .http import DiskCache, RateLimiter, retry

log = logging.getLogger(__name__)

# From cloud IPs (the Oracle VM), stats.nba.com silently drops requests whose TLS
# handshake doesn't look like a browser's: python-requests times out even with
# nba_api's headers, while the same request with a Chrome TLS fingerprint answers in
# under a second. curl_cffi's Session is requests-compatible, so nba_api uses it as is.
try:
    from curl_cffi import requests as _cffi

    NBAStatsHTTP.set_session(_cffi.Session(impersonate="chrome"))
except ImportError:  # pragma: no cover - plain requests still works from home IPs
    log.warning("curl_cffi not installed; stats.nba.com may time out from cloud IPs")

NBA_LIMITER = RateLimiter(min_interval=0.8, jitter=0.6)
CACHE = DiskCache()
CURRENT_TTL = 3 * 3600
MAX_FAILURES = 3  # box scores in a row before ingest_starters stops for the night
KEEP_GAME_PREFIXES = ("002", "004", "005")  # regular season, playoffs, play-in


def _ttl(season: str) -> float | None:
    return CURRENT_TTL if season == config.season_for(date.today()) else None


def _frame(endpoint_cls, ttl: float | None, frame_idx: int = 0, **params) -> pd.DataFrame:
    """Call an nba_api endpoint (rate limited, retried, cached) and return one result frame."""

    def fetch():
        def call():
            NBA_LIMITER.wait()
            ep = endpoint_cls(timeout=60, **params)
            return ep.get_data_frames()[frame_idx].to_json(orient="split", date_format="iso")
        return retry(call, what=endpoint_cls.__name__)

    key = {"endpoint": endpoint_cls.__name__, "frame": frame_idx, **params}
    raw = CACHE.get_json("nba", key, fetch, ttl)
    return pd.read_json(StringIO(raw), orient="split", dtype=False)


def _split_matchup(matchup: str) -> tuple[bool, str]:
    """'MIA vs. PHI' -> (home, 'PHI'); 'MIA @ PHI' -> (away, 'PHI')."""
    return (" vs. " in matchup), matchup.split()[-1]


def _game_logs(season: str, kind: str, season_type: str) -> pd.DataFrame:
    df = _frame(leaguegamelog.LeagueGameLog, _ttl(season), season=season,
                season_type_all_star=season_type, player_or_team_abbreviation=kind)
    if df.empty:
        return df
    df = df[df["GAME_ID"].astype(str).str.zfill(10).str[:3].isin(KEEP_GAME_PREFIXES)].copy()
    df["GAME_ID"] = df["GAME_ID"].astype(str).str.zfill(10)
    home_opp = df["MATCHUP"].map(_split_matchup)
    df["is_home"] = home_opp.str[0]
    df["opp_abbr"] = home_opp.str[1]
    df["season"] = season
    df["season_type"] = season_type
    df["game_date"] = pd.to_datetime(df["GAME_DATE"]).dt.date
    return df


_STAT_COLS = {
    "MIN": "min", "PTS": "pts", "FGM": "fgm", "FGA": "fga", "FG3M": "fg3m", "FG3A": "fg3a",
    "FTM": "ftm", "FTA": "fta", "OREB": "oreb", "DREB": "dreb", "REB": "reb", "AST": "ast",
    "STL": "stl", "BLK": "blk", "TOV": "tov", "PF": "pf",
}


def _drop_unfinished(con: duckdb.DuckDBPyConnection, df: pd.DataFrame) -> pd.DataFrame:
    """Game logs include games in progress; keep only games the schedule marks final (3)."""
    if df.empty:
        return df
    unfinished = {g for (g,) in con.execute("SELECT game_id FROM games WHERE game_status <> 3").fetchall()}
    return df[~df["GAME_ID"].isin(unfinished)]


def ingest_season_logs(con: duckdb.DuckDBPyConnection, season: str) -> dict[str, int]:
    """Requires the season's schedule (ingest_schedule) to be loaded first."""
    counts = {"player_games": 0, "team_games": 0}
    for table in ("player_games", "team_games"):  # remove partial rows stored earlier
        con.execute(f"DELETE FROM {table} WHERE game_id IN (SELECT game_id FROM games WHERE game_status <> 3)")
    for st in config.SEASON_TYPES:
        p = _drop_unfinished(con, _game_logs(season, "P", st))
        if not p.empty:
            out = p.rename(columns={**_STAT_COLS, "GAME_ID": "game_id", "PLAYER_ID": "player_id",
                                    "PLAYER_NAME": "player_name", "TEAM_ID": "team_id",
                                    "TEAM_ABBREVIATION": "team_abbr", "PLUS_MINUS": "plus_minus"})
            out["player_key"] = out["player_name"].map(player_key)
            out["min"] = pd.to_numeric(out["min"], errors="coerce")
            cols = ["game_id", "player_id", "season", "season_type", "game_date", "player_name",
                    "player_key", "team_id", "team_abbr", "opp_abbr", "is_home", "min", "pts", "reb",
                    "ast", "stl", "blk", "tov", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb",
                    "dreb", "pf", "plus_minus"]
            counts["player_games"] += db.upsert(con, "player_games", out[cols])
        t = _drop_unfinished(con, _game_logs(season, "T", st))
        if not t.empty:
            out = t.rename(columns={**_STAT_COLS, "GAME_ID": "game_id", "TEAM_ID": "team_id",
                                    "TEAM_ABBREVIATION": "team_abbr"})
            out["min"] = pd.to_numeric(out["min"], errors="coerce")
            out["poss"] = out["fga"] - out["oreb"] + out["tov"] + 0.44 * out["fta"]
            cols = ["game_id", "team_id", "season", "season_type", "game_date", "team_abbr",
                    "opp_abbr", "is_home", "min", "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
                    "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf", "poss"]
            counts["team_games"] += db.upsert(con, "team_games", out[cols])
    log.info("%s: %s", season, counts)
    return counts


def ingest_schedule(con: duckdb.DuckDBPyConnection, season: str, ttl: float | None = 1800) -> int:
    df = _frame(scheduleleaguev2.ScheduleLeagueV2, ttl if season == config.season_for(date.today()) else None,
                season=season)
    if df.empty:
        return 0
    df = df[df["gameId"].astype(str).str[:3].isin(KEEP_GAME_PREFIXES)].copy()
    tip = pd.to_datetime(df["gameDateTimeUTC"], utc=True, errors="coerce")
    out = pd.DataFrame({
        "game_id": df["gameId"].astype(str),
        "season": season,
        "game_date": pd.to_datetime(df["gameDateEst"]).dt.date,
        "tip_utc": tip.dt.tz_localize(None),
        "home_abbr": df["homeTeam_teamTricode"],
        "away_abbr": df["awayTeam_teamTricode"],
        "game_status": pd.to_numeric(df["gameStatus"], errors="coerce").astype("Int64"),
        "updated_at": datetime.now(timezone.utc).replace(tzinfo=None),
    })
    out = out[out["home_abbr"].notna() & (out["home_abbr"] != "")]
    return db.upsert(con, "games", out)


class NoBoxScore(Exception):
    """stats.nba.com answered, but without players. Not an outage."""


def _starters_for_game(game_id: str) -> pd.DataFrame:
    def has_players(raw: dict) -> bool:
        bs = raw.get("boxScoreTraditional") or {}
        return any((bs.get(side) or {}).get("players") for side in ("homeTeam", "awayTeam"))

    def fetch():
        def call():
            NBA_LIMITER.wait()
            return boxscoretraditionalv3.BoxScoreTraditionalV3(game_id=game_id, timeout=60).get_dict()
        data = retry(call, what=f"boxscore {game_id}")
        if not has_players(data):
            raise NoBoxScore(game_id)  # raised here so the empty answer isn't cached
        return data

    raw = CACHE.get_json("boxscore", {"game_id": game_id}, fetch, ttl=None)
    if not has_players(raw):
        raise NoBoxScore(game_id)
    rows = []
    bs = raw["boxScoreTraditional"]
    for side in ("homeTeam", "awayTeam"):
        for p in (bs.get(side) or {}).get("players") or []:
            pos = (p.get("position") or "").strip()
            rows.append({"game_id": game_id, "player_id": int(p["personId"]),
                         "starter": bool(pos), "start_position": pos or None,
                         "dnp_comment": (p.get("comment") or "").strip() or None})
    return pd.DataFrame(rows)


def ingest_starters(con: duckdb.DuckDBPyConnection, season: str, max_games: int | None = None) -> int:
    """Starter flags from per-game box scores. Resumable: skips games already stored. Gives up after
    a few failures in a row, so an outage can't hold up the nightly job; the next run catches up."""
    todo = con.execute("""
        SELECT DISTINCT game_id FROM player_games
        WHERE season = ? AND game_id NOT IN (SELECT DISTINCT game_id FROM player_starts)
        ORDER BY game_id""", [season]).fetchall()
    todo = [g for (g,) in todo][:max_games]
    n = failed = 0
    for i, gid in enumerate(todo, 1):
        try:
            n += db.upsert(con, "player_starts", _starters_for_game(gid))
            failed = 0
        except NoBoxScore:  # says nothing about the other games; a new empty answer isn't cached, so it is asked again
            log.warning("starters %s: the box score has no players yet", gid)
        except Exception as e:
            log.error("starters %s failed: %s", gid, e)
            failed += 1
            if failed == MAX_FAILURES:
                log.error("starters: %d failures in a row, stopping at %d of %d games", failed, i, len(todo))
                break
        if i % 50 == 0:
            log.info("starters %s: %d/%d games", season, i, len(todo))
    return n
