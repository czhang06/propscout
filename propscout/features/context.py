"""Game context (rest, travel, season phase) and team / opponent rates (pace, defence).

Works on a team-game frame built from the *schedule* (known in advance), with box
score stats attached only for games before as_of. Team rates are shifted by one
team-game, so a game never sees its own result.
"""
from __future__ import annotations

from datetime import date

import duckdb
import numpy as np
import pandas as pd

from .arenas import ARENAS, HIGH_ALTITUDE
from .base import ewm, safe_div, shift

PER100 = ["pts", "reb", "ast", "fg3a", "fta", "tov", "oreb", "stl", "blk"]


def team_schedule(con: duckdb.DuckDBPyConnection, as_of: date | None = None) -> pd.DataFrame:
    own = ", ".join(f"t.{c} AS own_{c}" for c in PER100)
    opp = ", ".join(f"o.{c} AS allowed_{c}" for c in PER100)
    df = con.execute(f"""
        WITH s AS (
            SELECT game_id, season, game_date, tip_utc, home_abbr AS team_abbr, away_abbr AS opp_abbr,
                   TRUE AS is_home, home_abbr AS venue FROM games
            UNION ALL
            SELECT game_id, season, game_date, tip_utc, away_abbr, home_abbr, FALSE, home_abbr FROM games),
        box AS (
            SELECT t.game_id, t.team_abbr, t.poss, o.poss AS opp_poss, t.min, {own}, {opp}
            FROM team_games t JOIN team_games o ON o.game_id = t.game_id AND o.team_id <> t.team_id
            WHERE ?::DATE IS NULL OR t.game_date < ?::DATE)
        SELECT s.*, box.* EXCLUDE (game_id, team_abbr)
        FROM s LEFT JOIN box USING (game_id, team_abbr)
    """, [as_of, as_of]).df()
    df["game_date"] = pd.to_datetime(df["game_date"])
    return df.sort_values(["team_abbr", "tip_utc"]).reset_index(drop=True)


def _haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def team_context(sched: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Per team-game: schedule/travel features and pre-game team rates."""
    s = sched.copy()
    keys = s["team_abbr"]
    g = s.groupby("team_abbr", sort=False)
    prev_date = g["game_date"].shift(1)
    s["rest_days"] = (s["game_date"] - prev_date).dt.days.clip(upper=10).fillna(10)
    s["b2b"] = (s["rest_days"] == 1).astype(int)
    s["one"] = 1.0
    last4, last7 = [], []
    for _, grp in s.groupby("team_abbr", sort=False):
        r = grp.set_index("game_date")["one"]
        last4.append(pd.Series(r.rolling("4D").sum().values, index=grp.index))
        last7.append(pd.Series(r.rolling("7D").sum().values, index=grp.index))
    s["games_in_4d"] = pd.concat(last4)  # including this game; 3 means 3-in-4
    s["three_in_four"] = (s["games_in_4d"] >= 3).astype(int)
    s["games_prev_7d"] = pd.concat(last7) - 1

    coords = s["venue"].map(ARENAS)
    lat, lon = coords.str[0], coords.str[1]
    tz = coords.str[2]
    prev_lat, prev_lon, prev_tz = (g_.shift(1) for g_ in (lat.groupby(keys), lon.groupby(keys), tz.groupby(keys)))
    s["travel_km"] = _haversine_km(prev_lat, prev_lon, lat, lon).fillna(0)
    s["tz_shift"] = (tz - prev_tz).fillna(0)
    s["altitude"] = s["venue"].isin(HIGH_ALTITUDE).astype(int)
    s["tip_local_hour"] = (s["tip_utc"].dt.hour + s["tip_utc"].dt.minute / 60 + tz) % 24
    s["team_game_no"] = s.groupby(["team_abbr", "season"], sort=False).cumcount() + 1
    s["month"] = s["game_date"].dt.month
    ctx_cols = ["rest_days", "b2b", "games_in_4d", "three_in_four", "games_prev_7d", "travel_km", "tz_shift",
                "altitude", "tip_local_hour", "team_game_no", "month"]

    # Team rates per 100 possessions (pace-adjusted), shifted one team-game.
    rates = pd.DataFrame(index=s.index)
    with np.errstate(divide="ignore", invalid="ignore"):
        rates["pace"] = 48.0 * ((s["poss"] + s["opp_poss"]) / 2.0) / (s["min"] / 5.0)
        for c in PER100:
            rates[f"own_{c}100"] = safe_div(s[f"own_{c}"] * 100, s["poss"])
            rates[f"allowed_{c}100"] = safe_div(s[f"allowed_{c}"] * 100, s["opp_poss"])
    sh = shift(rates.assign(team_abbr=keys), list(rates.columns), by="team_abbr")
    tr = ewm(sh, keys, 12).add_suffix("_ewm")
    tr["pace_l5"] = sh.groupby(keys.values).rolling(5, min_periods=1).mean()["pace"].reset_index(level=0, drop=True)
    rate_cols = list(tr.columns)
    out = pd.concat([s[["game_id", "team_abbr"] + ctx_cols], tr], axis=1)
    return out, ctx_cols, rate_cols


def attach(df: pd.DataFrame, sched: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    tc, ctx_cols, rate_cols = team_context(sched)
    team = tc[["game_id", "team_abbr"] + ctx_cols + rate_cols].rename(
        columns={c: f"team_{c}" for c in rate_cols})
    team_rate_cols = [f"team_{c}" for c in rate_cols]
    opp_ctx = ["rest_days", "b2b", "travel_km"]
    opp = tc[["game_id", "team_abbr"] + opp_ctx + rate_cols].rename(
        columns={"team_abbr": "opp_abbr", **{c: f"opp_{c}" for c in opp_ctx + rate_cols}})
    opp_rate_cols = [f"opp_{c}" for c in rate_cols]
    out = df.merge(team, on=["game_id", "team_abbr"], how="left").merge(opp, on=["game_id", "opp_abbr"], how="left")
    out.index = df.index
    out["proj_pace"] = (out["team_pace_ewm"] + out["opp_pace_ewm"]) / 2
    out["rest_diff"] = out["rest_days"] - out["opp_rest_days"]
    out["is_home_i"] = out["is_home"].astype(int)
    out["is_playoffs"] = (out["season_type"] == "Playoffs").astype(int)
    groups = {
        "context": ctx_cols + ["opp_rest_days", "opp_b2b", "opp_travel_km", "rest_diff", "is_home_i", "is_playoffs"],
        "pace": ["team_pace_ewm", "team_pace_l5", "opp_pace_ewm", "opp_pace_l5", "proj_pace"],
        "team": [c for c in team_rate_cols if "pace" not in c],
        "opponent": [c for c in opp_rate_cols if "pace" not in c],
    }
    return out, groups
