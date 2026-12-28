"""Injury report and teammate-availability features.

For every team-game we reconstruct the rotation as it stood *before* the game
(from earlier appearances only), then look at the injury report in force at the
cutoff (tip - CUTOFF_MINUTES) to see which rotation players are listed out.

Each player's sensitivity to missing teammates ("on/off") is learned from PAST
games where rotation teammates actually sat, as a shrunk regression slope of
the player's usage / minutes / scoring rate residual on the missing minutes.
"""
from __future__ import annotations

from collections import defaultdict

import duckdb
import numpy as np
import pandas as pd

from .. import config
from .base import safe_div

ROT_MIN = 12.0        # pre-game minutes EWM needed to count as rotation
ROT_DAYS = 14         # and an appearance within this many days
SHRINK_K = 0.3        # prior strength for sensitivity slopes (units of x^2, x = missing min / 240)
STATUS_CODE = {None: 0, "Available": 1, "Probable": 2, "Questionable": 3, "Doubtful": 4, "Out": 5}
OUT = {"Out", "Doubtful"}


def report_statuses(con: duckdb.DuckDBPyConnection, team_games: pd.DataFrame) -> pd.DataFrame:
    """Status per (game_id, team_abbr, player_key), using only reports printed at or before each game's cutoff.

    Rows come from the latest report, if it is no more than 24h old. Two other kinds are marked in report_url:
    "clean" (one row, no player: that report shows the team has nobody listed) and "fallback" (players out or
    doubtful in the team's last list, up to 7 days old, when no current list is known)."""
    tg = team_games[["game_id", "team_abbr", "game_date", "tip_utc"]].drop_duplicates(["game_id", "team_abbr"]).copy()
    tg["cutoff"] = tg["tip_utc"] - pd.Timedelta(minutes=config.CUTOFF_MINUTES)
    con.register("_tg", tg)
    try:
        st = con.execute("""
            WITH r AS (
                SELECT _tg.game_id, _tg.team_abbr, _tg.game_date, _tg.cutoff, ir.report_url, ir.report_utc
                FROM _tg ASOF LEFT JOIN injury_reports ir ON _tg.cutoff >= ir.report_utc)
            SELECT r.game_id, r.team_abbr, r.report_url, r.report_utc, s.player_key, s.status
            FROM r JOIN injury_status s
              ON s.report_url = r.report_url AND s.team_abbr = r.team_abbr AND s.game_date = r.game_date::DATE
            WHERE r.report_utc >= r.cutoff - INTERVAL 24 HOUR
        """).df()
        # The report leaves out a team that has nobody listed (one that hasn't filed gets a "Not Yet
        # Submitted" row). If a report printed on game day covers the game but not this team, the list is
        # taken as empty (now and then such a team lists someone later that day). The evening before, that is too
        # common to assume.
        printed = st["report_utc"].dt.tz_localize("UTC").dt.tz_convert(config.ET).dt.date
        game_day = st["game_id"].map(pd.to_datetime(tg.drop_duplicates("game_id").set_index("game_id")["game_date"]).dt.date)
        covered = st.loc[printed == game_day, "game_id"]
        st = st.drop(columns="report_utc")
        clean = tg[tg["game_id"].isin(covered)].merge(
            st[["game_id", "team_abbr"]].drop_duplicates(), on=["game_id", "team_abbr"], how="left", indicator=True)
        clean = clean.loc[clean["_merge"] == "left_only", ["game_id", "team_abbr"]]
        st = pd.concat([st, clean.assign(report_url="clean", player_key=None, status="Nobody Listed")], ignore_index=True)
        # No fresh report for this game (e.g. a day-ahead run, or "not yet submitted"):
        # an unknown injury list is not an empty one. Fall back to the team's last known
        # list (latest report before the cutoff, within 7 days), counting only players
        # listed out or doubtful. report_ok stays 0, so the bet policy still waits for a
        # fresh report; this only stops the model reading "unknown" as "nobody out".
        have = st[st["status"] != "Not Yet Submitted"][["game_id", "team_abbr"]].drop_duplicates()
        need = tg.merge(have, on=["game_id", "team_abbr"], how="left", indicator=True)
        need = need[need["_merge"] == "left_only"].drop(columns="_merge")
        if not need.empty:
            con.register("_need", need)
            try:
                fb = con.execute("""
                    WITH c AS (
                        SELECT n.game_id, n.team_abbr, s.player_key, s.status, s.report_utc,
                               max(s.report_utc) OVER (PARTITION BY n.game_id, n.team_abbr) AS latest
                        FROM _need n JOIN injury_status s
                          ON s.team_abbr = n.team_abbr AND s.report_utc <= n.cutoff
                         AND s.report_utc >= n.cutoff - INTERVAL 7 DAY AND s.game_date <= n.game_date::DATE
                         AND s.status <> 'Not Yet Submitted' AND s.player_key IS NOT NULL)
                    SELECT DISTINCT game_id, team_abbr, 'fallback' AS report_url, player_key, status
                    FROM c WHERE report_utc = latest AND status IN ('Out', 'Doubtful')
                """).df()
            finally:
                con.unregister("_need")
            st = pd.concat([st, fb], ignore_index=True)
    finally:
        con.unregister("_tg")
    return st


def _day_number(dates: pd.Series) -> np.ndarray:
    return dates.to_numpy("datetime64[D]").astype(np.int64)


def attach(con: duckdb.DuckDBPyConnection, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    team_games = df[["game_id", "team_abbr", "game_date", "tip_utc"]].drop_duplicates(["game_id", "team_abbr"])
    st = report_statuses(con, team_games)
    fresh = st[(st["status"] != "Not Yet Submitted") & (st["report_url"] != "fallback")]
    report_ok = set(zip(fresh["game_id"], fresh["team_abbr"]))
    status_map: dict[tuple, dict[str, str]] = defaultdict(dict)
    for gid, team, key, status in st[["game_id", "team_abbr", "player_key", "status"]].itertuples(index=False):
        if key:
            status_map[(gid, team)][key] = status

    has_box = df["min"].notna()
    appeared: dict[tuple, set] = defaultdict(set)
    for gid, team, pid in df.loc[has_box, ["game_id", "team_abbr", "player_id"]].itertuples(index=False):
        appeared[(gid, team)].add(pid)
    box_games = {k for k in appeared}

    # Appearances by date (as a day number), in frame order.
    box = df.loc[has_box, ["player_id", "team_abbr", "_min_post", "_usg_post", "player_key"]]
    played: dict[int, list[tuple]] = defaultdict(list)
    for day, r in zip(_day_number(df.loc[has_box, "game_date"]), box.itertuples(index=False, name=None)):
        played[day].append(r)

    # state[team][pid] = (last_day, min_post, usg_post, player_key), from appearances before the current date
    state: dict[str, dict[int, tuple]] = defaultdict(dict)
    where: dict[int, str] = {}
    rows = []
    for d, tgs in team_games.groupby(_day_number(team_games["game_date"]), sort=True):
        for gid, team in tgs[["game_id", "team_abbr"]].itertuples(index=False):
            rot = [(pid, s) for pid, s in state[team].items()
                   if d - s[0] <= ROT_DAYS and s[1] >= ROT_MIN]
            stats = status_map.get((gid, team), {})
            rec = {"game_id": gid, "team_abbr": team, "rot_n": len(rot),
                   "rot_min": sum(s[1] for _, s in rot)}
            if (gid, team) in box_games:
                app = appeared[(gid, team)]
                miss = [s for pid, s in rot if pid not in app]
                rec["missing_min"] = sum(s[1] for s in miss)
            else:
                rec["missing_min"] = np.nan
            out = [(pid, s) for pid, s in rot if stats.get(s[3]) in OUT]
            q = [(pid, s) for pid, s in rot if stats.get(s[3]) == "Questionable"]
            rec["out_n"] = len(out)
            rec["out_min"] = sum(s[1] for _, s in out)
            rec["out_usg"] = sum((s[2] or 0) * s[1] for _, s in out) / 48.0
            rec["q_min"] = sum(s[1] for _, s in q)
            rec["_out_pids"] = {pid: (s[1], (s[2] or 0) * s[1] / 48.0) for pid, s in out}
            rec["_q_pids"] = {pid: s[1] for pid, s in q}
            rec["report_ok"] = int((gid, team) in report_ok)
            rows.append(rec)
        # update state with this date's appearances (rows that have a box score)
        for pid, team, mpost, upost, key in played.get(d, ()):
            old = where.get(pid)
            if old and old != team:
                state[old].pop(pid, None)
            state[team][pid] = (d, mpost, upost, key)
            where[pid] = team

    tg_feat = pd.DataFrame(rows)
    out = df.merge(tg_feat, on=["game_id", "team_abbr"], how="left")
    out.index = df.index

    # Exclude the player himself from "teammates out" and "teammates questionable".
    self_out = np.array([o.get(pid, (0.0, 0.0)) if isinstance(o, dict) else (0.0, 0.0)
                         for pid, o in zip(out["player_id"], out["_out_pids"])]).reshape(-1, 2)
    self_q = np.array([q.get(pid, 0.0) if isinstance(q, dict) else 0.0 for pid, q in zip(out["player_id"], out["_q_pids"])])
    out["tm_out_min"] = out["out_min"] - self_out[:, 0]
    out["tm_out_n"] = out["out_n"] - (self_out[:, 0] > 0)
    out["tm_out_usg"] = out["out_usg"] - self_out[:, 1]
    out["tm_q_min"] = out["q_min"] - self_q
    out["rot_n"] = out["rot_n"]

    own = st.rename(columns={"status": "own_status"})[["game_id", "team_abbr", "player_key", "own_status"]]
    own = own.drop_duplicates(["game_id", "team_abbr", "player_key"])
    out = out.merge(own, on=["game_id", "team_abbr", "player_key"], how="left")
    out.index = df.index
    out["own_status_code"] = out["own_status"].map(lambda s: STATUS_CODE.get(s if isinstance(s, str) else None, 0))

    # Sensitivity slopes from past games (cumulative sums exclude the current game).
    x = (out["missing_min"] / 240.0)
    resid = {
        "usg": out["usg_share"] - out["usg_ewm12"],
        "min": out["min"] - out["min_ewm4"],
        "pts36": pd.Series(safe_div(out["pts"] * 36, out["min"]), index=out.index) - out["pts_p36"],
    }
    keys = out["player_id"]
    xx = (x ** 2).where(resid["min"].notna()).fillna(0)
    sxx = xx.groupby(keys).cumsum() - xx
    out_frac = out["tm_out_min"] / 240.0
    groups_av = ["tm_out_n", "tm_out_min", "tm_out_usg", "tm_q_min", "rot_n", "report_ok", "own_status_code"]
    for name, y in resid.items():
        xy = (x * y).fillna(0)
        sxy = xy.groupby(keys).cumsum() - xy
        out[f"sens_{name}"] = sxy / (sxx + SHRINK_K)
        out[f"exp_{name}_boost"] = out[f"sens_{name}"] * out_frac
        groups_av += [f"sens_{name}", f"exp_{name}_boost"]
    out = out.drop(columns=["_out_pids", "_q_pids", "out_min", "out_n", "out_usg", "q_min", "missing_min", "rot_min"])
    return out, {"injuries": groups_av}
