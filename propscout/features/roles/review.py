"""Human review of role tags: show, rename, accept, move a player.

Player moves are stored in role_overrides with an effective_from date (today by
default) and applied only to games on or after it, so a review made with
hindsight never rewrites the history the models are trained and scored on.
"""
from __future__ import annotations

from datetime import date, datetime, timezone

import duckdb
import joblib
import pandas as pd

from ...names import player_key
from . import cluster


def _now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def show(con: duckdb.DuckDBPyConnection) -> str:
    models = joblib.load(cluster.MODEL_PATH)
    v = models["version"]
    out = []
    for axis, m in models["axes"].items():
        out.append(f"\n=== {axis} (k={m['k']}) ===")
        for t in range(m["k"]):
            r = con.execute("""
                SELECT l.name, e.name, coalesce(e.accepted, FALSE), l.description, l.prop_implications
                FROM role_labels l LEFT JOIN role_label_edits e USING (version, axis, tag_id)
                WHERE l.version = ? AND l.axis = ? AND l.tag_id = ?""", [v, axis, t]).fetchone()
            centre = ", ".join(f"{c}={x:.2f}" for c, x in m["centres"].iloc[t].items())
            if not r:
                out.append(f"[{t}] (not labelled yet)  centre: {centre}")
                continue
            llm, edit, accepted, desc, props = r
            name = edit or llm
            mark = "accepted" if accepted else "needs review"
            renamed = f" (LLM: {llm})" if edit and edit != llm else ""
            out.append(f"[{t}] {name}{renamed}  - {mark}\n    {desc}\n    props: {props}\n    centre: {centre}")
        flags = con.execute("""SELECT player_name, current_tag, suggested_tag, reason FROM role_flags
                               WHERE version = ? AND axis = ? ORDER BY player_name""", [v, axis]).fetchall()
        if flags:
            out.append("  flagged as possibly misplaced:")
            out += [f"   - {p}: {c} -> {s}. {why}" for p, c, s, why in flags]
        ovr = con.execute("""SELECT player_name, tag_id, effective_from, note FROM role_overrides
                             WHERE version = ? AND axis = ? ORDER BY created_at""", [v, axis]).fetchall()
        if ovr:
            out.append("  your overrides:")
            out += [f"   - {p} -> {t} from {d}{': ' + n if n else ''}" for p, t, d, n in ovr]
    return "\n".join(out)


def _check(axis: str, tag_id: int) -> str:
    models = joblib.load(cluster.MODEL_PATH)
    if axis not in models["axes"] or not 0 <= tag_id < models["axes"][axis]["k"]:
        raise ValueError(f"unknown tag {axis}/{tag_id}")
    return models["version"]


def rename(con, axis: str, tag_id: int, name: str) -> None:
    v = _check(axis, tag_id)
    con.execute("INSERT OR REPLACE INTO role_label_edits VALUES (?, ?, ?, ?, TRUE, ?)", [v, axis, tag_id, name, _now()])


def accept(con, axis: str, tag_id: int | None = None) -> int:
    """Accept the LLM name(s) as they are. tag_id None accepts every tag on the axis."""
    models = joblib.load(cluster.MODEL_PATH)
    v = models["version"]
    ids = range(models["axes"][axis]["k"]) if tag_id is None else [tag_id]
    n = 0
    for t in ids:
        _check(axis, t)
        existing = con.execute("SELECT name FROM role_label_edits WHERE version=? AND axis=? AND tag_id=?",
                               [v, axis, t]).fetchone()
        con.execute("INSERT OR REPLACE INTO role_label_edits VALUES (?, ?, ?, ?, TRUE, ?)",
                    [v, axis, t, existing[0] if existing else None, _now()])
        n += 1
    return n


def move(con, player: str, axis: str, tag_id: int, note: str | None = None,
         effective_from: date | None = None) -> str:
    v = _check(axis, tag_id)
    key = player_key(player)
    hit = con.execute("""SELECT player_id, arg_max(player_name, game_date) FROM player_games
                         WHERE player_key = ? GROUP BY 1""", [key]).fetchall()
    if len(hit) != 1:
        raise ValueError(f"'{player}' matched {len(hit)} players")
    pid, name = hit[0]
    con.execute("INSERT INTO role_overrides VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [v, axis, pid, name, tag_id, effective_from or date.today(), note, _now()])
    return name


def apply_overrides(con: duckdb.DuckDBPyConnection, df: pd.DataFrame, tags: pd.DataFrame) -> pd.DataFrame:
    """Overwrite tags for overridden players on games at or after effective_from."""
    ovr = con.execute("SELECT axis, player_id, tag_id, effective_from FROM role_overrides WHERE version = ? "
                      "ORDER BY created_at", [cluster.VERSION]).df()
    tags = tags.copy()
    for axis, pid, tag_id, eff in ovr.itertuples(index=False):
        col = f"tag_{axis}"
        if col in tags:
            mask = (df["player_id"] == pid) & (df["game_date"] >= pd.Timestamp(eff))
            tags.loc[mask, col] = int(tag_id)
            for c in cluster.soft_cols(tags, axis):  # an override is a certain membership
                tags.loc[mask, c] = 1.0 if c.endswith(f"_{int(tag_id)}") else 0.0
    return tags
