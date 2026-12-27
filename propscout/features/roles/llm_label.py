"""Name and audit the role tags with Claude.

The numbers come from the GMMs (cluster.py); the LLM only writes a short,
prop-oriented name and description for each tag and flags players who look
misplaced. Inputs are a season-level profile per player, so the LLM sees what
the tag means in practice. Results are cached by a hash of the exact prompt, so
re-running costs nothing unless the data or models change.
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import duckdb
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel

from . import cluster

if TYPE_CHECKING:  # slow to import, so loaded only when a call is made (features and export import this module)
    import anthropic

log = logging.getLogger(__name__)

MODEL = "claude-sonnet-5-5"
N_TYPICAL = 8
N_BORDERLINE = 5
AXIS_PURPOSE = {
    "scoring": "how a player gets his points: volume, shot diet (threes vs rim/free throws), usage. Feeds points and PRA lines.",
    "playmaking": "how much a player creates for others and how much he turns it over. Feeds assist and PRA lines.",
    "rebounding": "how much a player rebounds, offensive vs defensive. Feeds rebound and PRA lines.",
    "archetype": "the whole player in one label: role size (minutes, starter rate, usage), scoring diet and "
                 "efficiency (ts = true shooting), creation, rebounding, defence (steals, blocks) and fouls. "
                 "Feeds every prop line; names should say what kind of player this is and how big the role is.",
}
SYSTEM = """You label player role clusters for PropScout, a model that predicts NBA player prop lines \
(points, rebounds, assists, PRA). Each axis has a few clusters found by a Gaussian mixture on per-36 and \
rate stats. Your labels are used in plain-language explanations of predictions and to help a human review \
the clusters, so they must describe what the cluster means for a player's stat line, not a positional label.

Rules:
- Use only the numbers and players given. Do not invent statistics.
- Names: 2-4 words, prop-oriented and distinct within the axis (e.g. "spot-up 3pt shooter", "high-usage scorer", \
"pass-first creator", "glass-crasher").
- description: one sentence on what the cluster's numbers show.
- prop_implications: one sentence on what being in this cluster means for the relevant prop lines \
(which stats are high or low, which opponents or game situations should matter most).
- misplaced: players from the lists whose numbers fit another cluster on this axis better; give the better \
tag_id and a short reason citing their numbers. Return an empty list if none look misplaced."""


class Misplaced(BaseModel):
    player: str
    suggested_tag_id: int
    reason: str


class TagLabel(BaseModel):
    tag_id: int
    name: str
    description: str
    prop_implications: str
    misplaced: list[Misplaced]


class AxisLabels(BaseModel):
    tags: list[TagLabel]


def _schema() -> dict:
    """Strict JSON schema for output_config.format (additionalProperties false everywhere)."""
    def obj(props: dict) -> dict:
        return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
    mis = obj({"player": {"type": "string"}, "suggested_tag_id": {"type": "integer"}, "reason": {"type": "string"}})
    tag = obj({"tag_id": {"type": "integer"}, "name": {"type": "string"}, "description": {"type": "string"},
               "prop_implications": {"type": "string"}, "misplaced": {"type": "array", "items": mis}})
    return obj({"tags": {"type": "array", "items": tag}})


def season_profiles(con: duckdb.DuckDBPyConnection, season: str, min_minutes: float = 800) -> pd.DataFrame:
    """Season totals per player, in the same profile units the GMMs use, plus per-game stat context."""
    df = con.execute("""
        SELECT pg.player_id, arg_max(pg.player_name, pg.game_date) AS player_name, count(*) AS gp,
               sum(pg.min) AS min, sum(pg.pts) AS pts, sum(pg.reb) AS reb, sum(pg.ast) AS ast,
               sum(pg.fg3m) AS fg3m, sum(pg.fga) AS fga, sum(pg.fg3a) AS fg3a, sum(pg.fta) AS fta,
               sum(pg.tov) AS tov, sum(pg.oreb) AS oreb, sum(pg.dreb) AS dreb,
               sum(pg.fga + 0.44 * pg.fta + pg.tov) AS usg_num,
               sum((pg.fga + 0.44 * pg.fta + pg.tov) * (tg.min / 5) / nullif(tg.fga + 0.44 * tg.fta + tg.tov, 0))
                   AS usg_min,
               stddev_samp(pg.pts) / nullif(avg(pg.pts), 0) AS pts_cv,
               sum(pg.stl) AS stl, sum(pg.blk) AS blk, sum(pg.pf) AS pf, avg(ps.starter::INT) AS start_rate
        FROM player_games pg
        JOIN team_games tg ON tg.game_id = pg.game_id AND tg.team_abbr = pg.team_abbr
        LEFT JOIN player_starts ps ON ps.game_id = pg.game_id AND ps.player_id = pg.player_id
        WHERE pg.season = ? AND pg.season_type = 'Regular Season'
        GROUP BY pg.player_id HAVING sum(pg.min) >= ?
    """, [season, min_minutes]).df()
    p = pd.DataFrame({"player_id": df["player_id"], "player_name": df["player_name"], "gp": df["gp"]})
    p["usg"] = df["usg_min"] / df["min"]
    for s in ("fga", "pts", "ast", "tov", "oreb", "dreb", "stl", "blk", "pf"):
        p[f"{s}36"] = df[s] * 36 / df["min"]
    p["fg3a_rate"] = df["fg3a"] / df["fga"]
    p["fta_rate"] = df["fta"] / df["fga"]
    p["ts"] = df["pts"] / (2 * (df["fga"] + 0.44 * df["fta"]))
    p["ast_per_usg"] = df["ast"] / df["usg_num"]
    p["mpg"] = df["min"] / df["gp"]
    p["start_rate"] = df["start_rate"]
    for s in ("min", "pts", "reb", "ast", "fg3m"):
        p[f"{s}_pg"] = df[s] / df["gp"]
    p["pts_cv"] = df["pts_cv"]
    return p.replace([np.inf, -np.inf], np.nan)


def axis_prompt(axis: str, model: dict, prof: pd.DataFrame, season: str) -> tuple[str, pd.DataFrame]:
    cols = model["cols"]
    ok = prof[cols].notna().all(axis=1)
    p = prof[ok].copy()
    Z = model["scaler"].transform(p[cols].to_numpy())
    proba = model["gmm"].predict_proba(Z)[:, model["order"]]  # columns in stable tag-id order
    p["tag"] = proba.argmax(axis=1)
    p["conf"] = proba.max(axis=1)
    lines = [f"Axis: {axis} - {AXIS_PURPOSE[axis]}",
             f"Profile features: {', '.join(cols)} (per-36 or rate; usg = usage share).",
             f"Players shown are from the {season} regular season (min 800 minutes); per-game stats are context.", ""]
    show = cols + ["min_pg", "pts_pg", "reb_pg", "ast_pg", "fg3m_pg", "pts_cv"]
    fmt = lambda r: ", ".join(f"{c}={r[c]:.2f}" for c in show)
    for t in range(model["k"]):
        m = p[p["tag"] == t]
        centre = model["centres"].iloc[t]
        lines.append(f"## tag_id {t}: {len(m)} players")
        lines.append("Cluster centre: " + ", ".join(f"{c}={centre[c]:.2f}" for c in cols))
        if len(m):
            med = m[show].median()
            lines.append("Member medians: " + ", ".join(f"{c}={med[c]:.2f}" for c in show))
            lines.append("Most typical members:")
            for _, r in m.sort_values(["conf", "min_pg"], ascending=False).head(N_TYPICAL).iterrows():
                lines.append(f"- {r.player_name}: {fmt(r)} (confidence {r.conf:.2f})")
            lines.append("Borderline members:")
            for _, r in m.sort_values("conf").head(N_BORDERLINE).iterrows():
                lines.append(f"- {r.player_name}: {fmt(r)} (confidence {r.conf:.2f})")
        lines.append("")
    lines.append(f"Return one entry per tag_id (0 to {model['k'] - 1}).")
    return "\n".join(lines), p


def _call(client: anthropic.Anthropic, prompt: str) -> AxisLabels:
    resp = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        system=SYSTEM,
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": _schema()}},
        messages=[{"role": "user", "content": prompt}],
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError(f"labelling request refused: {resp.stop_details}")
    if resp.stop_reason == "max_tokens":
        raise RuntimeError("labelling response hit max_tokens")
    text = next(b.text for b in resp.content if b.type == "text")
    return AxisLabels.model_validate_json(text)


def label_roles(con: duckdb.DuckDBPyConnection, season: str | None = None, force: bool = False,
                client: anthropic.Anthropic | None = None) -> dict[str, str]:
    """Label every axis. Returns {axis: 'cached' | 'labelled'}."""
    models = joblib.load(cluster.MODEL_PATH)
    season = season or con.execute(  # most recent complete regular season
        "SELECT season FROM player_games WHERE season_type = 'Regular Season' "
        "GROUP BY season HAVING count(DISTINCT game_id) > 1000 ORDER BY season DESC LIMIT 1").fetchone()[0]
    prof = season_profiles(con, season)
    names = dict(zip(prof["player_name"], prof["player_id"]))
    status = {}
    for axis, m in models["axes"].items():
        prompt, assigned = axis_prompt(axis, m, prof, season)
        h = hashlib.sha256(f"{MODEL}\n{SYSTEM}\n{prompt}".encode()).hexdigest()[:16]
        have = con.execute("SELECT count(*) FROM role_labels WHERE version = ? AND axis = ? AND input_hash = ?",
                           [models["version"], axis, h]).fetchone()[0]
        if have == m["k"] and not force:
            status[axis] = "cached"
            continue
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        out = _call(client, prompt)
        got = {t.tag_id for t in out.tags}
        if got != set(range(m["k"])):
            raise RuntimeError(f"{axis}: expected tag ids 0..{m['k'] - 1}, got {sorted(got)}")
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        con.execute("DELETE FROM role_labels WHERE version = ? AND axis = ?", [models["version"], axis])
        con.execute("DELETE FROM role_flags WHERE version = ? AND axis = ?", [models["version"], axis])
        cur = dict(zip(assigned["player_name"], assigned["tag"]))
        for t in out.tags:
            con.execute("INSERT INTO role_labels VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        [models["version"], axis, t.tag_id, t.name, t.description, t.prop_implications, MODEL, h, now])
            for mp in t.misplaced:
                if mp.player not in names or not (0 <= mp.suggested_tag_id < m["k"]):
                    log.warning("ignoring flag for unknown player/tag: %s -> %s", mp.player, mp.suggested_tag_id)
                    continue
                con.execute("INSERT INTO role_flags VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            [models["version"], axis, int(names[mp.player]), mp.player,
                             int(cur.get(mp.player, t.tag_id)), mp.suggested_tag_id, mp.reason, h])
        status[axis] = "labelled"
    for axis, m in models["axes"].items():
        if cluster.axis_families(axis, m):
            status[f"{axis} families"] = label_families(con, axis, m, models["version"], force, client)
    return status


FAMILY_SYSTEM = """You name groups of NBA player archetypes for PropScout's dashboard. Each family is a group of archetypes whose numbers are close (found by clustering, not by you). Give each family a short name (1-3 words, e.g. "bigs", "lead guards", "wings and scorers") that covers all its archetypes. Use only the names and numbers given."""


def label_families(con: duckdb.DuckDBPyConnection, axis: str, m: dict, version: str, force: bool = False,
                   client: anthropic.Anthropic | None = None) -> str:
    names = tag_names(con, version)
    fams = cluster.axis_families(axis, m)
    lines = []
    for f in sorted(set(fams)):
        lines.append(f"## family_id {f}")
        for t in [t for t, x in enumerate(fams) if x == f]:
            c = m["centres"].iloc[t]
            lines.append(f"- {names.get((axis, t), f'tag {t}')}: " + ", ".join(f"{k}={v:.2f}" for k, v in c.items()))
    lines.append(f"Return one name per family_id (0 to {max(fams)}).")
    prompt = "\n".join(lines)
    h = hashlib.sha256(f"{MODEL}\n{FAMILY_SYSTEM}\n{prompt}".encode()).hexdigest()[:16]
    have = con.execute("SELECT count(*) FROM role_families WHERE version = ? AND axis = ? AND input_hash = ?",
                       [version, axis, h]).fetchone()[0]
    if have == len(set(fams)) and not force:
        return "cached"
    def obj(props: dict) -> dict:
        return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
    schema = obj({"families": {"type": "array", "items": obj({"family_id": {"type": "integer"},
                                                               "name": {"type": "string"}})}})
    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    resp = client.beta.messages.create(
        model=MODEL, max_tokens=2000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        system=FAMILY_SYSTEM, messages=[{"role": "user", "content": prompt}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}})
    text = next(b.text for b in resp.content if b.type == "text")
    got = {int(f["family_id"]): f["name"] for f in json.loads(text)["families"]}
    if set(got) != set(fams):
        raise RuntimeError(f"{axis} families: expected ids {sorted(set(fams))}, got {sorted(got)}")
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    con.execute("DELETE FROM role_families WHERE version = ? AND axis = ?", [version, axis])
    for f, name in got.items():
        con.execute("INSERT INTO role_families VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [version, axis, f, name, json.dumps([t for t, x in enumerate(fams) if x == f]), h, now])
    return "labelled"


def family_names(con: duckdb.DuckDBPyConnection, axis: str, version: str = cluster.VERSION) -> dict[int, str]:
    return {int(f): n for f, n in con.execute(
        "SELECT family_id, name FROM role_families WHERE version = ? AND axis = ?", [version, axis]).fetchall()}


def tag_names(con: duckdb.DuckDBPyConnection, version: str = cluster.VERSION) -> dict[tuple[str, int], str]:
    """Final display name per (axis, tag_id): a human edit wins over the LLM name."""
    rows = con.execute("""
        SELECT l.axis, l.tag_id, coalesce(e.name, l.name)
        FROM role_labels l LEFT JOIN role_label_edits e USING (version, axis, tag_id)
        WHERE l.version = ?""", [version]).fetchall()
    return {(a, int(t)): n for a, t, n in rows}
