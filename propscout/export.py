"""Export JSON snapshots for the dashboard (dashboard/public/data/).

The web app only reads these files, never the database, so it can't block the
scheduled tick and can be hosted as a static site. Called by the tick after
each pick run, nightly job and monitor run, or by hand with `propscout export`.
"""
from __future__ import annotations

import json
import logging
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

from . import config

log = logging.getLogger(__name__)
OUT = config.EXPORT_DIR

# Two readable stats per axis for the scatter (dot colour = GMM tag on all features).
AXIS_VIEW = {
    "scoring": {"x": "fg3a_rate", "y": "usg", "x_label": "3PA share of shots", "y_label": "Usage share"},
    "playmaking": {"x": "ast_per_usg", "y": "tov36", "x_label": "Assists per possession used",
                   "y_label": "Turnovers per 36"},
    "rebounding": {"x": "oreb36", "y": "dreb36", "x_label": "Offensive rebounds per 36",
                   "y_label": "Defensive rebounds per 36"},
}
ORDINAL_AXES = {"rebounding"}
# The archetype axis has 15 stats, so its default view is a 2-D similarity map (t-SNE):
# nearby dots are players with similar profiles; the map's axes have no units.
MAP_AXES = {"archetype"}
AXIS_ORDER = ["archetype", "scoring", "playmaking", "rebounding"]
FEATURE_LABELS = {
    "usg": "Usage share", "pts36": "Points per 36", "fga36": "Shots per 36", "fg3a_rate": "3PA share of shots",
    "fta_rate": "Free throws per shot", "ts": "True shooting", "ast36": "Assists per 36",
    "ast_per_usg": "Assists per possession used", "tov36": "Turnovers per 36", "oreb36": "Offensive rebounds per 36",
    "dreb36": "Defensive rebounds per 36", "stl36": "Steals per 36", "blk36": "Blocks per 36",
    "pf36": "Fouls per 36", "mpg": "Minutes per game", "start_rate": "Share of games started",
}
N_SIMILAR = 6
MIN_PROFILE_MINUTES = 150  # season minutes before a player gets a dot and a page
MIN_PROFILES = 50
_EXTRA_LABELS = {"pts_cv": "points game-to-game variation", "min_pg": "minutes per game", "pts_pg": "points per game",
                 "reb_pg": "rebounds per game", "ast_pg": "assists per game", "fg3m_pg": "threes per game"}


def _plain(text: str | None) -> str | None:
    """Swap internal stat names the LLM sometimes quotes ("start_rate ~0.25", "pf36 ~4.1")
    for the readable labels the rest of the page uses."""
    import re
    if not text:
        return text
    labels = {**FEATURE_LABELS, **_EXTRA_LABELS}
    for key in sorted(labels, key=len, reverse=True):
        pat = r"\bts\b(?=\s*[~=(:]|\s+\d)" if key == "ts" else rf"\b{re.escape(key)}\b"
        text = re.sub(pat, labels[key][:1].lower() + labels[key][1:], text)
    return text


def _similarity_map(Z: np.ndarray, ids: np.ndarray, previous: dict[int, tuple[float, float]] | None = None) -> np.ndarray:
    """2-D t-SNE layout of the model space. t-SNE can come out rotated or mirrored from run to
    run, so the new layout is rotated/scaled onto the last exported one (Procrustes on the
    players in both) and the map doesn't spin around from one day to the next."""
    from sklearn.manifold import TSNE
    if len(Z) < 10:
        return Z[:, :2]
    xy = TSNE(2, perplexity=min(30, len(Z) // 4), init="pca", random_state=0).fit_transform(Z)
    if previous:
        both = [i for i, pid in enumerate(ids) if int(pid) in previous]
        if len(both) >= 20:
            A = xy[both]
            B = np.array([previous[int(ids[i])] for i in both])
            a0, b0 = A.mean(0), B.mean(0)
            U, S, Vt = np.linalg.svd((A - a0).T @ (B - b0))
            R = U @ Vt
            scale = S.sum() / ((A - a0) ** 2).sum()
            xy = (xy - a0) @ R * scale + b0
    return xy


def _previous_layout(axis: str) -> dict[int, tuple[float, float]]:
    try:
        old = json.loads((OUT / "clusters.json").read_text(encoding="utf-8"))
        return {int(p["id"]): (p["x"], p["y"]) for p in old["axes"][axis]["players"]
                if p.get("x") is not None and p.get("y") is not None}
    except (OSError, KeyError, ValueError, TypeError):
        return {}


def _similar(Z: np.ndarray, ids: np.ndarray, k: int = N_SIMILAR) -> list[list[int]]:
    from sklearn.neighbors import NearestNeighbors
    k = min(k, len(Z) - 1)
    if k < 1:
        return [[] for _ in ids]
    _, idx = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)
    return [[int(ids[j]) for j in row if j != i][:k] for i, row in enumerate(idx)]


def _clean(x):
    """JSON-safe: NaN/inf -> None, numpy -> python, timestamps -> ISO."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else round(float(x), 4)
    if isinstance(x, (pd.Timestamp, datetime, date)):
        return None if pd.isna(x) else x.isoformat()
    if x is pd.NaT or (not isinstance(x, (str, bytes)) and pd.api.types.is_scalar(x) and pd.isna(x)):
        return None
    return x


def _write(name: str, data) -> None:
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(_clean(data), separators=(",", ":")), encoding="utf-8")
    tmp.replace(p)


def _records(df: pd.DataFrame) -> list[dict]:
    return df.to_dict("records") if df is not None and not df.empty else []


def _current_season(con) -> str:
    """The newest season with enough players past MIN_PROFILE_MINUTES to draw the player pages: for
    the first week or so of a season that is still the one before."""
    row = con.execute("""SELECT max(season) FROM (
                             SELECT season FROM (SELECT season, player_id FROM player_games GROUP BY ALL
                                                 HAVING sum(min) >= ?)
                             GROUP BY season HAVING count(*) >= ?)""", [MIN_PROFILE_MINUTES, MIN_PROFILES]).fetchone()
    return row[0] or con.execute("SELECT max(season) FROM player_games").fetchone()[0]


# ------------------------------------------------------------------ sections
def clusters(con, season: str) -> dict:
    from .features.roles import cluster, llm_label
    models = joblib.load(cluster.MODEL_PATH)
    # Fixed row order: t-SNE (and so the map) depends on it.
    prof = llm_label.season_profiles(con, season, min_minutes=MIN_PROFILE_MINUTES).sort_values("player_id").reset_index(drop=True)
    team = dict(con.execute("SELECT player_id, arg_max(team_abbr, game_date) FROM player_games WHERE season = ? "
                            "GROUP BY 1", [season]).fetchall())
    names = llm_label.tag_names(con)
    descr = {(a, int(t)): (d, p) for a, t, d, p in con.execute(
        "SELECT axis, tag_id, description, prop_implications FROM role_labels WHERE version = ?",
        [models["version"]]).fetchall()}
    flags = {(a, int(pid)): (int(s), r) for a, pid, s, r in con.execute(
        "SELECT axis, player_id, suggested_tag, reason FROM role_flags WHERE version = ?", [models["version"]]).fetchall()}
    ovr = {(a, int(pid)): int(t) for a, pid, t in con.execute(
        "SELECT axis, player_id, tag_id FROM role_overrides WHERE version = ? ORDER BY created_at",
        [models["version"]]).fetchall()}
    feats = list(FEATURE_LABELS)
    out = {"season": season, "axes": {}, "feature_labels": FEATURE_LABELS,
           "profiles": {int(r["player_id"]): {f: r[f] for f in feats if f in prof}
                        for r in prof.to_dict("records")}}
    for axis in [a for a in AXIS_ORDER if a in models["axes"]]:
        m = models["axes"][axis]
        cols = m["cols"]
        p = prof.dropna(subset=cols).copy()
        Z = m["scaler"].transform(p[cols].to_numpy())
        proba = m["gmm"].predict_proba(Z)[:, m["order"]]
        p["tag"] = proba.argmax(axis=1)
        p["conf"] = proba.max(axis=1)
        if axis in MAP_AXES:
            xy = _similarity_map(Z, p["player_id"].to_numpy(), _previous_layout(axis))
            view = {"x": None, "y": None, "x_label": "Similarity map", "y_label": "", "map": True}
        else:
            view = {**AXIS_VIEW[axis], "map": False}
            xy = p[[view["x"], view["y"]]].to_numpy()
        similar = _similar(Z, p["player_id"].to_numpy())
        fams = cluster.axis_families(axis, m)
        fam_names = llm_label.family_names(con, axis)
        players = []
        for i, r in enumerate(p.itertuples()):
            pid = int(r.player_id)
            tag = ovr.get((axis, pid), int(r.tag))
            fl = flags.get((axis, pid))
            if fl and fl[0] == tag:  # flagged on last season's profile; already in that role now
                fl = None
            players.append({"id": pid, "name": r.player_name, "team": team.get(pid), "gp": int(r.gp),
                            "mpg": r.min_pg, "x": float(xy[i, 0]), "y": float(xy[i, 1]),
                            "tag": tag, "conf": float(r.conf), "probs": [float(v) for v in proba[i]],
                            "pts": r.pts_pg, "reb": r.reb_pg, "ast": r.ast_pg, "similar": similar[i],
                            "flag": {"suggested": fl[0], "reason": fl[1]} if fl else None,
                            "override": (axis, pid) in ovr})
        out["axes"][axis] = {
            **view, "ordinal": axis in ORDINAL_AXES, "features": cols,
            "families": ([{"id": f, "name": fam_names.get(f, f"family {f + 1}")} for f in sorted(set(fams))]
                         if fams else None),
            "tags": [{"id": t, "name": names.get((axis, t), f"tag {t}"),
                      "description": _plain(descr.get((axis, t), (None, None))[0]),
                      "props": _plain(descr.get((axis, t), (None, None))[1]), "n": int((p["tag"] == t).sum()),
                      "family": fams[t] if fams else None,
                      "centre": {c: float(v) for c, v in m["centres"].iloc[t].items()}} for t in range(m["k"])],
            "players": players,
        }
    return out


def player_predictions(con) -> pd.DataFrame:
    """The newest price per player, game and stat, oldest slate first: the page reads the last row as "latest"."""
    return con.execute("""SELECT p.*, r.slate_date FROM predictions p JOIN agent_runs r USING (run_id)
                          QUALIFY row_number() OVER (PARTITION BY p.game_id, p.player_id, p.stat ORDER BY p.seen_at DESC) = 1
                          ORDER BY r.slate_date, p.seen_at, p.stat""").df()


def player_files(con, season: str, clusters_data: dict) -> int:
    pids = {p["id"] for ax in clusters_data["axes"].values() for p in ax["players"]}
    logs = con.execute("""SELECT player_id, game_date, opp_abbr, is_home, min, pts, reb, ast, pts + reb + ast AS pra,
                                 fg3m, stl, blk FROM player_games WHERE season = ? ORDER BY game_date""", [season]).df()
    has_feats = con.execute("SELECT count(*) FROM duckdb_tables() WHERE table_name='features'").fetchall()[0][0]
    form = con.execute("""SELECT player_id, game_date, pts_ewm12, reb_ewm12, ast_ewm12, pra_ewm12, min_ewm4,
                                 tag_scoring, tag_playmaking, tag_rebounding, tag_consistency, tag_minutes
                          FROM features WHERE season = ?""", [season]).df() if has_feats else pd.DataFrame()
    comps = con.execute("""SELECT c.player_id, c.comp_id, c.rank, c.dist, arg_max(pg.player_name, pg.game_date) AS name
                           FROM player_comparables c JOIN player_games pg ON pg.player_id = c.comp_id
                           WHERE c.season = 'current' GROUP BY ALL ORDER BY c.player_id, c.rank""").df() \
        if con.execute("SELECT count(*) FROM duckdb_tables() WHERE table_name='player_comparables'").fetchall()[0][0] else pd.DataFrame()
    preds = player_predictions(con)
    bets = con.execute("SELECT * FROM paper_bets ORDER BY placed_at").df()
    by_axis = {a: {p["id"]: p for p in ax["players"]} for a, ax in clusters_data["axes"].items()}
    tag_names = {a: {t["id"]: t["name"] for t in ax["tags"]} for a, ax in clusters_data["axes"].items()}

    def fam_of(axis: str, tag: int) -> str | None:
        ax = clusters_data["axes"][axis]
        if not ax.get("families"):
            return None
        f = next((t["family"] for t in ax["tags"] if t["id"] == tag), None)
        return next((x["name"] for x in ax["families"] if x["id"] == f), None)
    n = 0
    for pid in pids:
        lg = logs[logs.player_id == pid]
        fm = form[form.player_id == pid] if not form.empty else form
        g = lg.merge(fm, on=["player_id", "game_date"], how="left") if not fm.empty else lg
        info = next(by_axis[a][pid] for a in by_axis if pid in by_axis[a])
        roles = {a: {"tag": by_axis[a][pid]["tag"], "name": tag_names[a].get(by_axis[a][pid]["tag"]),
                     "conf": by_axis[a][pid]["conf"], "probs": by_axis[a][pid]["probs"],
                     "flag": by_axis[a][pid]["flag"], "family": fam_of(a, by_axis[a][pid]["tag"]),
                     "family_id": next((t["family"] for t in clusters_data["axes"][a]["tags"]
                                        if t["id"] == by_axis[a][pid]["tag"]), None),
                     "similar": [{"id": s, "name": by_axis[a][s]["name"], "team": by_axis[a][s]["team"],
                                  "pts": by_axis[a][s]["pts"], "reb": by_axis[a][s]["reb"], "ast": by_axis[a][s]["ast"]}
                                 for s in by_axis[a][pid]["similar"]]}
                 for a in by_axis if pid in by_axis[a]}
        avg = lg[["min", "pts", "reb", "ast", "pra", "fg3m", "stl", "blk"]].mean().to_dict() if len(lg) else {}
        l10 = lg.tail(10)[["min", "pts", "reb", "ast", "pra", "fg3m"]].mean().to_dict() if len(lg) else {}
        _write(f"players/{pid}.json", {
            "id": pid, "name": info["name"], "team": info["team"], "gp": info["gp"], "season": season,
            "season_avg": avg, "last10_avg": l10, "roles": roles,
            "games": _records(g.drop(columns=["player_id"])),
            "comparables": _records(comps[comps.player_id == pid][["comp_id", "name", "rank", "dist"]]) if not comps.empty else [],
            "predictions": _records(preds[preds.player_id == pid][["slate_date", "game_id", "stat", "book", "line",
                                                                     "model_mean", "p_over_model", "p_over_fair",
                                                                     "edge_over"]]),
            "bets": _records(bets[bets.player_id == pid][["placed_at", "stat", "side", "line", "odds_american",
                                                          "model_p", "market_p", "edge", "stake", "status", "pnl",
                                                          "explanation", "dry_run"]]),
        })
        n += 1
    return n


def upcoming_tips(con, days: int = 4) -> list[dict]:
    """Scheduled tip-offs still ahead (UTC), with game counts, so the page can say when the next
    pick run is even when the newest run was for an earlier slate."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)   # tip_utc is naive UTC
    df = con.execute(
        """SELECT tip_utc, count(*) AS games FROM games
           WHERE tip_utc > ? AND tip_utc < ? AND game_status <> 3
           GROUP BY 1 ORDER BY 1""", [now, now + timedelta(days=days)]).df()
    return _records(df)


def today(con) -> dict:
    run = con.execute("SELECT * FROM agent_runs ORDER BY started_at DESC LIMIT 1").df()
    upcoming = upcoming_tips(con)
    if run.empty:
        return {"run": None, "leans": [], "bets": [], "upcoming": upcoming}
    r = run.iloc[0]
    path = config.DATA_DIR / "agent" / r["run_id"] / "predictions.parquet"
    preds = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    leans = []
    if not preds.empty:
        p = preds.assign(abs_edge=preds["edge_over"].abs()).sort_values("abs_edge", ascending=False)
        p = p.drop_duplicates(["game_id", "player_id", "stat"]).head(40)
        leans = _records(p[["player_id", "player_name", "team_abbr", "opp_abbr", "tip_utc", "stat", "book", "line",
                            "over_american", "under_american", "model_mean", "p_over_model", "p_over_fair",
                            "edge_over"]])
    bets = con.execute("SELECT * FROM paper_bets WHERE run_id = ? ORDER BY ev DESC", [r["run_id"]]).df()
    return {"run": r.to_dict(), "leans": leans, "decisions": slate_decisions(con, r), "upcoming": upcoming,
            "bets": _records(bets[["bet_id", "player_id", "player_name", "team_abbr", "opp_abbr", "tip_utc", "stat",
                                   "side", "line", "odds_american", "model_mean", "model_p", "market_p", "edge", "ev",
                                   "stake", "status", "explanation", "dry_run"]]) if not bets.empty else []}


def slate_decisions(con, run) -> list[dict]:
    """Decisions of every run on the latest run's slate: the newest one for each prop, except
    that a bet stays and a run too late to bet doesn't replace one in time (each run only prices the next games, and the first ones often use up the
    day's stake cap)."""
    same = "= 'dry'" if run["run_type"] == "dry" else "<> 'dry'"
    ids = con.execute(f"SELECT run_id FROM agent_runs WHERE slate_date = ? AND run_type {same} ORDER BY started_at",
                      [run["slate_date"]]).fetchall()
    props: dict[tuple, dict] = {}
    for (run_id,) in ids:
        for d in decisions(con, run_id):
            key = (d["game_id"], d["player_id"], d["stat"])
            old = props.get(key)
            if old is None or d["decision"] == "bet" or (old["decision"] != "bet" and (old["late"] or not d["late"])):
                props[key] = d
    return _in_order(list(props.values()))


def _in_order(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda d: (d["tip_utc"], d["game_id"], d["decision"] != "bet", -abs(d["edge"])))


def decisions(con, run_id: str) -> list[dict]:
    """Every prop the agent priced in a run, with what it decided and why, in plain words.

    One row per (game, player, stat): the side/book that was bet, or else the best expected
    value among those that pass the policy, or else among all. The reason is the first policy
    rule that row fails; rows with a paper bet are 'bet'.
    """
    from .agent.policy import Policy
    from .eval.market import american_to_decimal
    path = config.DATA_DIR / "agent" / run_id / "predictions.parquet"
    if not path.exists():
        return []
    p = pd.read_parquet(path)
    if p.empty:
        return []
    pol = Policy()
    rows = []
    for side in ("over", "under"):
        s = p.copy()
        s["side"] = side
        s["model_p"] = s["p_over_model"] if side == "over" else 1 - s["p_over_model"]
        s["market_p"] = s["p_over_fair"] if side == "over" else 1 - s["p_over_fair"]
        s["odds"] = s["over_american"] if side == "over" else s["under_american"]
        rows.append(s)
    c = pd.concat(rows, ignore_index=True)
    b = american_to_decimal(c["odds"]) - 1
    c["edge"] = c["model_p"] - c["market_p"]
    c["ev"] = c["model_p"] * b - (1 - c["model_p"])
    bets = con.execute("SELECT game_id, player_id, stat, side, book, line, stake, odds_american, explanation, status "
                       "FROM paper_bets WHERE run_id = ?", [run_id]).df()
    bet_key = {(g, int(pl), s): r for g, pl, s, r in zip(bets["game_id"], bets["player_id"], bets["stat"],
                                                         bets.to_dict("records"))}
    taken = set(zip(bets["game_id"], bets["player_id"].astype(int), bets["stat"], bets["side"], bets["book"], bets["line"]))
    c["was_bet"] = [k in taken for k in zip(c["game_id"], c["player_id"].astype(int), c["stat"], c["side"], c["book"], c["line"])]
    run = con.execute("SELECT run_type, started_at FROM agent_runs WHERE run_id = ?", [run_id]).fetchone()
    bet_after = run[1] + timedelta(minutes=config.CUTOFF_MINUTES) if run and run[0] == "pick" else None

    def failed(r) -> list[str]:
        """Every rule the row fails, in the order a reader cares about. The first is "the"
        reason; the rest matter too (a prop waiting for the injury report may also have an
        edge above the cap, so it would still be passed once the report arrives)."""
        out = []
        if bet_after is not None and r.tip_utc <= bet_after:
            out.append("Priced too close to tip-off to bet: the injury news may already be in the line.")
        if not getattr(r, "min_ewm4", 0) >= pol.min_proj_minutes:
            out.append(f"Projected {getattr(r, 'min_ewm4', 0):.0f} minutes: not a rotation player.")
        if (getattr(r, "own_status_code", 0) or 0) > pol.max_own_status:
            out.append("Listed questionable or worse on the injury report.")
        if pol.require_report and not getattr(r, "report_ok", 0) == 1:
            out.append("No injury report in force yet; waits for the run 60 minutes before tip-off.")
        if r.edge > pol.max_edge:
            out.append(f"Edge above the {pol.max_edge:.0%} cap: too large to trust, the market likely knows something (often injury news).")
        elif r.edge < pol.min_edge:
            out.append("Model and market roughly agree; no edge worth taking.")
        elif r.ev < pol.min_ev:
            out.append("The price is too short for the edge.")
        if not (pol.p_min <= r.model_p <= pol.p_max):
            out.append("Probability too extreme to size safely.")
        if getattr(r, "overround", 0) > pol.max_overround:
            out.append("The book's margin on this prop is too large.")
        return out

    # Like the policy: the best price among the rows that pass every rule, if any does.
    c["fails"] = [failed(r) for r in c.itertuples()]
    c["passes"] = [not f for f in c["fails"]]
    best = c.sort_values(["was_bet", "passes", "ev"], ascending=False).drop_duplicates(["game_id", "player_id", "stat"])
    # Bets of other runs count too: the policy allows one per player per game, practice runs kept apart.
    dry = run is not None and run[0] == "dry"
    players_bet = {(g, int(pl)) for g, pl in con.execute(
        "SELECT DISTINCT game_id, player_id FROM paper_bets WHERE dry_run = ?", [dry]).fetchall()}
    out = []
    for r in best.itertuples():
        bet = bet_key.get((r.game_id, int(r.player_id), r.stat))
        fails = r.fails
        if bet:
            decision, reasons = "bet", ["Clear edge over the no-vig market at a fair price."]
        elif fails:
            decision, reasons = "pass", fails
        elif (r.game_id, int(r.player_id)) in players_bet:
            decision, reasons = "pass", ["Another bet on this player in this game: a player's stats are related, so only one is bet."]
        else:
            decision, reasons = "pass", ["Passed the rules but the daily stake cap or an earlier bet came first."]
        reason = reasons[0]
        out.append({
            "late": bet_after is not None and r.tip_utc <= bet_after,
            "game_id": r.game_id, "tip_utc": r.tip_utc, "home": getattr(r, "home_abbr", None),
            "away": getattr(r, "away_abbr", None), "player_id": int(r.player_id), "player_name": r.player_name,
            "team": getattr(r, "team_abbr", None), "stat": r.stat, "line": float(r.line), "book": r.book,
            "side": bet["side"] if bet else r.side, "odds": int(bet["odds_american"]) if bet else int(r.odds),
            "model_mean": float(r.model_mean), "model_p": float(r.model_p), "market_p": float(r.market_p),
            "edge": float(r.edge), "minutes": getattr(r, "min_ewm4", None), "recent_avg": getattr(r, f"{r.stat}_ewm12", None),
            "decision": decision, "reason": reason, "reasons": reasons, "stake": float(bet["stake"]) if bet else None,
            "explanation": bet["explanation"] if bet else None, "status": bet["status"] if bet else None,
        })
    return _in_order(out)


def bets_section(con) -> dict:
    from .agent import scorer
    from .agent.policy import Policy
    ledger = con.execute("SELECT ts, event, amount, balance FROM bankroll_ledger ORDER BY ts, rowid").df()
    bets = con.execute("SELECT * FROM paper_bets ORDER BY placed_at DESC").df()
    keep = ["bet_id", "placed_at", "player_id", "player_name", "team_abbr", "opp_abbr", "stat", "side", "line",
            "odds_american", "model_p", "market_p", "edge", "stake", "status", "actual", "pnl", "clv_p",
            "line_move", "explanation", "dry_run", "policy_version"]
    return {"summary": scorer.summary(con), "summary_dry": scorer.summary(con, dry=True),
            "by_policy": scorer.summary_by_policy(con),
            "ledger": _records(ledger), "bets": _records(bets[keep]) if not bets.empty else [],
            "current_policy": Policy().version}


def models_section(con) -> dict:
    has = lambda t: con.execute("SELECT count(*) FROM duckdb_tables() WHERE table_name = ?", [t]).fetchall()[0][0]
    out: dict = {"main": None, "reliability": [], "ablations": [], "champions": [], "changelog": [], "hypotheses": []}
    if has("eval_runs"):
        run = con.execute("SELECT run_id, created_at, description FROM eval_runs WHERE description = 'phase4 main' "
                          "ORDER BY created_at DESC LIMIT 1").fetchall()
        if run:
            rid = run[0][0]
            res = con.execute("""SELECT model, stat, metric, value, ci_lo, ci_hi, n FROM eval_results
                                 WHERE run_id = ? AND population = 'rotation' AND metric IN
                                 ('nll', 'delta_nll', 'delta_nll_by_player', 'coverage80', 'pit_ks', 'crps', 'ae',
                                  'syn_over_logloss')""", [rid]).df()
            out["main"] = {"run_id": rid, "created_at": run[0][1], "results": _records(res)}
            rel = con.execute("""SELECT model, stat, kind, bin_lo, n, mean_pred, observed FROM eval_reliability
                                 WHERE run_id = ? AND population = 'rotation'""", [rid]).df()
            out["reliability"] = _records(rel)
    if has("eval_ablations"):
        out["ablations"] = _records(con.execute("""SELECT * FROM eval_ablations QUALIFY run_id =
            first_value(run_id) OVER (PARTITION BY model ORDER BY run_id DESC)""").df())
    out["champions"] = _records(con.execute("SELECT version, stat, model_type, trained_through, trained_at, status "
                                            "FROM model_registry WHERE status IN ('champion', 'active') "
                                            "AND model_type <> 'anchored' ORDER BY stat").df())
    anch = con.execute("""SELECT version, trained_at, metrics FROM model_registry WHERE model_type = 'anchored'
                          AND status = 'active' ORDER BY trained_at DESC LIMIT 1""").fetchone()
    out["anchored"] = {"version": anch[0], "trained_at": anch[1], **json.loads(anch[2] or "{}")} if anch else None
    out["changelog"] = _records(con.execute("SELECT * FROM changelog ORDER BY ts DESC LIMIT 30").df())
    out["hypotheses"] = _records(con.execute("SELECT * FROM hypotheses ORDER BY created_at DESC LIMIT 20").df())
    return out


def export_all(con: duckdb.DuckDBPyConnection) -> dict:
    season = _current_season(con)
    cl = clusters(con, season)
    _write("clusters.json", cl)
    n_players = player_files(con, season, cl)
    t = today(con)
    _write("today.json", t)
    b = bets_section(con)
    _write("bets.json", b)
    m = models_section(con)
    _write("models.json", m)
    try:  # an extra page: a problem here must not stop the rest of the export
        from . import performance
        performance.export(con)
    except Exception:
        log.exception("performance page export failed; keeping the previous file")
    from .agent import bankroll
    meta = {"generated_at": datetime.now(timezone.utc).replace(tzinfo=None), "season": season,
            "bankroll": bankroll.balance(con), "open_exposure": bankroll.open_exposure(con),
            "n_players": n_players, "bets_needed": config.EDGE_BAR["min_settled_bets"], "last_run": (t["run"] or {}).get("run_id"),
            "games_in_db": con.execute("SELECT count(*) FROM games WHERE game_status = 3").fetchall()[0][0],
            "player_games": con.execute("SELECT count(*) FROM player_games").fetchall()[0][0]}
    _write("meta.json", meta)
    log.info("dashboard export: %d players", n_players)
    return meta
