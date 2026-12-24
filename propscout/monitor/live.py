"""Score production: what the agent predicted before tip-off against what happened.

The agent saves P(over) and the mean for priced props, not the whole distribution. The
distribution is rebuilt exactly: each run's features.parquet holds the inputs, predictions.parquet
names the model version, and the registry keeps every version's file. A version only scores games
after its trained_through date, and the rebuilt mean is compared with the saved one.
"""
from __future__ import annotations

import logging
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

from .. import config
from ..learn import registry, settled
from . import drift
from . import metrics as MM

log = logging.getLogger(__name__)


def _runs(data_dir: Path, start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(features, predictions) of the pick runs for slates in [start, end)."""
    feats, preds = [], []
    for d in sorted((data_dir / "agent").glob("*-pick-*")):
        day = pd.to_datetime(d.name[:8], format="%Y%m%d", errors="coerce")
        if pd.isna(day) or not start <= day < end or not all(
                (d / f"{n}.parquet").exists() for n in ("features", "predictions")):
            continue  # a run that failed part-way leaves no predictions
        f, p = (pd.read_parquet(d / f"{n}.parquet") for n in ("features", "predictions"))
        if f.empty or p.empty:
            continue
        priced_at = pd.to_datetime(p["seen_at"]).max()
        # Box-score columns in a run's file are not inputs; outcomes are joined from player_games.
        f = f.drop(columns=[c for c in settled.OUTCOME_COLS if c in f.columns])
        feats.append(f.assign(run_id=d.name, priced_at=priced_at))
        preds.append(p[["game_id", "player_id", "stat", "model_version", "model_mean"]].assign(run_id=d.name))
    if not feats:
        return pd.DataFrame(), pd.DataFrame()
    f = pd.concat(feats, ignore_index=True)
    f = f[f["priced_at"] < pd.to_datetime(f["tip_utc"])]
    # A game can sit in several runs; the last one before tip-off is what production ended with.
    f = f.sort_values("priced_at").drop_duplicates(["game_id", "player_id"], keep="last")
    return f, pd.concat(preds, ignore_index=True)


def score(con: duckdb.DuckDBPyConnection, start, end, data_dir: Path | None = None) -> dict:
    """Metrics and drift for the weeks in [start, end) (Mondays). Reads only."""
    data_dir = Path(data_dir or config.DATA_DIR)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    empty = {"metrics": pd.DataFrame(), "drift": pd.DataFrame(), "max_mean_diff": None, "skipped": 0}
    feats, preds = _runs(data_dir, start, end)
    if feats.empty:
        return empty
    feats["week_start"] = MM.week_start(feats["game_date"]).to_numpy()
    versions = preds.drop_duplicates(["run_id", "stat"])[["run_id", "stat", "model_version"]]
    reg = con.execute("SELECT version AS model_version, trained_through, path FROM model_registry").df()
    versions = versions.merge(reg, on="model_version", how="left")

    played = settled._outcomes(con)
    pop = feats[drift.population(feats) & (feats["is_warmup"] == 0)]
    rows = pop.merge(played, on=["game_id", "player_id"], how="inner")

    dist_rows, models, skipped, diffs = [], {}, 0, []
    for v in versions.drop_duplicates("model_version").itertuples():
        runs = versions.loc[versions["model_version"] == v.model_version, "run_id"]
        g = rows[rows["run_id"].isin(runs) & rows[f"{v.stat}_l15"].notna()]
        late = pd.to_datetime(g["game_date"]) > pd.Timestamp(v.trained_through)  # NaT -> False
        skipped += int((~late).sum())
        g = g[late]
        if g.empty:
            continue
        model = joblib.load(registry.model_file(v.path))
        models[v.model_version] = (v.stat, model)
        d = model.predict(g, v.stat)
        s = MM.score_dist(d, g[v.stat])
        s["week_start"], s["stat"], s["model_version"] = g["week_start"].to_numpy(), v.stat, v.model_version
        dist_rows.append(s)
        chk = g[["run_id", "game_id", "player_id"]].assign(mean=d.mean()).merge(
            preds[preds["stat"] == v.stat], on=["run_id", "game_id", "player_id"])
        if len(chk):
            diffs.append(float((chk["mean"] - chk["model_mean"]).abs().max()))
    if skipped:
        log.warning("monitor: %d rows not scored, model trained on or after the game", skipped)
    if not dist_rows:
        return {**empty, "skipped": skipped}
    dist = pd.concat(dist_rows, ignore_index=True)

    metrics = MM.weekly_metrics(dist, _priced(con, data_dir, start, end, versions))
    return {"metrics": metrics, "drift": _drift(con, pop, versions, models),
            "max_mean_diff": max(diffs) if diffs else None, "skipped": skipped}


def _priced(con, data_dir: Path, start, end, versions: pd.DataFrame) -> pd.DataFrame:
    """Settled props with the P(over) production used (after recalibration), one per player and
    stat. Two books quoting the same prop are not two observations."""
    p = settled.build(con, data_dir)
    if p.empty:
        return pd.DataFrame()
    p = p[(p["game_date"] >= start) & (p["game_date"] < end)]
    p = p.sort_values("book").drop_duplicates(["game_id", "player_id", "stat"])
    p = p.merge(versions[["run_id", "stat", "model_version", "trained_through"]], on=["run_id", "stat"])
    p = p[p["game_date"] > pd.to_datetime(p["trained_through"])]
    p["week_start"] = MM.week_start(p["game_date"]).to_numpy()
    return p.rename(columns={"p_over_model": "p"})[MM.KEY + ["p", "went_over"]]


def _drift(con, pop: pd.DataFrame, versions: pd.DataFrame, models: dict) -> pd.DataFrame:
    """Every rotation player the agent had features for, played or not, against the training
    window of the newest model used that week."""
    parts = []
    for wk, cur in pop.groupby("week_start"):
        used = versions[versions["run_id"].isin(cur["run_id"]) & versions["model_version"].isin(list(models))]
        if used.empty:
            continue
        used = used.sort_values("trained_through").drop_duplicates("stat", keep="last")
        feats = drift.watched({models[v][0]: models[v][1] for v in used["model_version"]})
        parts.append(drift.psi_rows(training_window(con, used["trained_through"].max(), feats), cur, feats))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def training_window(con: duckdb.DuckDBPyConnection, through, features: list[str]) -> pd.DataFrame:
    have = {r[0] for r in con.execute("DESCRIBE features").fetchall()}
    cols = [c for c in dict.fromkeys([*features, "min_ewm4", "games_szn"]) if c in have]
    q = ", ".join(f'"{c}"' for c in cols)
    df = con.execute(f"SELECT {q} FROM features WHERE game_date <= ?", [pd.Timestamp(through).date()]).df()
    return df[drift.population(df)]


def check_run(con: duckdb.DuckDBPyConnection, run_id: str, data_dir: Path | None = None) -> pd.DataFrame:
    """PSI for a single agent run's inputs (any run type). For looking into one slate."""
    d = Path(data_dir or config.DATA_DIR) / "agent" / run_id
    f, p = pd.read_parquet(d / "features.parquet"), pd.read_parquet(d / "predictions.parquet")
    f = f[drift.population(f)].assign(week_start=pd.Timestamp(f["game_date"].iloc[0]))
    reg = con.execute("SELECT version, stat, path, trained_through FROM model_registry").df()
    used = reg[reg["version"].isin(p["model_version"].unique())]
    feats = drift.watched({r.stat: joblib.load(registry.model_file(r.path)) for r in used.itertuples()})
    out = drift.psi_rows(training_window(con, used["trained_through"].max(), feats), f, feats)
    return out.sort_values("psi", ascending=False, ignore_index=True)
