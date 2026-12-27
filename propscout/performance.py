"""Data for the dashboard's Performance page: how the model and the paper bets do over time.

Everything is aggregated by calendar week (Monday, ET game dates). Weekly model metrics have
two possible origins behind one function, `weekly_metrics`:

- the `monitor_metrics` table, when the monitoring job has written it ('live' and 'backfill' rows);
- otherwise 'live' rows computed here from what the agent saved at pick time: the model version
  that made each prediction is reloaded, re-applied to the saved features, and scored on the box
  score. Nothing is refitted, so these are the real forecasts, not a simulation.

    propscout export-performance      # rebuild only performance.json
"""
from __future__ import annotations

import logging
from datetime import timedelta
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

from . import config
from .eval import harness, metrics
from .learn import registry, settled

log = logging.getLogger(__name__)

STATS = settled.STATS
WEEK_COLS = ["week_start", "stat", "model_version", "source", "metric", "value", "n"]
# Row-level averages, so weeks served by two versions combine exactly by weighting on n. ECE does not.
MEAN_METRICS = ("nll", "mae", "coverage80")
CALIBRATION_BINS = 20
MIN_BIN = 30       # calibration points on fewer props than this are listed but not drawn
MIN_CI_DATES = 5   # no interval from fewer game dates than this


def _has(con: duckdb.DuckDBPyConnection, table: str) -> bool:
    return bool(con.execute("SELECT count(*) FROM duckdb_tables() WHERE table_name = ?", [table]).fetchone()[0])


def _week(dates: pd.Series) -> pd.Series:
    d = pd.to_datetime(dates)
    return (d - pd.to_timedelta(d.dt.day_of_week, unit="D")).dt.normalize()


# ------------------------------------------------------------------ live predictions
def live_props(con: duckdb.DuckDBPyConnection, data_dir: Path | None = None) -> pd.DataFrame:
    """One row per (game, player, stat) the agent priced and that has been played: the latest real
    pick run before tip-off, with the outcome. Several books can price the same player; one is
    kept, so a player-game counts once."""
    df = settled._pick_runs(Path(data_dir or config.DATA_DIR))  # outcome columns already dropped
    if df.empty:
        return df
    df = df[df["stat"].isin(STATS) & df["p_over_model"].notna()]
    df = df[pd.to_datetime(df["seen_at"]) < pd.to_datetime(df["tip_utc"])]
    df = df.sort_values(["seen_at", "book"]).drop_duplicates(["game_id", "player_id", "stat"], keep="last")
    df = df.merge(settled._outcomes(con), on=["game_id", "player_id"], how="inner")
    df["actual"] = np.select([df["stat"] == s for s in STATS], [df[s] for s in STATS], np.nan)
    return df[df["actual"].notna()].reset_index(drop=True)


def _coverage80(d, y: np.ndarray) -> np.ndarray:
    """Per row, the chance that the randomised PIT lands in [0.1, 0.9]: the harness's coverage80
    (exactly 80% when calibrated, even for small counts) without its random draw."""
    c, i = d.cdf(), np.arange(len(y))
    k = np.clip(y, 0, c.shape[1] - 1)
    hi, lo = c[i, k], np.where(k > 0, c[i, np.maximum(k - 1, 0)], 0.0)
    return np.clip(np.minimum(hi, 0.9) - np.maximum(lo, 0.1), 0, None) / np.clip(hi - lo, 1e-12, None)


def live_players(con: duckdb.DuckDBPyConnection, data_dir: Path | None = None) -> pd.DataFrame:
    """One row per (game, player, stat) for rotation players who played: the features saved by the
    last pick run before tip-off, the version that run used, and the outcome."""
    parts = []
    for f in sorted((Path(data_dir or config.DATA_DIR) / "agent").glob("*-pick-*/features.parquet")):
        if not (f.parent / "predictions.parquet").exists():
            continue
        x, p = pd.read_parquet(f), pd.read_parquet(f.parent / "predictions.parquet")
        if x.empty or p.empty or "model_version" not in p:
            continue
        x = x.drop(columns=[c for c in settled.OUTCOME_COLS if c in x.columns]).assign(seen_at=pd.to_datetime(p["seen_at"]).max())
        x = x[(x["min_ewm4"] >= harness.ROTATION_MIN) & (x["is_warmup"] == 0) & (x["seen_at"] < pd.to_datetime(x["tip_utc"]))]
        x = x[x["games_szn"] >= harness.MIN_PRIOR_GAMES]
        for (stat, version), q in p[p["stat"].isin(STATS)].groupby(["stat", "model_version"]):
            means = q.drop_duplicates(["game_id", "player_id"])[["game_id", "player_id", "model_mean"]]
            parts.append(x[x[f"{stat}_l15"].notna()].assign(stat=stat, model_version=version)
                         .merge(means, on=["game_id", "player_id"], how="left"))  # mean saved only for priced players
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True).sort_values("seen_at")
    df = df.drop_duplicates(["game_id", "player_id", "stat"], keep="last")
    df = df.merge(settled._outcomes(con), on=["game_id", "player_id"], how="inner")
    df["actual"] = np.select([df["stat"] == s for s in STATS], [df[s] for s in STATS], np.nan)
    df["week_start"] = _week(df["game_date"])
    return df.reset_index(drop=True)


def _score(g: pd.DataFrame, stat: str, version: str, path: str | None) -> pd.DataFrame | None:
    """Per-row nll / mae / coverage from the saved model, or None if it can't be trusted to be what ran."""
    file = registry.model_file(path) if path else None
    if file is None or not file.exists():
        log.warning("performance: no saved model for %s; its weeks are left out", version)
        return None
    d = joblib.load(file).predict(g, stat)
    off = float((pd.Series(d.mean(), g.index) - g["model_mean"]).abs().max())
    if off > 0.01:  # the file or features are not what the agent used: don't pass it off as live
        log.warning("performance: %s does not reproduce its saved predictions (max diff %.3f)", version, off)
        return None
    y = g["actual"].to_numpy(int)
    return pd.DataFrame({"week_start": g["week_start"], "nll": metrics.nll(d, y), "mae": np.abs(y - d.mean()),
                         "coverage80": _coverage80(d, y)}, index=g.index)


def compute_live(con: duckdb.DuckDBPyConnection, data_dir: Path | None = None) -> pd.DataFrame:
    """The 'live' nll / mae / coverage80 rows of monitor_metrics, computed on the spot with the same
    population and definitions. (P(over) scores are on the calibration chart, from `live_props`.)"""
    df = live_players(con, data_dir)
    if df.empty:
        return pd.DataFrame(columns=WEEK_COLS)
    reg = {v: (p, t) for v, p, t in con.execute("SELECT version, path, trained_through FROM model_registry").fetchall()}
    rows = []
    for (stat, version), g in df.groupby(["stat", "model_version"]):
        path, through = reg.get(version, (None, None))
        if through is not None:  # never score a model on games it was trained on
            g = g[pd.to_datetime(g["game_date"]) > pd.Timestamp(through)]
        s = _score(g, stat, version, path) if len(g) else None
        if s is None:
            continue
        for week, w in s.groupby("week_start"):
            for m in MEAN_METRICS:
                rows.append({"week_start": week.date(), "stat": stat, "model_version": version, "source": "live",
                             "metric": m, "value": float(w[m].mean()), "n": len(w)})
    return pd.DataFrame(rows, columns=WEEK_COLS)


def weekly_metrics(con: duckdb.DuckDBPyConnection, data_dir: Path | None = None) -> tuple[pd.DataFrame, str]:
    """(rows, origin of the live rows). The one place that knows where weekly metrics come from."""
    table = pd.DataFrame(columns=WEEK_COLS)
    if _has(con, "monitor_metrics"):
        table = con.execute(f"SELECT {', '.join(WEEK_COLS)} FROM monitor_metrics WHERE value IS NOT NULL").df()
        table["week_start"] = pd.to_datetime(table["week_start"]).dt.date
    if (table["source"] == "live").any():
        return table, "monitor_metrics"
    live = compute_live(con, data_dir)
    return (pd.concat([table, live], ignore_index=True) if len(table) else live), "computed"


def weekly_series(rows: pd.DataFrame, last_game) -> list[dict]:
    """One row per stat x source x week, averaging over the versions that served that week."""
    out = []
    rows = rows[rows["metric"].isin(MEAN_METRICS)]
    for (stat, source, week), g in rows.groupby(["stat", "source", "week_start"]):
        r = {"stat": stat, "source": source, "week_start": week, "versions": sorted(g["model_version"].unique()),
             "partial": last_game is not None and pd.Timestamp(week) + timedelta(days=6) > pd.Timestamp(last_game)}
        for m, k in g.groupby("metric"):
            r[m] = float((k["value"] * k["n"]).sum() / k["n"].sum())
            r[f"n_{m}"] = int(k["n"].sum())
        out.append(r)
    return out


# ------------------------------------------------------------------ calibration of P(over)
def _ci(values: np.ndarray, dates: np.ndarray) -> tuple:
    if len(set(dates)) < MIN_CI_DATES:
        return (float(np.mean(values)) if len(values) else None), None, None
    return harness.bootstrap_mean(values, dates)


def calibration(props: pd.DataFrame) -> list[dict]:
    """Predicted vs actual over rate on settled real lines, for the model and the no-vig market."""
    if props.empty:
        return []
    df = props[(props["actual"] != props["line"]) & props["p_over_fair"].notna()]
    out = []
    for stat, g in df.groupby("stat"):
        over, dates = (g["actual"] > g["line"]).to_numpy(float), g["game_date"].to_numpy()
        p = {"model": g["p_over_model"].to_numpy(float), "market": g["p_over_fair"].to_numpy(float)}
        ll = {k: metrics.binary_logloss(v, over) for k, v in p.items()}
        delta, lo, hi = _ci(ll["model"] - ll["market"], dates)
        series = {}
        for k, v in p.items():
            b = np.clip((v * CALIBRATION_BINS).astype(int), 0, CALIBRATION_BINS - 1)
            series[k] = []
            for i in np.unique(b):
                m = b == i
                obs, olo, ohi = _ci(over[m], dates[m])
                series[k].append({"bin_lo": i / CALIBRATION_BINS, "n": int(m.sum()), "mean_pred": float(v[m].mean()),
                                  "observed": obs, "lo": olo, "hi": ohi, "drawn": bool(m.sum() >= MIN_BIN)})
        out.append({"stat": stat, "n": len(g), "first": g["game_date"].min(), "last": g["game_date"].max(),
                    "logloss_model": float(ll["model"].mean()), "logloss_market": float(ll["market"].mean()),
                    "delta": delta, "delta_lo": lo, "delta_hi": hi, "bins": series})
    return out


# ------------------------------------------------------------------ paper bets
def bet_record(con: duckdb.DuckDBPyConnection) -> dict:
    """Settled bankroll bets by game date and by week. Practice (dry) runs are left out, as in the ledger."""
    df = con.execute("""SELECT g.game_date, b.status, b.stake, b.pnl, b.clv_p FROM paper_bets b
                        JOIN games g USING (game_id)
                        WHERE NOT b.dry_run AND b.status IN ('won', 'lost', 'push', 'void') ORDER BY 1""").df()
    n_open = con.execute("SELECT count(*) FROM paper_bets WHERE NOT dry_run AND status = 'open'").fetchone()[0]
    if df.empty:
        return {"days": [], "weeks": [], "open": n_open, "clv": None}
    df.loc[df["status"] == "void", "clv_p"] = float("nan")  # never in play, as in agent/record.py
    df["won"], df["lost"] = df["status"] == "won", df["status"] == "lost"
    agg = dict(bets=("status", "size"), won=("won", "sum"), lost=("lost", "sum"), staked=("stake", "sum"), pnl=("pnl", "sum"))
    days = df.groupby("game_date").agg(**agg).reset_index()
    days["units"] = days["pnl"].cumsum()
    weeks = df.assign(week_start=_week(df["game_date"])).groupby("week_start").agg(
        **agg, clv=("clv_p", "mean"), n_clv=("clv_p", "count")).reset_index()
    weeks["units"] = weeks["pnl"].cumsum()
    c = df[df["clv_p"].notna()]
    mean, lo, hi = _ci(c["clv_p"].to_numpy(), c["game_date"].to_numpy()) if len(c) else (None, None, None)
    return {"days": days.to_dict("records"), "weeks": weeks.to_dict("records"), "open": n_open,
            "clv": {"mean": mean, "lo": lo, "hi": hi, "n": len(c), "n_settled": len(df)}}


# ------------------------------------------------------------------ model versions
def _kind(detail: str) -> str:
    """What a 'champion' changelog row was. Texts come from learn/retrain.py and learn/registry.py."""
    if detail.startswith("promoted:"):
        return "promotion"      # a challenger beat the champion with its whole interval
    if detail.startswith("refresh:"):
        return "refit"          # no challenger won: same configuration, newer data
    return "initial" if detail.startswith("initial") else "manual"


def model_versions(con: duckdb.DuckDBPyConnection) -> list[dict]:
    rows = con.execute("""SELECT c.ts, r.stat, r.version, r.model_type, r.trained_through, c.detail
                          FROM changelog c JOIN model_registry r ON r.version = c.subject
                          WHERE c.kind = 'champion' ORDER BY c.ts""").df()
    return [{**r, "kind": _kind(r["detail"] or "")} for r in rows.to_dict("records")]


def build(con: duckdb.DuckDBPyConnection, data_dir: Path | None = None) -> dict:
    props = live_props(con, data_dir)
    last_game = con.execute("SELECT max(game_date) FROM player_games").fetchone()[0]
    rows, origin = weekly_metrics(con, data_dir)
    return {"generated_at": registry._now(), "last_game": last_game, "target_coverage": 0.8, "live_origin": origin,
            "weekly": weekly_series(rows, last_game), "calibration": calibration(props),
            "min_bin": MIN_BIN, "bets": bet_record(con), "versions": model_versions(con)}


def export(con: duckdb.DuckDBPyConnection) -> dict:
    from .export import _write
    data = build(con)
    _write("performance.json", data)
    return data
