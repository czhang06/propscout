"""Evaluation harness. Every model is measured here, the same way.

- Rolling-origin evaluation: each month from EVAL_START is scored by a model fit
  only on rows strictly before that month. A model with refit_months = N is refit
  every Nth month and reused in between. Splits are by date only, never shuffled.
- Full-distribution scores on all history (no historical prop lines exist):
  log score (NLL), CRPS, MAE, 10-90% interval coverage, PIT calibration.
- P(over) scores at a *synthetic* line (floor(recent average) + 0.5), clearly
  labelled, until enough real lines have settled.
- Market comparison on real logged lines (closing, no-vig) once they settle.
- Differences vs a reference model carry 95% bootstrap CIs, resampling whole
  game dates (rows on the same night are not independent).
Results go to eval_runs / eval_results / eval_reliability for the dashboard.
"""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timezone

import duckdb
import numpy as np
import pandas as pd

from . import market, metrics
from .dist import Dist

log = logging.getLogger(__name__)

EVAL_START = date(2022, 10, 1)  # first season after the roles warm-up season
MIN_PRIOR_GAMES = 3
ROTATION_MIN = 20.0             # proxy for "would have a prop line"
SCHEMA = """
CREATE TABLE IF NOT EXISTS eval_runs (run_id VARCHAR PRIMARY KEY, created_at TIMESTAMP, description VARCHAR,
    models VARCHAR, stats VARCHAR, start_date DATE, end_date DATE, n_splits INTEGER);
CREATE TABLE IF NOT EXISTS eval_results (run_id VARCHAR, model VARCHAR, stat VARCHAR, population VARCHAR,
    metric VARCHAR, value DOUBLE, ci_lo DOUBLE, ci_hi DOUBLE, n BIGINT, reference VARCHAR);
CREATE TABLE IF NOT EXISTS eval_reliability (run_id VARCHAR, model VARCHAR, stat VARCHAR, population VARCHAR,
    kind VARCHAR, bin_lo DOUBLE, n BIGINT, mean_pred DOUBLE, observed DOUBLE);
"""


# ------------------------------------------------------------------ splits
def monthly_splits(dates: pd.Series, start: date = EVAL_START, end: date | None = None) -> list[tuple]:
    """(test_start, test_end) month blocks covering dates >= start (end exclusive)."""
    d = pd.to_datetime(dates)
    lo = pd.Timestamp(start)
    hi = pd.Timestamp(end) if end else d.max() + pd.Timedelta(days=1)
    months = pd.date_range(lo.to_period("M").to_timestamp(), hi, freq="MS")
    out = []
    for a in months:
        b = min(a + pd.offsets.MonthBegin(1), hi)
        a = max(a, lo)
        if ((d >= a) & (d < b)).any():
            out.append((a, b))
    return out


def eval_mask(df: pd.DataFrame, stat: str) -> pd.Series:
    return ((df["is_warmup"] == 0) & df[stat].notna() & df[f"{stat}_l15"].notna()
            & df["min_ewm4"].notna() & (df["games_szn"] >= MIN_PRIOR_GAMES))


def synthetic_line(df: pd.DataFrame, stat: str) -> np.ndarray:
    from ..models.baselines import recent_mean
    return np.floor(recent_mean(df, stat)) + 0.5


# ------------------------------------------------------------------ bootstrap
def bootstrap_mean(values: np.ndarray, groups: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple:
    """Mean and 95% CI, resampling whole groups (game dates or players)."""
    v = pd.Series(values).groupby(np.asarray(groups)).agg(["sum", "count"])
    s, c = v["sum"].to_numpy(), v["count"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    boots = s[idx].sum(axis=1) / c[idx].sum(axis=1)
    return float(s.sum() / c.sum()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


# ------------------------------------------------------------------ core
@dataclass
class RunResult:
    run_id: str
    rows: pd.DataFrame          # per-row scores, all models
    summary: pd.DataFrame       # one row per (model, stat, population, metric)
    reliability: pd.DataFrame
    fit_seconds: dict = field(default_factory=dict)  # (model, stat) -> seconds spent in fit()


def score_rows(d: Dist, test: pd.DataFrame, stat: str, rng: np.random.Generator) -> pd.DataFrame:
    y = test[stat].to_numpy(dtype=int)
    mean = d.mean()
    line = synthetic_line(test, stat)
    p_over = d.p_over(line)
    return pd.DataFrame({
        "game_date": test["game_date"].to_numpy(), "game_id": test["game_id"].to_numpy(),
        "player_id": test["player_id"].to_numpy(), "y": y, "mean": mean,
        "nll": metrics.nll(d, y), "crps": metrics.crps(d, y),
        "ae": np.abs(y - mean), "se": (y - mean) ** 2,
        "in80": (y >= d.quantile(0.1)) & (y <= d.quantile(0.9)),  # integer interval: >80% for low counts
        "pit": (pit := metrics.randomized_pit(d, y, rng)),
        "pit80": (pit >= 0.1) & (pit <= 0.9),  # exactly 80% when calibrated, even for small counts
        "line": line, "p_over": p_over, "went_over": (y > line).astype(float),
        "rotation": (test["min_ewm4"] >= ROTATION_MIN).to_numpy(),
    })


def run(df: pd.DataFrame, models: list, stats: list[str], start: date = EVAL_START,
        end: date | None = None, reference: str | None = None, seed: int = 0) -> RunResult:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    rng = np.random.default_rng(seed)
    rows = []
    fit_seconds: dict = {}
    dates = pd.to_datetime(df["game_date"])
    for stat in stats:
        mask = eval_mask(df, stat)
        splits = monthly_splits(dates[mask], start, end)
        for model in models:
            # Slow models can refit every N months; a fit only ever sees rows before the
            # first month it is used for, so this is conservative, never leaky.
            every = max(1, int(getattr(model, "refit_months", 1)))
            for i, (a, b) in enumerate(splits):
                test = df[mask & (dates >= a) & (dates < b)]
                if test.empty:
                    continue
                if i % every == 0:
                    t0 = time.perf_counter()
                    model.fit(df[(dates < a) & df[stat].notna()], stat)
                    key = (model.name, stat)
                    fit_seconds[key] = fit_seconds.get(key, 0.0) + time.perf_counter() - t0
                r = score_rows(model.predict(test, stat), test, stat, rng)
                r["model"], r["stat"] = model.name, stat
                rows.append(r)
            log.info("%s %s: %d splits", model.name, stat, len(splits))
    rows = pd.concat(rows, ignore_index=True)
    summary, rel = summarize(rows, reference or models[0].name)
    return RunResult(run_id, rows, summary, rel, fit_seconds)


def summarize(rows: pd.DataFrame, reference: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    out, rel = [], []
    for (model, stat), g in rows.groupby(["model", "stat"]):
        for pop, gp in (("all", g), ("rotation", g[g["rotation"]])):
            if gp.empty:
                continue
            dates = gp["game_date"].to_numpy()
            n = len(gp)
            def add(metric, value, lo=np.nan, hi=np.nan, ref=None):
                out.append({"model": model, "stat": stat, "population": pop, "metric": metric,
                            "value": value, "ci_lo": lo, "ci_hi": hi, "n": n, "reference": ref})
            for m in ("nll", "crps", "ae"):
                add(m, *bootstrap_mean(gp[m].to_numpy(), dates))
            add("rmse", float(np.sqrt(gp["se"].mean())))
            add("coverage80", float(gp["pit80"].mean()))
            add("coverage80_integer", float(gp["in80"].mean()))
            add("pit_ks", metrics.pit_ks(gp["pit"].to_numpy()))
            add("bias", float((gp["y"] - gp["mean"]).mean()))
            add("syn_over_logloss", *bootstrap_mean(metrics.binary_logloss(gp["p_over"], gp["went_over"]), dates))
            add("syn_over_brier", *bootstrap_mean(metrics.brier(gp["p_over"], gp["went_over"]), dates))
            add("syn_over_ece", metrics.ece(gp["p_over"], gp["went_over"]))
            add("syn_over_rate", float(gp["went_over"].mean()))
            r = metrics.reliability(gp["p_over"], gp["went_over"])
            r[["model", "stat", "population", "kind"]] = [model, stat, pop, "synthetic_over"]
            rel.append(r)
            hist = np.histogram(gp["pit"], bins=10, range=(0, 1))[0]
            rel.append(pd.DataFrame({"model": model, "stat": stat, "population": pop, "kind": "pit",
                                     "bin_lo": np.arange(10) / 10, "n": hist, "mean_pred": np.nan,
                                     "observed": hist / hist.sum()}))
            # Paired difference vs the reference model (negative = better than reference).
            if model != reference:
                ref = rows[(rows["model"] == reference) & (rows["stat"] == stat)]
                if pop == "rotation":
                    ref = ref[ref["rotation"]]
                j = gp.merge(ref, on=["game_id", "player_id"], suffixes=("", "_ref"))
                if len(j):
                    for m in ("nll", "crps"):
                        diff = (j[m] - j[f"{m}_ref"]).to_numpy()
                        # Rows share both a night (date) and a player across nights; report the
                        # CI from each clustering and judge a difference by the wider one.
                        add(f"delta_{m}", *bootstrap_mean(diff, j["game_date"].to_numpy()), ref=reference)
                        add(f"delta_{m}_by_player", *bootstrap_mean(diff, j["player_id"].to_numpy()), ref=reference)
    return pd.DataFrame(out), pd.concat(rel, ignore_index=True)


# ------------------------------------------------------------------ market
def market_eval(con: duckdb.DuckDBPyConnection, feats: pd.DataFrame, models: list, which: str = "close") -> pd.DataFrame:
    """Model P(over) vs no-vig market P(over) on settled logged lines."""
    lines = market.lined_rows(con, which)
    if lines.empty or not lines["settled"].any():
        return pd.DataFrame()
    lines = lines[lines["settled"] & lines["went_over"].notna()]
    out = []
    for stat, ls in lines.groupby("stat"):
        j = ls.merge(feats, on=["game_id", "player_id"], how="inner", suffixes=("", "_f"))
        if j.empty:
            continue
        o = j["went_over"].to_numpy()
        res = {"market_fair": j["p_over_fair"].to_numpy()}
        for m in models:
            m.fit(feats[pd.to_datetime(feats["game_date"]) < j["game_date"].min()], stat)
            res[m.name] = m.predict(j, stat).p_over(j["line"].to_numpy())
        for name, p in res.items():
            out.append({"model": name, "stat": stat, "n": len(j),
                        "logloss": float(metrics.binary_logloss(p, o).mean()),
                        "brier": float(metrics.brier(p, o).mean())})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ storage
def save(con: duckdb.DuckDBPyConnection, res: RunResult, description: str, stats: list[str]) -> None:
    con.execute(SCHEMA)
    models = sorted(res.rows["model"].unique())
    con.execute("INSERT INTO eval_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)", [
        res.run_id, datetime.now(timezone.utc).replace(tzinfo=None), description, ",".join(models),
        ",".join(stats), pd.Timestamp(res.rows["game_date"].min()).date(),
        pd.Timestamp(res.rows["game_date"].max()).date(), int(res.rows["game_date"].nunique())])
    s = res.summary.assign(run_id=res.run_id)[["run_id", "model", "stat", "population", "metric", "value",
                                                "ci_lo", "ci_hi", "n", "reference"]]
    r = res.reliability.assign(run_id=res.run_id)[["run_id", "model", "stat", "population", "kind", "bin_lo",
                                                    "n", "mean_pred", "observed"]]
    for name, frame in (("eval_results", s), ("eval_reliability", r)):
        con.register("_f", frame)
        try:
            con.execute(f"INSERT INTO {name} SELECT * FROM _f")
        finally:
            con.unregister("_f")
