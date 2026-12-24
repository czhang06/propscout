"""Alert thresholds and rules. Change a number here and rerun; nothing else hard-codes one."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Thresholds:
    # Metric rules need this many player-games (or props) in the week. The All-Star week and the
    # late playoffs fall below it, and are stored but never judged.
    min_n: int = 300
    coverage_lo: float = 0.70
    coverage_hi: float = 0.90
    # Alert when a stat's weekly NLL is more than this above its trailing mean.
    nll_margin: float = 0.10
    nll_weeks: int = 4           # trailing weeks averaged (only weeks with min_n count)
    nll_min_weeks: int = 3       # fewer than this: no baseline yet, no NLL rule
    nll_lookback_weeks: int = 8  # so October is never compared with last spring's playoffs
    ece_max: float = 0.10
    psi_max: float = 0.20        # the usual "significant shift" level
    psi_min_n: int = 150         # with 10 bins, noise alone gives about 9/n, so 0.06 here


THRESHOLDS = Thresholds()
ALERT_COLS = ["week_start", "source", "stat", "rule", "feature", "value", "threshold", "n", "message"]


def pooled(metrics: pd.DataFrame) -> pd.DataFrame:
    """One value per (source, week, stat, metric): model versions that share a week are averaged
    by n. A version refresh must not reset the trailing baseline."""
    m = metrics.assign(week_start=pd.to_datetime(metrics["week_start"]), _s=metrics["value"] * metrics["n"])
    g = m.groupby(["source", "stat", "metric", "week_start"], as_index=False)[["_s", "n"]].sum()
    g["value"] = g["_s"] / g["n"]
    return g.drop(columns="_s")


def trailing_nll(week: pd.Timestamp, hist: pd.DataFrame, t: Thresholds) -> float | None:
    """n-weighted mean of the last few judged weeks before `week`, or None without enough of them."""
    h = hist[(hist["week_start"] < week) & (hist["n"] >= t.min_n)
             & (hist["week_start"] >= week - pd.Timedelta(weeks=t.nll_lookback_weeks))]
    h = h.sort_values("week_start").tail(t.nll_weeks)
    return float(np.average(h["value"], weights=h["n"])) if len(h) >= t.nll_min_weeks else None


def evaluate(metrics: pd.DataFrame, drift: pd.DataFrame, t: Thresholds = THRESHOLDS) -> pd.DataFrame:
    """Every alert for every week given. metrics needs earlier weeks too, for the NLL baseline.
    A value exactly on a threshold does not alert."""
    out: list[dict] = []

    def add(r, rule, limit, message, feature="", stat=None):
        out.append({"week_start": r.week_start, "source": r.source, "stat": stat or r.stat, "rule": rule,
                    "feature": feature, "value": float(r.value), "threshold": float(limit), "n": int(r.n),
                    "message": message})

    if len(metrics):
        p = pooled(metrics)
        for (_, stat, metric), g in p.groupby(["source", "stat", "metric"]):
            for r in g[g["n"] >= t.min_n].itertuples():
                if metric == "coverage80" and not t.coverage_lo <= r.value <= t.coverage_hi:
                    limit = t.coverage_lo if r.value < t.coverage_lo else t.coverage_hi
                    add(r, "coverage", limit, f"{stat}: 80% interval covered {r.value:.1%} of results")
                elif metric == "ece_over" and r.value > t.ece_max:
                    add(r, "calibration", t.ece_max, f"{stat}: P(over) is off by {r.value:.3f} on average")
                elif metric == "nll":
                    base = trailing_nll(r.week_start, g, t)
                    if base is not None and r.value > base + t.nll_margin:
                        add(r, "nll", base + t.nll_margin,
                            f"{stat}: NLL {r.value:.3f} vs {base:.3f} over the weeks before")
    if len(drift):
        d = drift.assign(week_start=pd.to_datetime(drift["week_start"]), value=drift["psi"])
        for r in d[(d["n"] >= t.psi_min_n) & (d["psi"] > t.psi_max)].itertuples():
            add(r, "drift", t.psi_max, f"input {r.feature}: PSI {r.psi:.2f} vs the training window",
                feature=r.feature, stat="all")
    df = pd.DataFrame(out, columns=ALERT_COLS)
    df["week_start"] = pd.to_datetime(df["week_start"])  # stays a date column with no alerts
    return df.sort_values(["week_start", "source", "rule", "stat", "feature"]).reset_index(drop=True)
