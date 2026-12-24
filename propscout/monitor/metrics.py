"""Weekly scores and the population stability index. Pure functions, no database."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..eval import metrics as M
from ..eval.dist import Dist

METRICS = ("nll", "mae", "coverage80", "ece_over", "logloss_over")
KEY = ["week_start", "stat", "model_version"]


def week_start(dates) -> pd.Series:
    """Monday of each (ET) game date. The weekly retrain runs on Monday morning, so a week
    normally holds one model version."""
    d = pd.to_datetime(pd.Series(dates)).dt.normalize()
    return d - pd.to_timedelta(d.dt.dayofweek, unit="D")


def central_coverage(d: Dist, y, lo: float = 0.1, hi: float = 0.9) -> np.ndarray:
    """Per row: the chance that the randomized PIT falls in [lo, hi].

    Same expectation as the harness's coverage80 (exactly 0.8 when calibrated, even for small
    counts, where a plain integer interval over-covers) but with no random draw, so a rerun
    gives the same number."""
    y = np.asarray(y, dtype=int)
    c = d.cdf()
    i, k = np.arange(len(y)), np.clip(y, 0, c.shape[1] - 1)
    top = c[i, k]
    bottom = np.where(k > 0, c[i, np.maximum(k - 1, 0)], 0.0)
    width = np.clip(top - bottom, 1e-12, None)
    return np.clip(np.minimum(top, hi) - np.maximum(bottom, lo), 0, None) / width


def score_dist(d: Dist, y) -> pd.DataFrame:
    y = np.asarray(y, dtype=int)
    return pd.DataFrame({"nll": M.nll(d, y), "ae": np.abs(y - d.mean()), "cov80": central_coverage(d, y)})


def weekly_metrics(dist_rows: pd.DataFrame, over_rows: pd.DataFrame) -> pd.DataFrame:
    """Tidy (week_start, stat, model_version, metric, value, n).

    dist_rows: KEY + nll, ae, cov80 (one row per player-game)
    over_rows: KEY + p, went_over   (one row per prop, pushes removed)"""
    out = []
    for name, col in (("nll", "nll"), ("mae", "ae"), ("coverage80", "cov80")):
        if len(dist_rows):
            g = dist_rows.groupby(KEY)[col].agg(value="mean", n="size").reset_index()
            out.append(g.assign(metric=name))
    if len(over_rows):
        for key, g in over_rows.groupby(KEY):
            for name, v in (("ece_over", M.ece(g["p"], g["went_over"])),
                            ("logloss_over", float(M.binary_logloss(g["p"], g["went_over"]).mean()))):
                out.append(pd.DataFrame([{**dict(zip(KEY, key)), "metric": name, "value": v, "n": len(g)}]))
    cols = KEY + ["metric", "value", "n"]
    return pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)


class PSIReference:
    """Bins fixed on the training window: deciles, or one bin per value when there are at most
    10 distinct values (flags). Missing values and values never seen in training get their own
    bins, so a feed that stops filling a column shows up as drift.
    PSI = sum((cur - ref) * ln(cur / ref)) over bins."""

    FLOOR = 1e-4  # an empty bin would make the log infinite

    def __init__(self, values, bins: int = 10):
        v = np.asarray(values, dtype=float)
        ok = v[~np.isnan(v)]
        u = np.unique(ok)
        self.values = u if len(u) <= bins else None
        # A value equal to an edge falls in the bin below it, so a spike (e.g. zeros) at the
        # bottom of the range keeps a bin to itself.
        self.edges = u if self.values is not None else np.unique(np.quantile(ok, np.arange(1, bins) / bins))
        self.share = self._share(v)
        self.n = len(v)

    def _share(self, v: np.ndarray) -> np.ndarray:
        k = len(self.edges)
        idx = np.searchsorted(self.edges, v, side="left")
        if self.values is not None:
            idx = np.where(np.isin(v, self.values), idx, k)  # k: a value training never had
        idx = np.where(np.isnan(v), k + 1, idx)
        return np.bincount(idx, minlength=k + 2) / max(len(v), 1)

    def psi(self, values) -> float:
        v = np.asarray(values, dtype=float)
        if len(v) == 0 or self.n == 0:
            return float("nan")
        cur, ref = np.clip(self._share(v), self.FLOOR, None), np.clip(self.share, self.FLOOR, None)
        return float(((cur - ref) * np.log(cur / ref)).sum())
