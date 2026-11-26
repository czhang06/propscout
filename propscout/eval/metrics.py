"""Scoring rules for full distributions and for P(over line) forecasts."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dist import Dist

EPS = 1e-12


# ------------------------------------------------------------- per-row scores
def nll(d: Dist, y) -> np.ndarray:
    """Negative log probability of the actual outcome (lower is better)."""
    return -np.log(np.clip(d.prob(y), EPS, None))


def crps(d: Dist, y) -> np.ndarray:
    """Discrete CRPS: sum over k of (F(k) - 1{y <= k})^2 (lower is better)."""
    y = np.asarray(y, dtype=int)
    step = (d.support[None, :] >= y[:, None]).astype(float)
    return ((d.cdf() - step) ** 2).sum(axis=1)


def binary_logloss(p, outcome) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    o = np.asarray(outcome, dtype=float)
    return -(o * np.log(p) + (1 - o) * np.log(1 - p))


def brier(p, outcome) -> np.ndarray:
    return (np.asarray(p, dtype=float) - np.asarray(outcome, dtype=float)) ** 2


def randomized_pit(d: Dist, y, rng: np.random.Generator) -> np.ndarray:
    """PIT for discrete outcomes: uniform on [F(y-1), F(y)]. Uniform if calibrated."""
    y = np.asarray(y, dtype=int)
    c = d.cdf()
    idx = np.arange(len(y))
    hi = c[idx, np.clip(y, 0, c.shape[1] - 1)]
    lo = np.where(y > 0, c[idx, np.clip(y - 1, 0, c.shape[1] - 1)], 0.0)
    return lo + rng.uniform(size=len(y)) * (hi - lo)


# ------------------------------------------------------------- summaries
def reliability(p, outcome, bins: int = 10) -> pd.DataFrame:
    """Calibration table: mean predicted vs observed frequency per probability bin."""
    p = np.asarray(p, dtype=float)
    o = np.asarray(outcome, dtype=float)
    b = np.clip((p * bins).astype(int), 0, bins - 1)
    df = pd.DataFrame({"bin": b, "p": p, "o": o}).groupby("bin").agg(
        n=("o", "size"), mean_pred=("p", "mean"), observed=("o", "mean")).reset_index()
    df["bin_lo"] = df["bin"] / bins
    return df[["bin_lo", "n", "mean_pred", "observed"]]


def ece(p, outcome, bins: int = 10) -> float:
    r = reliability(p, outcome, bins)
    return float((r["n"] * (r["mean_pred"] - r["observed"]).abs()).sum() / r["n"].sum())


def interval_coverage(d: Dist, y, lo: float = 0.1, hi: float = 0.9) -> float:
    """Share of outcomes inside the central interval; 0.8 for a calibrated 10-90%."""
    y = np.asarray(y)
    ql, qh = d.quantile(lo), d.quantile(hi)
    return float(((y >= ql) & (y <= qh)).mean())


def pit_ks(pit: np.ndarray) -> float:
    """Kolmogorov-Smirnov distance of PIT values from uniform (0 = perfectly calibrated)."""
    s = np.sort(pit)
    n = len(s)
    if n == 0:
        return float("nan")
    grid = np.arange(1, n + 1) / n
    return float(np.max(np.maximum(grid - s, s - (grid - 1 / n))))
