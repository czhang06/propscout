"""Predictive distributions over integer stat outcomes.

Every model returns a Dist: one probability mass function per row over the
support 0..K-1 (the last bin absorbs the upper tail). P(over line) is then read
straight off the distribution, and every metric works the same for every model.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

STAT_MAX = {"pts": 90, "pra": 120, "reb": 40, "ast": 35, "stl": 15, "blk": 15, "fg3m": 20}


class Dist:
    def __init__(self, pmf: np.ndarray):
        pmf = np.asarray(pmf, dtype=float)
        pmf = np.clip(pmf, 0, None)
        self.pmf = pmf / pmf.sum(axis=1, keepdims=True)
        self.support = np.arange(pmf.shape[1])

    def __len__(self):
        return self.pmf.shape[0]

    def subset(self, mask) -> "Dist":
        return Dist(self.pmf[mask])

    def cdf(self) -> np.ndarray:
        return np.cumsum(self.pmf, axis=1)

    def mean(self) -> np.ndarray:
        return self.pmf @ self.support

    def var(self) -> np.ndarray:
        m = self.mean()
        return self.pmf @ (self.support ** 2) - m ** 2

    def prob(self, y) -> np.ndarray:
        y = np.clip(np.asarray(y, dtype=int), 0, self.pmf.shape[1] - 1)
        return self.pmf[np.arange(len(y)), y]

    def p_over(self, line) -> np.ndarray:
        """P(Y > line). Half-point lines never push; for whole-number lines a push
        (Y == line) is excluded from both sides, so this returns P(over | no push)."""
        line = np.asarray(line, dtype=float)
        c = self.cdf()
        k = np.clip(np.floor(line).astype(int), 0, c.shape[1] - 1)
        p_le = c[np.arange(len(line)), k]
        over = 1.0 - p_le
        whole = np.isclose(line, np.round(line))
        push = np.where(whole, self.prob(np.round(line)), 0.0)
        return np.where(whole, over / np.clip(1.0 - push, 1e-12, None), over)

    def quantile(self, q: float) -> np.ndarray:
        return (self.cdf() >= q).argmax(axis=1)


def _tail_fold(pmf: np.ndarray, total_mass_fn) -> np.ndarray:
    """Put any mass beyond the last bin into the last bin."""
    pmf[:, -1] += np.clip(1.0 - pmf.sum(axis=1), 0, None)
    return pmf


def poisson(mu: np.ndarray, K: int) -> Dist:
    mu = np.clip(np.asarray(mu, dtype=float), 1e-6, None)[:, None]
    k = np.arange(K)[None, :]
    pmf = stats.poisson.pmf(k, mu)
    return Dist(_tail_fold(pmf, None))


def negbin(mu: np.ndarray, var: np.ndarray, K: int) -> Dist:
    """Moment-matched negative binomial; falls back to Poisson where var <= mean."""
    mu = np.clip(np.asarray(mu, dtype=float), 1e-6, None)
    var = np.asarray(var, dtype=float)
    over = np.isfinite(var) & (var > mu * 1.01)
    pmf = np.empty((len(mu), K))
    k = np.arange(K)[None, :]
    if over.any():
        n = mu[over] ** 2 / (var[over] - mu[over])
        p = n / (n + mu[over])
        pmf[over] = stats.nbinom.pmf(k, n[:, None], p[:, None])
    if (~over).any():
        pmf[~over] = stats.poisson.pmf(k, mu[~over][:, None])
    return Dist(_tail_fold(pmf, None))


def normal(mu: np.ndarray, sd: np.ndarray, K: int) -> Dist:
    """Normal discretised to integers with a continuity correction, floored at 0."""
    mu = np.asarray(mu, dtype=float)[:, None]
    sd = np.clip(np.asarray(sd, dtype=float), 0.5, None)[:, None]
    edges = np.arange(K + 1) - 0.5
    cdf = stats.norm.cdf((edges[None, :] - mu) / sd)
    cdf[:, 0] = 0.0       # everything below 0.5 goes to Y=0
    cdf[:, -1] = 1.0      # everything above the last edge goes to the last bin
    return Dist(np.diff(cdf, axis=1))
