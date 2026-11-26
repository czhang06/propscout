"""Baseline A: a weighted recent average with a simple distribution around it.

Every later model must beat these on the harness, and must beat the market (see
eval/market.py) before any edge is claimed.

Models follow one interface:
    fit(train_df, stat) -> None
    predict(df, stat)   -> Dist
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..eval import dist as D

NORMAL_STATS = {"pts", "pra"}  # high-count stats: normal; the rest are low counts: Poisson
PRIOR_GAMES = 5.0              # shrinks the player's own variance toward the family default


def recent_mean(df: pd.DataFrame, stat: str) -> np.ndarray:
    m = df[f"{stat}_ewm12"]
    for fb in (f"{stat}_l5", f"{stat}_szn"):
        m = m.fillna(df[fb])
    return m.fillna(0).to_numpy(dtype=float)


def _player_var(df: pd.DataFrame, stat: str, mu: np.ndarray, default_var: np.ndarray) -> np.ndarray:
    s = df[f"{stat}_std15"].to_numpy(dtype=float)
    n = np.clip(df["games_szn"].fillna(0).to_numpy(dtype=float), 0, 15)
    own = np.where(np.isfinite(s) & (n >= 2), s ** 2, default_var)
    return (n * own + PRIOR_GAMES * default_var) / (n + PRIOR_GAMES)


class RecentAverage:
    """Baseline A: EWM mean; normal (pts, PRA) or Poisson (counts) around it."""

    name = "baseline_recent_avg"

    def fit(self, train: pd.DataFrame, stat: str) -> None:
        # Normal sd as a multiple of sqrt(mean), estimated once from training data.
        if stat in NORMAL_STATS:
            mu = recent_mean(train, stat)
            r = train[stat].to_numpy(dtype=float) - mu
            ok = mu > 1
            self.k_ = float(np.sqrt(np.mean(r[ok] ** 2 / mu[ok]))) if ok.any() else 1.5

    def predict(self, df: pd.DataFrame, stat: str):
        mu = recent_mean(df, stat)
        K = D.STAT_MAX[stat]
        if stat in NORMAL_STATS:
            var = _player_var(df, stat, mu, (getattr(self, "k_", 1.5) ** 2) * np.clip(mu, 1, None))
            return D.normal(mu, np.sqrt(var), K)
        return D.poisson(mu, K)


class RecentAverageNB:
    """Baseline A+: same mean, negative binomial with shrunk player-specific variance."""

    name = "baseline_recent_avg_nb"

    def fit(self, train: pd.DataFrame, stat: str) -> None:
        mu = recent_mean(train, stat)
        r = train[stat].to_numpy(dtype=float) - mu
        ok = mu > 0.3
        # League-wide variance-to-mean ratio around the recent average.
        self.phi_ = float(np.clip(np.mean(r[ok] ** 2) / np.mean(mu[ok]), 1.0, 10.0)) if ok.any() else 1.5

    def predict(self, df: pd.DataFrame, stat: str):
        mu = np.clip(recent_mean(df, stat), 0.05, None)
        var = _player_var(df, stat, mu, getattr(self, "phi_", 1.5) * mu)
        return D.negbin(mu, var, D.STAT_MAX[stat])


BASELINES = {m.name: m for m in (RecentAverage, RecentAverageNB)}
