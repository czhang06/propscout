"""Average of several models' predictive distributions (a mixture of their pmfs).

Experimental: used to check whether LightGBM + the PyTorch MLP beats LightGBM alone.
Each member is fit on the same training rows the harness passes in.
"""
from __future__ import annotations

import numpy as np

from ..eval.dist import Dist


class PmfAverage:
    def __init__(self, members: list, weights: list[float] | None = None, name: str | None = None):
        self.members = members
        self.weights = np.asarray(weights or [1.0] * len(members), dtype=float)
        self.weights /= self.weights.sum()
        self.name = name or "avg(" + "+".join(m.name for m in members) + ")"
        self.refit_months = max(int(getattr(m, "refit_months", 1)) for m in members)

    def fit(self, train, stat: str) -> None:
        for m in self.members:
            m.fit(train, stat)

    def predict(self, df, stat: str) -> Dist:
        return Dist(sum(w * m.predict(df, stat).pmf for w, m in zip(self.weights, self.members)))

    def predict_mean(self, df):
        return sum(w * m.predict_mean(df) for w, m in zip(self.weights, self.members))
