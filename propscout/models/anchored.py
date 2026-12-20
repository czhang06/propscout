"""Market-anchored probability: the no-vig market moves only as far as the model has earned.

    logit P(over) = logit(p_market)
                    + (b0 + b_seg) + (beta0 + beta_seg) * (logit p_model - logit p_market)
                    + gamma . context

A MAP logistic regression with Gaussian priors: global terms get a loose prior,
segment deviations a tight one (partial pooling), so a segment with little data
falls back to the global values. With every coefficient at zero the output is the
market probability exactly. Fit weekly, walk-forward, on settled lines
(learn/settled.py); a segment is "eligible" for bets only if, on data from before
the bet date, its out-of-sample log loss beats the market with the whole 95% CI
below zero.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ..eval import harness, metrics

EPS = 1e-4
SIGMA_GLOBAL = 1.0      # prior sd for the global intercept and model weight
SIGMA_SEGMENT = 0.1     # prior sd for each segment deviation (pooling strength; 0.25 overfit in the Dec backtest)
SIGMA_CONTEXT = 0.3     # prior sd for standardized context coefficients
MIN_SEGMENT_ROWS = 150  # out-of-sample rows a segment needs before it can be eligible


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


@dataclass
class Anchored:
    context: tuple[str, ...] = ()
    sigma_segment: float = SIGMA_SEGMENT
    segments_: list[str] = field(default_factory=list)
    coef_: dict = field(default_factory=dict)
    ctx_mean_: np.ndarray | None = None
    ctx_sd_: np.ndarray | None = None
    n_train_: int = 0

    # -------------------------------------------------------------- design
    def _design(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        off = logit(df["p_over_fair"])
        z = logit(df["p_over_model"]) - off
        seg = df["segment"].map({s: i for i, s in enumerate(self.segments_)}).fillna(-1).astype(int).to_numpy()
        S = len(self.segments_)
        onehot = np.zeros((len(df), S))
        known = seg >= 0
        onehot[np.where(known)[0], seg[known]] = 1.0
        C = np.zeros((len(df), 0))
        if self.context:
            C = (df[list(self.context)].to_numpy(float) - self.ctx_mean_) / self.ctx_sd_
        X = np.column_stack([np.ones(len(df)), z, onehot, onehot * z[:, None], C])
        return X, off, z

    def _prior_sd(self) -> np.ndarray:
        S = len(self.segments_)
        return np.concatenate([[SIGMA_GLOBAL, SIGMA_GLOBAL], np.full(2 * S, self.sigma_segment),
                               np.full(len(self.context), SIGMA_CONTEXT)])

    # -------------------------------------------------------------- fit
    def fit(self, df: pd.DataFrame) -> "Anchored":
        self.segments_ = sorted(df["segment"].unique())
        if self.context:
            C = df[list(self.context)].to_numpy(float)
            self.ctx_mean_, self.ctx_sd_ = C.mean(0), C.std(0)
            self.ctx_sd_[self.ctx_sd_ == 0] = 1.0
        X, off, _ = self._design(df)
        y = df["went_over"].to_numpy(float)
        prec = 1.0 / self._prior_sd() ** 2

        def f(w):
            eta = off + X @ w
            p = sigmoid(eta)
            nll = np.sum(np.logaddexp(0, eta) - y * eta)
            return nll + 0.5 * np.sum(prec * w * w), X.T @ (p - y) + prec * w

        w = minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x
        S = len(self.segments_)
        self.coef_ = {"b0": w[0], "beta0": w[1], "b_seg": dict(zip(self.segments_, w[2:2 + S])),
                      "beta_seg": dict(zip(self.segments_, w[2 + S:2 + 2 * S])),
                      "gamma": dict(zip(self.context, w[2 + 2 * S:]))}
        self._w = w
        self.n_train_ = len(df)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X, off, _ = self._design(df)
        return sigmoid(off + X @ self._w)

    def segment_table(self) -> pd.DataFrame:
        c = self.coef_
        return pd.DataFrame({"segment": self.segments_,
                             "bias": [c["b0"] + c["b_seg"][s] for s in self.segments_],
                             "beta": [c["beta0"] + c["beta_seg"][s] for s in self.segments_]})


# ------------------------------------------------------------------ walk-forward
def week_start(d) -> pd.Series:
    d = pd.to_datetime(d)
    return (d - pd.to_timedelta(d.dt.day_of_week, unit="D")).dt.normalize()


def walk_forward(df: pd.DataFrame, context: tuple[str, ...] = (), min_train: int = 1500,
                 sigma_segment: float = SIGMA_SEGMENT) -> pd.DataFrame:
    """Refit at the start of each week on every row from earlier weeks; predict that week."""
    df = df.copy()
    df["week"] = week_start(df["game_date"])
    out = []
    for wk in sorted(df["week"].unique()):
        train, test = df[df["week"] < wk], df[df["week"] == wk]
        if len(train) < min_train or test.empty:
            continue
        m = Anchored(context=context, sigma_segment=sigma_segment).fit(train)
        out.append(test.assign(p_anchored=m.predict(test), fit_rows=len(train)))
    return pd.concat(out, ignore_index=True) if out else df.iloc[0:0].assign(p_anchored=np.nan)


def compare(pred: pd.DataFrame, col: str = "p_anchored", against: str = "p_over_fair",
            by: str | None = None) -> pd.DataFrame:
    """Mean log loss difference (col minus against) with a 95% CI resampling game dates."""
    groups = [("all", pred)] if by is None else list(pred.groupby(by))
    rows = []
    for name, g in groups:
        d = metrics.binary_logloss(g[col], g["went_over"]) - metrics.binary_logloss(g[against], g["went_over"])
        m, lo, hi = harness.bootstrap_mean(d, g["game_date"].to_numpy())
        rows.append({"group": name, "n": len(g), "logloss": float(metrics.binary_logloss(g[col], g["went_over"]).mean()),
                     "market": float(metrics.binary_logloss(g[against], g["went_over"]).mean()),
                     "delta": m, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def eligible_segments(pred: pd.DataFrame, before=None, min_rows: int = MIN_SEGMENT_ROWS) -> pd.DataFrame:
    """Segments whose out-of-sample anchored log loss beat the market (CI below zero),
    using only walk-forward predictions for games before `before`."""
    p = pred if before is None else pred[pd.to_datetime(pred["game_date"]) < pd.Timestamp(before)]
    if p.empty:
        return pd.DataFrame(columns=["segment", "n", "logloss", "market", "delta", "ci_lo", "ci_hi", "eligible"])
    t = compare(p, by="segment")
    t["eligible"] = (t["n"] >= min_rows) & (t["ci_hi"] < 0)
    return t.rename(columns={"group": "segment"})
