"""LightGBM distribution model: a Poisson-objective mean model on every feature,
plus a second model for the variance, combined into a negative binomial.

Training rows are split by date: the oldest ~90% fit the mean model (with early
stopping on the newest ~10%); the newest 10% also train the variance model on
squared residuals the mean model has not seen. The mean model is then refit on
all rows with 10% more trees than early stopping chose (at least 50).

With shape="half_normal" the prediction is the average of that negative binomial and a normal
with the same mean and variance, cut off at 0 (which raises the mean slightly). For points and points +
rebounds + assists the negative binomial alone leans too far right and makes games of 0-2 too rare.

Feature groups come from the feature_groups table, so ablations drop whole
groups by name.
"""
from __future__ import annotations

import logging

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..eval import dist as D

log = logging.getLogger(__name__)

MEAN_PARAMS = dict(objective="poisson", learning_rate=0.05, num_leaves=31, min_child_samples=200,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=2.0,
                   n_estimators=1500, verbose=-1, n_jobs=-1)
VAR_PARAMS = dict(objective="poisson", learning_rate=0.05, num_leaves=15, min_child_samples=500,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=5.0,
                  n_estimators=300, verbose=-1, n_jobs=-1)
CATEGORICAL = ("tag_scoring", "tag_playmaking", "tag_rebounding", "tag_consistency", "tag_minutes")


class LGBMDistribution:
    name = "lgbm_nb"
    refit_months = 3

    def __init__(self, feature_groups: dict[str, list[str]], exclude_groups: tuple[str, ...] = (),
                 holdout_frac: float = 0.1, max_train_rows: int = 300_000, seed: int = 0,
                 shape: str = "negbin"):
        if shape not in ("negbin", "half_normal"):
            raise ValueError(f"unknown shape {shape!r}")
        self.shape = shape
        self.groups = feature_groups
        self.exclude_groups = tuple(exclude_groups)
        self.holdout_frac = holdout_frac
        self.max_train_rows = max_train_rows
        self.seed = seed
        if exclude_groups:
            self.name = f"{self.name}-no_{'+'.join(exclude_groups)}"
        if shape != "negbin":
            self.name = f"{self.name}-{shape}"

    def _X(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.features_].astype(float)
        for c in self.cat_:
            X[c] = X[c].fillna(-1).astype(int).astype("category").cat.set_categories(range(-1, 8))
        return X

    def fit(self, train: pd.DataFrame, stat: str) -> None:
        train = train.dropna(subset=[stat]).sort_values("game_date")
        if len(train) > self.max_train_rows:
            train = train.tail(self.max_train_rows)
        feats = [c for g, cols in self.groups.items() if g not in self.exclude_groups for c in cols]
        self.features_ = [c for c in dict.fromkeys(feats) if c in train.columns]
        self.cat_ = [c for c in CATEGORICAL if c in self.features_]
        cut = int(len(train) * (1 - self.holdout_frac))
        early, late = train.iloc[:cut], train.iloc[cut:]
        y_e, y_l = early[stat].to_numpy(float), late[stat].to_numpy(float)
        m = lgb.LGBMRegressor(random_state=self.seed, **MEAN_PARAMS)
        m.fit(self._X(early), y_e, eval_set=[(self._X(late), y_l)],
              callbacks=[lgb.early_stopping(50, verbose=False)])
        self.best_iter_ = int(m.best_iteration_ or MEAN_PARAMS["n_estimators"])
        # Variance model on out-of-sample squared residuals (the late block).
        mu_l = m.predict(self._X(late), num_iteration=self.best_iter_)
        Xv = self._X(late).assign(_mu=mu_l)
        self.var_model_ = lgb.LGBMRegressor(random_state=self.seed, **VAR_PARAMS).fit(Xv, (y_l - mu_l) ** 2)
        # Final mean model on all rows with 10% more trees than early stopping chose.
        params = {**MEAN_PARAMS, "n_estimators": max(50, int(self.best_iter_ * 1.1))}
        self.mean_model_ = lgb.LGBMRegressor(random_state=self.seed, **params).fit(
            self._X(train), train[stat].to_numpy(float))
        log.info("lgbm %s: %d rows, %d features, %d trees", stat, len(train), len(self.features_), self.best_iter_)

    def predict_mean(self, df: pd.DataFrame) -> np.ndarray:
        return self.mean_model_.predict(self._X(df))

    def predict(self, df: pd.DataFrame, stat: str):
        X = self._X(df)
        mu = np.clip(self.mean_model_.predict(X), 0.02, None)
        var = self.var_model_.predict(X.assign(_mu=mu))
        var = np.maximum(var, mu * 1.02)  # never under-dispersed relative to Poisson
        nb = D.negbin(mu, var, D.STAT_MAX[stat])
        if getattr(self, "shape", "negbin") == "negbin":  # models saved before `shape` existed don't have it
            return nb
        return D.Dist((nb.pmf + D.normal(nb.mean(), np.sqrt(nb.var()), D.STAT_MAX[stat]).pmf) / 2)

    def importance(self) -> pd.DataFrame:
        gain = self.mean_model_.booster_.feature_importance("gain")
        return pd.DataFrame({"feature": self.features_, "gain": gain}).sort_values("gain", ascending=False)
