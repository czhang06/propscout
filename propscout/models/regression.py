"""Interpretable count regression: Poisson GLM mean (log link) + NB2 dispersion.

Per stat, a small hand-picked design (recent form, minutes, rest, pace, opponent,
role matchup, injuries, comparables) so each coefficient reads as "a one-sd
change in X multiplies the expected stat by exp(beta)". The mean is fit by
IRLS (statsmodels GLM, Poisson family); the predictive distribution is a
negative binomial with var = mu + alpha * mu^2, alpha estimated by moments on
the training residuals (every stat is overdispersed, var/mean 1.1-3.2).

Preprocessing (medians, scaling) is learned on the training rows only.
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

from ..eval import dist as D

log = logging.getLogger(__name__)

# Opponent / matchup columns that feed each stat.
OPP_ALLOWED = {"pts": ["opp_allowed_pts100_ewm"], "reb": ["opp_allowed_reb100_ewm", "opp_own_reb100_ewm"],
               "ast": ["opp_allowed_ast100_ewm"], "fg3m": ["opp_allowed_fg3a100_ewm"],
               "stl": ["opp_own_tov100_ewm"], "blk": ["opp_allowed_blk100_ewm"],
               "pra": ["opp_allowed_pts100_ewm", "opp_allowed_reb100_ewm", "opp_allowed_ast100_ewm"]}
ROLE = {"pts": ["opp_scoring_pts_r36_soft"], "reb": ["opp_rebounding_reb_r36_soft"],
        "ast": ["opp_playmaking_ast_r36_soft"], "fg3m": ["opp_scoring_fg3a_r36_soft"],
        "pra": ["opp_scoring_pts_r36_soft", "opp_rebounding_reb_r36_soft", "opp_playmaking_ast_r36_soft"]}
COMPS = {"pts": ["comp_opp_pts_r36"], "reb": ["comp_opp_reb_r36"], "ast": ["comp_opp_ast_r36"],
         "fg3m": ["comp_opp_fg3a_r36"], "pra": ["comp_opp_pts_r36", "comp_opp_reb_r36", "comp_opp_ast_r36"]}
RATE = {"pra": ["pts_p36", "reb_p36", "ast_p36"]}


def design_columns(stat: str) -> dict[str, list[str]]:
    """Columns by feature group (group names match the feature_groups table)."""
    return {
        "form": [f"{stat}_ewm12", f"{stat}_szn", f"{stat}_l5", f"{stat}_trend"],
        "rates": RATE.get(stat, [f"{stat}_p36"]) + ["usg_ewm12"],
        "minutes": ["min_ewm4", "min_szn", "min_std10", "starter_rate10", "days_since_last"],
        "variance": [f"{stat}_cv15"],
        "context": ["rest_days", "b2b", "three_in_four", "is_home_i", "travel_km", "altitude", "is_playoffs"],
        "pace": ["proj_pace"],
        "opponent": OPP_ALLOWED[stat],
        "opp_by_role": ROLE.get(stat, []),
        "injuries": ["tm_out_min", "exp_usg_boost", "exp_min_boost", "own_status_code"],
        "comparables": COMPS.get(stat, []),
    }


LOG_COLS_SUFFIX = ("_ewm12", "_szn", "_l5", "_p36")  # rate-like columns enter as log(x + 0.5)


class CountRegression:
    name = "glm_poisson_nb2"
    refit_months = 1

    def __init__(self, exclude_groups: tuple[str, ...] = (), max_train_rows: int = 250_000,
                 player_dispersion: bool | str = "auto"):
        self.exclude_groups = tuple(exclude_groups)
        self.max_train_rows = max_train_rows
        self.player_dispersion = player_dispersion
        if exclude_groups:
            self.name = f"{self.name}-no_{'+'.join(exclude_groups)}"

    # --------------------------------------------------------------- design
    def _cols(self, stat: str) -> list[str]:
        return [c for g, cols in design_columns(stat).items() if g not in self.exclude_groups for c in cols]

    def _transform(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.cols_].astype(float).replace([np.inf, -np.inf], np.nan).copy()
        for c in self.cols_:
            if c.endswith(LOG_COLS_SUFFIX) or c in ("min_ewm4", "min_szn"):
                X[c] = np.log(X[c].clip(lower=0) + 0.5)
        miss = X[self.miss_cols_].isna().astype(float).add_suffix("_missing")
        X = X.fillna(self.medians_)
        X = (X - self.means_) / self.sds_
        Z = np.column_stack([np.ones(len(X)), X.to_numpy(), miss.to_numpy()])
        return Z

    # --------------------------------------------------------------- fit / predict
    def fit(self, train: pd.DataFrame, stat: str) -> None:
        import statsmodels.api as sm  # slow to import, and only fitting needs it
        train = train.dropna(subset=[stat])
        if len(train) > self.max_train_rows:  # most recent rows: roles and pace drift over time
            train = train.sort_values("game_date").tail(self.max_train_rows)
        # Columns with (almost) no data in this training window are dropped, e.g. comparables
        # before their first season exists.
        cand = [c for c in self._cols(stat) if c in train.columns]
        self.cols_ = [c for c in cand if train[c].notna().mean() > 0.02]
        X = train[self.cols_].astype(float).replace([np.inf, -np.inf], np.nan).copy()
        for c in self.cols_:
            if c.endswith(LOG_COLS_SUFFIX) or c in ("min_ewm4", "min_szn"):
                X[c] = np.log(X[c].clip(lower=0) + 0.5)
        self.medians_ = X.median()
        self.miss_cols_ = [c for c in self.cols_ if X[c].isna().mean() > 0.01]
        Xf = X.fillna(self.medians_)
        self.means_, self.sds_ = Xf.mean(), Xf.std().replace(0, 1.0)
        Z = self._transform(train)
        y = train[stat].to_numpy(dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = sm.GLM(y, Z, family=sm.families.Poisson()).fit(maxiter=50)
        self.params_ = res.params
        self.bse_ = res.bse
        mu = np.clip(res.fittedvalues, 1e-6, None)
        # NB2 dispersion by moments: E[(y - mu)^2 - mu] = alpha * mu^2
        self.alpha_ = float(np.clip(((y - mu) ** 2 - mu).sum() / (mu ** 2).sum(), 1e-4, 5.0))
        self.terms_ = ["const"] + self.cols_ + [f"{c}_missing" for c in self.miss_cols_]

    def predict_mean(self, df: pd.DataFrame) -> np.ndarray:
        eta = np.clip(self._transform(df) @ self.params_, -10, 6)
        return np.exp(eta)

    def player_alpha(self, df: pd.DataFrame, stat: str) -> np.ndarray:
        """NB2 alpha per row: the player's own recent excess variance, shrunk toward the
        league alpha (players differ a lot in how much their stat line swings)."""
        s = df[f"{stat}_std15"].to_numpy(dtype=float)
        m = df[f"{stat}_l15"].to_numpy(dtype=float)
        n = np.clip(df["games_szn"].fillna(0).to_numpy(dtype=float), 0, 15)
        with np.errstate(divide="ignore", invalid="ignore"):
            own = np.where(np.isfinite(s) & (m > 0.3) & (n >= 3), (s ** 2 - m) / m ** 2, self.alpha_)
        own = np.clip(own, 0.0, 2.0)
        return (n * own + self.shrink_games * self.alpha_) / (n + self.shrink_games)

    shrink_games = 16.0
    # Holdout check (Oct-Dec 2024): per-player dispersion helps the high-count stats and
    # slightly hurts the low-count ones, where one league-wide alpha is better.
    PLAYER_DISPERSION_STATS = {"pts", "pra", "reb"}

    def predict(self, df: pd.DataFrame, stat: str):
        mu = np.clip(self.predict_mean(df), 0.02, None)
        use_player = (stat in self.PLAYER_DISPERSION_STATS) if self.player_dispersion == "auto" else self.player_dispersion
        alpha = self.player_alpha(df, stat) if use_player else self.alpha_
        return D.negbin(mu, mu + alpha * mu ** 2, D.STAT_MAX[stat])

    def coefficients(self) -> pd.DataFrame:
        """Rate ratio per one-sd change, for explanations (Phase 5)."""
        return pd.DataFrame({"term": self.terms_, "beta": self.params_, "se": self.bse_,
                             "rate_ratio_per_sd": np.exp(self.params_)})
