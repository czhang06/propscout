"""Prop-oriented role tags: one GMM per axis on that axis's features only.

Leakage: the models are fit once on the warm-up season (FIT_SEASON) and then
applied to every row using that row's *pre-game* trailing profile (last 30
appearances, shifted). Rows from FIT_SEASON itself are marked warm-up and are
not used for training or evaluation.

The fitted models are saved (data/models/roles_v1.joblib) so tag ids stay
stable; LLM names and human overrides key on (axis, tag id, version).
"""
from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from ... import config
from ..base import roll, safe_div, shift

log = logging.getLogger(__name__)

VERSION = "v1"
FIT_SEASON = "2021-22"
MODEL_PATH = config.DATA_DIR / "models" / f"roles_{VERSION}.joblib"
PROFILE_WINDOW = 30
FIT_MIN_MINUTES = 400   # profile minutes needed to be a fitting sample
ASSIGN_MIN_MINUTES = 90  # profile minutes needed to get a tag at all (else -1)

AXES: dict[str, list[str]] = {
    "scoring": ["usg", "fga36", "fg3a_rate", "fta_rate", "pts36"],
    "playmaking": ["ast36", "ast_per_usg", "tov36"],
    "rebounding": ["oreb36", "dreb36"],
}
K_RANGE = range(3, 6)
_SUMS = ["fga", "fg3a", "fta", "pts", "ast", "tov", "oreb", "dreb", "min", "usg_num", "usg_min"]


def profiles(df: pd.DataFrame) -> pd.DataFrame:
    """Pre-game trailing profile per row (last PROFILE_WINDOW appearances, excluding this game)."""
    r = roll(shift(df, _SUMS), df["player_id"], PROFILE_WINDOW, "sum")
    p = pd.DataFrame(index=df.index)
    p["prof_min"] = r["min"]
    p["usg"] = safe_div(r["usg_min"], r["min"])
    for s in ("fga", "pts", "ast", "tov", "oreb", "dreb"):
        p[f"{s}36"] = safe_div(r[s] * 36, r["min"])
    p["fg3a_rate"] = safe_div(r["fg3a"], r["fga"])
    p["fta_rate"] = safe_div(r["fta"], r["fga"])
    p["ast_per_usg"] = safe_div(r["ast"], r["usg_num"])
    return p


def _fit_axis(X: np.ndarray, cols: list[str]) -> dict:
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)
    best = None
    for k in K_RANGE:
        gm = GaussianMixture(k, covariance_type="full", n_init=5, random_state=0).fit(Z)
        bic = gm.bic(Z)
        if best is None or bic < best[0]:
            best = (bic, k, gm)
    _, k, gm = best
    # Stable ids: order components by their centre on the axis's first feature.
    order = np.argsort(gm.means_[:, 0])
    centres = scaler.inverse_transform(gm.means_)[order]
    return {"cols": cols, "scaler": scaler, "gmm": gm, "order": order, "k": k,
            "centres": pd.DataFrame(centres, columns=cols)}


def fit(df: pd.DataFrame, prof: pd.DataFrame) -> dict:
    fit_rows = (df["season"] == FIT_SEASON) & df["min"].notna()
    if not fit_rows.any():
        raise RuntimeError(f"no {FIT_SEASON} rows to fit roles on")
    # One sample per player: their last pre-game profile of the fit season.
    last = df[fit_rows].groupby("player_id").tail(1).index
    sample = prof.loc[last]
    sample = sample[sample["prof_min"] >= FIT_MIN_MINUTES]
    models = {"version": VERSION, "fit_season": FIT_SEASON, "n_players": len(sample), "axes": {}}
    for axis, cols in AXES.items():
        X = sample[cols].dropna().to_numpy()
        models["axes"][axis] = _fit_axis(X, cols)
        log.info("roles %s: k=%d from %d players", axis, models["axes"][axis]["k"], len(X))
    # Quantile thresholds (fit season only) for the one-dimensional tags.
    cv = df.loc[last, "pts_cv15"] if "pts_cv15" in df else pd.Series(dtype=float)
    models["consistency_q"] = cv[sample.index.intersection(cv.index)].quantile([1 / 3, 2 / 3]).tolist()
    return models


def load_or_fit(df: pd.DataFrame, prof: pd.DataFrame, path: Path = MODEL_PATH, refit: bool = False) -> dict:
    if path.exists() and not refit:
        return joblib.load(path)
    models = fit(df, prof)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, path)
    return models


def assign(prof: pd.DataFrame, models: dict) -> pd.DataFrame:
    """Hard tag (tag_<axis>, -1 if unknown) plus soft membership p_<axis>_<id> per tag.

    Soft probabilities let two similar players on either side of a cluster boundary
    get similar inputs instead of being split by a hard label.
    """
    tags = pd.DataFrame(index=prof.index)
    for axis, m in models["axes"].items():
        X = prof[m["cols"]]
        ok = (X.notna().all(axis=1) & (prof["prof_min"] >= ASSIGN_MIN_MINUTES)).to_numpy()
        t = np.full(len(X), -1, dtype=int)
        probs = np.full((len(X), m["k"]), np.nan)
        if ok.any():
            p = m["gmm"].predict_proba(m["scaler"].transform(X[ok].to_numpy()))[:, m["order"]]
            probs[ok] = p  # columns are in stable tag-id order
            t[ok] = p.argmax(axis=1)
        tags[f"tag_{axis}"] = t
        for i in range(m["k"]):
            tags[f"p_{axis}_{i}"] = probs[:, i]
    return tags


def soft_cols(tags: pd.DataFrame, axis: str) -> list[str]:
    return sorted((c for c in tags.columns if c.startswith(f"p_{axis}_")), key=lambda c: int(c.rsplit("_", 1)[1]))


def derived_tags(df: pd.DataFrame, models: dict) -> pd.DataFrame:
    """One-dimensional tags used mainly for explanations (models see the raw values)."""
    t = pd.DataFrame(index=df.index)
    q1, q2 = models.get("consistency_q") or [np.nan, np.nan]
    cv = df["pts_cv15"]
    t["tag_consistency"] = np.select([cv <= q1, cv >= q2], [0, 2], default=1)  # 0 steady, 1 normal, 2 boom-bust
    t.loc[cv.isna(), "tag_consistency"] = -1
    m = df["min_ewm4"]
    t["tag_minutes"] = np.select([m >= 28, m >= 16], [0, 1], default=2)      # 0 locked-in, 1 rotation, 2 fringe
    t.loc[m.isna(), "tag_minutes"] = -1
    return t
