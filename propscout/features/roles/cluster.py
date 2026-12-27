"""Prop-oriented role tags: one GMM per axis on that axis's features only.

Leakage: the models are fit once on the warm-up season (FIT_SEASON) and then
applied to every row using that row's *pre-game* trailing profile (last 30
appearances, shifted). Rows from FIT_SEASON itself are marked warm-up: they are
never scored in evaluation, but models do train on them.

The fitted models are saved (data/models/roles_v1.joblib) so tag ids stay
stable; LLM names and human overrides key on (axis, tag id, version).
"""
from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import make_pipeline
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
    # The whole-player archetype: one clustering on 15 stats across every part of the game.
    "archetype": ["usg", "fga36", "fg3a_rate", "fta_rate", "ts", "ast36", "ast_per_usg", "tov36",
                  "oreb36", "dreb36", "stl36", "blk36", "pf36", "mpg", "start_rate"],
}
K_RANGE = range(3, 6)
# Per-axis overrides. The archetype axis has 15 correlated stats and ~400 fitting players, so
# it is fit in PCA space (90% of variance, 8 dims) with a shared ("tied") covariance. k is
# fixed at 10: on 2021-22, BIC is lowest at k=8 and bootstrap stability (ARI of a refit on a
# resample) falls from 0.57 at k=8 to ~0.5 at k=10-12 and ~0.4 beyond, so 10 is the most
# roles the data supports before the clusters stop being reproducible.
AXIS_SPEC = {"archetype": {"k_range": [10], "covariance": "tied", "pca": 0.9, "families": 3}}
_SUMS = ["fga", "fg3a", "fta", "pts", "ast", "tov", "oreb", "dreb", "stl", "blk", "pf", "min",
         "usg_num", "usg_min", "starter_f", "_app"]


def profiles(df: pd.DataFrame) -> pd.DataFrame:
    """Pre-game trailing profile per row (last PROFILE_WINDOW appearances, excluding this game)."""
    src = df.assign(_app=df["min"].notna().astype(float).where(df["min"].notna()))
    for c in ("stl", "blk", "pf", "starter_f"):
        if c not in src:
            src[c] = np.nan
    r = roll(shift(src, _SUMS), df["player_id"], PROFILE_WINDOW, "sum")
    p = pd.DataFrame(index=df.index)
    p["prof_min"] = r["min"]
    p["usg"] = safe_div(r["usg_min"], r["min"])
    for s in ("fga", "pts", "ast", "tov", "oreb", "dreb", "stl", "blk", "pf"):
        p[f"{s}36"] = safe_div(r[s] * 36, r["min"])
    p["fg3a_rate"] = safe_div(r["fg3a"], r["fga"])
    p["fta_rate"] = safe_div(r["fta"], r["fga"])
    p["ts"] = safe_div(r["pts"], 2 * (r["fga"] + 0.44 * r["fta"]))
    p["ast_per_usg"] = safe_div(r["ast"], r["usg_num"])
    p["mpg"] = safe_div(r["min"], r["_app"])
    p["start_rate"] = safe_div(r["starter_f"], r["_app"])
    return p


def _fit_axis(X: np.ndarray, cols: list[str], spec: dict | None = None) -> dict:
    spec = spec or {}
    # "scaler" is whatever maps raw stats into the GMM's space (StandardScaler, or + PCA).
    scaler = (make_pipeline(StandardScaler(), PCA(spec["pca"], random_state=0)) if spec.get("pca")
              else StandardScaler()).fit(X)
    Z = scaler.transform(X)
    best = None
    for k in spec.get("k_range", K_RANGE):
        gm = GaussianMixture(k, covariance_type=spec.get("covariance", "full"), n_init=5, random_state=0).fit(Z)
        bic = gm.bic(Z)
        if best is None or bic < best[0]:
            best = (bic, k, gm)
    _, k, gm = best
    # Stable ids: order components by their centre on the axis's first raw feature.
    raw = scaler.inverse_transform(gm.means_)
    order = np.argsort(raw[:, 0])
    centres = raw[order]
    out = {"cols": cols, "scaler": scaler, "gmm": gm, "order": order, "k": k,
           "centres": pd.DataFrame(centres, columns=cols)}
    return out


def axis_families(axis: str, m: dict) -> list[int] | None:
    """Family id per tag (stable tag-id order), or None if the axis has no families. Three
    families because a scatter can only carry three colour-blind-safe hues."""
    n = AXIS_SPEC.get(axis, {}).get("families")
    return families(m["gmm"].means_[m["order"]], n) if n else None


def families(means: np.ndarray, n: int) -> list[int]:
    """Group tags into n families (Ward clustering of the tag centres in model space).
    Used for display colour: one hue per family, so many tags never need many hues."""
    from sklearn.cluster import AgglomerativeClustering
    lab = AgglomerativeClustering(n_clusters=n, linkage="ward").fit_predict(means)
    first = {}
    for t, f in enumerate(lab):  # renumber families in order of their first tag
        first.setdefault(f, len(first))
    return [first[f] for f in lab]


def _fit_sample(df: pd.DataFrame, prof: pd.DataFrame) -> tuple[pd.DataFrame, pd.Index]:
    fit_rows = (df["season"] == FIT_SEASON) & df["min"].notna()
    if not fit_rows.any():
        raise RuntimeError(f"no {FIT_SEASON} rows to fit roles on")
    # One sample per player: their last pre-game profile of the fit season.
    last = df[fit_rows].groupby("player_id").tail(1).index
    sample = prof.loc[last]
    return sample[sample["prof_min"] >= FIT_MIN_MINUTES], last


def fit_axis(df: pd.DataFrame, prof: pd.DataFrame, axis: str) -> dict:
    sample, _ = _fit_sample(df, prof)
    cols = AXES[axis]
    X = sample[cols].dropna().to_numpy()
    m = _fit_axis(X, cols, AXIS_SPEC.get(axis))
    log.info("roles %s: k=%d from %d players", axis, m["k"], len(X))
    return m


def fit(df: pd.DataFrame, prof: pd.DataFrame) -> dict:
    sample, last = _fit_sample(df, prof)
    models = {"version": VERSION, "fit_season": FIT_SEASON, "n_players": len(sample), "axes": {}}
    for axis in AXES:
        models["axes"][axis] = fit_axis(df, prof, axis)
    # Quantile thresholds (fit season only) for the one-dimensional tags.
    cv = df.loc[last, "pts_cv15"] if "pts_cv15" in df else pd.Series(dtype=float)
    models["consistency_q"] = cv[sample.index.intersection(cv.index)].quantile([1 / 3, 2 / 3]).tolist()
    return models


def load_or_fit(df: pd.DataFrame, prof: pd.DataFrame, path: Path = MODEL_PATH, refit: bool = False) -> dict:
    if path.exists() and not refit:
        models = joblib.load(path)
        missing = [a for a in AXES if a not in models["axes"]]
        if missing:  # a new axis: fit only it, so existing tag ids, names and overrides stay put
            for axis in missing:
                models["axes"][axis] = fit_axis(df, prof, axis)
            joblib.dump(models, path)
        return models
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
    """One-dimensional tags from cutoffs, not a GMM. They are model features (group "roles")."""
    t = pd.DataFrame(index=df.index)
    q1, q2 = models.get("consistency_q") or [np.nan, np.nan]
    cv = df["pts_cv15"]
    t["tag_consistency"] = np.select([cv <= q1, cv >= q2], [0, 2], default=1)  # 0 steady, 1 normal, 2 boom-bust
    t.loc[cv.isna(), "tag_consistency"] = -1
    m = df["min_ewm4"]
    t["tag_minutes"] = np.select([m >= 28, m >= 16], [0, 1], default=2)      # 0 locked-in, 1 rotation, 2 fringe
    t.loc[m.isna(), "tag_minutes"] = -1
    return t
