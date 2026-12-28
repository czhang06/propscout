"""Champion / challenger retraining with a promotion gate.

Weekly: the champion's config and each challenger config are trained on data
before a recent holdout window and scored on rotation players in that window.
A challenger is promoted only if it beats the champion with the whole 95%
interval below zero (the wider of the date- and player-clustered bootstrap CIs).
Otherwise the champion's config is simply refreshed on all data. Every decision
goes to the changelog with its evidence.
"""
from __future__ import annotations

import json
import logging
from datetime import timedelta

import duckdb
import numpy as np
import pandas as pd

from .. import config
from ..eval import harness, metrics
from . import registry

log = logging.getLogger(__name__)

# Challengers worth trying, informed by the Phase 4 ablations.
CHALLENGERS = [
    ("lgbm", {"exclude_groups": ["comparables"]}),  # archetype features in (no clear effect yet, Nov 2026)
    ("lgbm", {}),                                   # comparables back in, in case they start to help
    ("glm", {}),
]
# A less right-skewed shape, tried only where it helped in testing: it made rebounds and assists worse.
SHAPE_CHALLENGER = ("lgbm", {"exclude_groups": ["comparables"], "shape": "half_normal"})
SHAPE_STATS = ("pts", "pra")
# LightGBM + PyTorch MLP, comparables out, archetype in. Tried only when config.ensemble_challenger() is on.
ENSEMBLE_CHALLENGER = (registry.ENSEMBLE, {"exclude_groups": ["comparables"]})
HOLDOUT_WEEKS = 8


def _score(model, train: pd.DataFrame, test: pd.DataFrame, stat: str) -> np.ndarray:
    model.fit(train, stat)
    return metrics.nll(model.predict(test, stat), test[stat].to_numpy(int))


def base_challengers(stat: str) -> list[tuple[str, dict]]:
    """CHALLENGERS, plus the other shape for points and PRA."""
    return [*CHALLENGERS, SHAPE_CHALLENGER] if stat in SHAPE_STATS else CHALLENGERS


def weekly_challengers(stat: str) -> list[tuple[str, dict]]:
    """base_challengers, plus the LightGBM + PyTorch average when its flag is on and PyTorch is there."""
    base = base_challengers(stat)
    if not config.ensemble_challenger():
        return base
    if not registry.torch_available():
        log.warning("PROPSCOUT_ENSEMBLE_CHALLENGER is on but PyTorch isn't installed; "
                    "running the weekly check without the ensemble")
        return base
    return [*base, ENSEMBLE_CHALLENGER]


def compare(feats: pd.DataFrame, stat: str, champ_type: str, champ_cfg: dict, challengers: list, groups: dict,
            holdout_weeks: int = HOLDOUT_WEEKS) -> dict:
    """The gate's measurement: score the champion's config and each challenger on the holdout.
    Reads and writes no registry, so learn/ensemble_report.py can run it without promoting anything."""
    dates = pd.to_datetime(feats["game_date"])
    start = dates[feats[stat].notna()].max() - timedelta(weeks=holdout_weeks)
    train = feats[(dates < start) & feats[stat].notna()]
    test = feats[harness.eval_mask(feats, stat) & (dates >= start) & (feats["min_ewm4"] >= harness.ROTATION_MIN)]
    base = _score(registry.build(champ_type, groups, champ_cfg), train, test, stat)
    results, failed = [], []
    for mtype, cfg in challengers:
        if mtype == champ_type and cfg == champ_cfg:
            continue
        try:
            diff = _score(registry.build(mtype, groups, cfg), train, test, stat) - base
        except Exception as e:
            if mtype not in registry.NEEDS_TORCH:
                raise
            # The optional PyTorch candidate must never take the weekly job down with it.
            log.exception("%s: challenger %s failed; carrying on without it", stat, mtype)
            failed.append({"model_type": mtype, "config": cfg, "error": str(e)})
            continue
        m, lo_d, hi_d = harness.bootstrap_mean(diff, test["game_date"].to_numpy())
        _, lo_p, hi_p = harness.bootstrap_mean(diff, test["player_id"].to_numpy())
        results.append({"model_type": mtype, "config": cfg, "delta_nll": m,
                        "ci_lo": min(lo_d, lo_p), "ci_hi": max(hi_d, hi_p), "n": len(test)})
    out = {"holdout_start": str(start.date()), "n_test": len(test), "champion_nll": float(base.mean()),
           "challengers": results}
    return {**out, "failed": failed} if failed else out


def challenge(con: duckdb.DuckDBPyConnection, feats: pd.DataFrame, stat: str,
              challengers: list | None = None, holdout_weeks: int = HOLDOUT_WEEKS) -> dict:
    row = con.execute("SELECT version, model_type, config FROM model_registry WHERE stat = ? AND status = 'champion'",
                      [stat]).fetchone()
    if row is None:
        raise RuntimeError(f"no champion for {stat}; run bootstrap first")
    champ_version, champ_type, champ_cfg = row[0], row[1], json.loads(row[2] or "{}")
    if challengers is None:
        challengers = weekly_challengers(stat)
    refresh = "refresh: no challenger clearly better; same config, newer data"
    if champ_type in registry.NEEDS_TORCH and not registry.torch_available():
        log.error("%s: champion %s needs PyTorch, which isn't installed; going back to LightGBM", stat, champ_version)
        refresh = f"PyTorch isn't installed, so {champ_version} can't be retrained; back to LightGBM"
        champ_type = "lgbm"
    groups = registry.load_groups(con)
    res = compare(feats, stat, champ_type, champ_cfg, challengers, groups, holdout_weeks)
    winners = [r for r in res["challengers"] if r["ci_hi"] < 0]
    evidence = {"holdout_start": res["holdout_start"], "n_test": res["n_test"], "champion": champ_version, **res}
    if winners:
        best = min(winners, key=lambda r: r["delta_nll"])
        v = registry.train_and_register(con, feats, stat, best["model_type"], best["config"],
                                        metrics=evidence, groups=groups)
        registry.set_champion(con, v, f"promoted: delta NLL {best['delta_nll']:+.4f} "
                                      f"[{best['ci_lo']:+.4f}, {best['ci_hi']:+.4f}] vs {champ_version}", evidence)
        decision = "promoted"
    else:
        v = registry.train_and_register(con, feats, stat, champ_type, champ_cfg, metrics=evidence, groups=groups)
        registry.set_champion(con, v, refresh, evidence)
        decision = "refreshed"
    registry.train_and_register(con, feats, stat, "glm", {}, status="explainer", groups=groups)
    log.info("%s: %s -> %s", stat, decision, v)
    return {"stat": stat, "decision": decision, "version": v, **evidence}
