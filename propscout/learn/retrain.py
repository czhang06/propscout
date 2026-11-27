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

from ..eval import harness, metrics
from . import registry

log = logging.getLogger(__name__)

# Challengers worth trying, informed by the Phase 4 ablations.
CHALLENGERS = [
    ("lgbm", {"exclude_groups": ["comparables"]}),  # archetype features in (no clear effect yet, Nov 2026)
    ("lgbm", {}),                                   # comparables back in, in case they start to help
    ("glm", {}),
]
HOLDOUT_WEEKS = 8


def _score(model, train: pd.DataFrame, test: pd.DataFrame, stat: str) -> np.ndarray:
    model.fit(train, stat)
    return metrics.nll(model.predict(test, stat), test[stat].to_numpy(int))


def challenge(con: duckdb.DuckDBPyConnection, feats: pd.DataFrame, stat: str,
              challengers=CHALLENGERS, holdout_weeks: int = HOLDOUT_WEEKS) -> dict:
    row = con.execute("SELECT version, model_type, config FROM model_registry WHERE stat = ? AND status = 'champion'",
                      [stat]).fetchone()
    if row is None:
        raise RuntimeError(f"no champion for {stat}; run bootstrap first")
    champ_version, champ_type, champ_cfg = row[0], row[1], json.loads(row[2] or "{}")
    groups = registry.load_groups(con)
    dates = pd.to_datetime(feats["game_date"])
    start = dates[feats[stat].notna()].max() - timedelta(weeks=holdout_weeks)
    train = feats[(dates < start) & feats[stat].notna()]
    test = feats[harness.eval_mask(feats, stat) & (dates >= start) & (feats["min_ewm4"] >= harness.ROTATION_MIN)]
    base = _score(registry.build(champ_type, groups, champ_cfg), train, test, stat)
    results = []
    for mtype, cfg in challengers:
        if mtype == champ_type and cfg == champ_cfg:
            continue
        diff = _score(registry.build(mtype, groups, cfg), train, test, stat) - base
        m, lo_d, hi_d = harness.bootstrap_mean(diff, test["game_date"].to_numpy())
        _, lo_p, hi_p = harness.bootstrap_mean(diff, test["player_id"].to_numpy())
        results.append({"model_type": mtype, "config": cfg, "delta_nll": m,
                        "ci_lo": min(lo_d, lo_p), "ci_hi": max(hi_d, hi_p), "n": len(test)})
    winners = [r for r in results if r["ci_hi"] < 0]
    evidence = {"holdout_start": str(start.date()), "n_test": len(test), "champion": champ_version,
                "champion_nll": float(base.mean()), "challengers": results}
    if winners:
        best = min(winners, key=lambda r: r["delta_nll"])
        v = registry.train_and_register(con, feats, stat, best["model_type"], best["config"],
                                        metrics=evidence, groups=groups)
        registry.set_champion(con, v, f"promoted: delta NLL {best['delta_nll']:+.4f} "
                                      f"[{best['ci_lo']:+.4f}, {best['ci_hi']:+.4f}] vs {champ_version}", evidence)
        decision = "promoted"
    else:
        v = registry.train_and_register(con, feats, stat, champ_type, champ_cfg, metrics=evidence, groups=groups)
        registry.set_champion(con, v, "refresh: no challenger clearly better; same config, newer data", evidence)
        decision = "refreshed"
    registry.train_and_register(con, feats, stat, "glm", {}, status="explainer", groups=groups)
    log.info("%s: %s -> %s", stat, decision, v)
    return {"stat": stat, "decision": decision, "version": v, **evidence}
