"""Model registry: train, version, store and load the models the agent uses.

Each stat has one champion (status='champion'). A champion is a fitted model
saved with joblib plus a registry row recording its type, config, and the last
game date it was trained on. The agent always predicts with the champion; the
learn loop decides when a challenger replaces it (learn/retrain.py).

The GLM is trained next to every champion for explanations: its coefficients
say which factors moved a prediction (agent/explain.py).
"""
from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime, timezone

import duckdb
import joblib
import pandas as pd

from .. import config

log = logging.getLogger(__name__)

MODEL_DIR = config.DATA_DIR / "models"
LINED_STATS = ("pts", "reb", "ast", "pra")  # the markets SharpAPI logs
# Default champion config. Phase 4 ablations: dropping comparables from LightGBM had no
# clear effect on pts/pra/ast and improved reb, so the champion leaves them out.
# "archetype" is out too: its ablation (run 20261127-053258-82a440) showed no clear effect on any
# stat. This is used only to bootstrap a stat's first champion. Weekly refits keep the config in the
# champion's registry row, so a champion from before this change still has archetype features.
CHAMPION_CONFIG = {"exclude_groups": ["comparables", "archetype"]}

# LightGBM + PyTorch MLP, their distributions averaged 50/50 (models/ensemble.py).
ENSEMBLE = "lgbm+mlp"
NEEDS_TORCH = (ENSEMBLE,)


def torch_available() -> bool:
    """PyTorch is optional (the Docker image leaves it out). Really import it: a broken
    install must count as missing."""
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def load_groups(con: duckdb.DuckDBPyConnection) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for g, f in con.execute("SELECT grp, feature FROM feature_groups").fetchall():
        groups.setdefault(g, []).append(f)
    return groups


def build(model_type: str, groups: dict[str, list[str]], cfg: dict | None = None):
    from ..models.baselines import BASELINES
    from ..models.lgbm import LGBMDistribution
    from ..models.regression import CountRegression
    cfg = cfg or {}
    if model_type == "lgbm":
        return LGBMDistribution(groups, exclude_groups=tuple(cfg.get("exclude_groups", ())),
                                shape=cfg.get("shape", "negbin"))
    if model_type == "glm":
        return CountRegression(exclude_groups=tuple(cfg.get("exclude_groups", ())))
    if model_type == ENSEMBLE:
        if not torch_available():
            raise RuntimeError(f"{model_type} needs PyTorch, which isn't installed: build the image with "
                               "--build-arg WITH_TORCH=1, or pip install -e .[torch]")
        from ..models.ensemble import PmfAverage
        from ..models.torch_mlp import TorchMLP
        ex = tuple(cfg.get("exclude_groups", ()))
        return PmfAverage([LGBMDistribution(groups, exclude_groups=ex),
                           TorchMLP(groups, exclude_groups=ex, threads=min(8, os.cpu_count() or 1))])
    if model_type in BASELINES:
        return BASELINES[model_type]()
    raise ValueError(model_type)


def model_file(stored: str):
    """Where a registry path lives on this machine. Paths are stored as bare file names
    (older rows hold absolute paths from the machine that trained them, e.g. a Windows
    path after moving the data to a Linux VM), so always look in this MODEL_DIR."""
    from pathlib import Path, PureWindowsPath
    p = Path(stored)
    if p.is_absolute() and p.exists():
        return p
    return MODEL_DIR / PureWindowsPath(stored).name  # PureWindowsPath splits on / and \


def _now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def train_and_register(con: duckdb.DuckDBPyConnection, feats: pd.DataFrame, stat: str, model_type: str,
                       cfg: dict | None = None, status: str = "challenger", metrics: dict | None = None,
                       groups: dict | None = None) -> str:
    groups = groups or load_groups(con)
    model = build(model_type, groups, cfg)
    train = feats[feats[stat].notna()]
    model.fit(train, stat)
    through = pd.Timestamp(train["game_date"].max()).date()
    version = f"{stat}-{model_type}-{_now():%Y%m%d%H%M%S}-{uuid.uuid4().hex[:4]}"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / f"{version}.joblib"
    joblib.dump(model, path)
    con.execute("INSERT INTO model_registry VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [version, stat, model_type, json.dumps(cfg or {}), through, _now(), path.name, status,
                 json.dumps(metrics or {})])
    log.info("registered %s (%s, trained through %s)", version, status, through)
    return version


def set_champion(con: duckdb.DuckDBPyConnection, version: str, reason: str, evidence: dict | None = None) -> None:
    stat = con.execute("SELECT stat FROM model_registry WHERE version = ?", [version]).fetchone()[0]
    con.begin()  # all or nothing: a crash in between must not leave the stat without a champion
    try:
        con.execute("UPDATE model_registry SET status = 'retired' WHERE stat = ? AND status = 'champion'", [stat])
        con.execute("UPDATE model_registry SET status = 'champion' WHERE version = ?", [version])
        con.execute("INSERT INTO changelog VALUES (?, 'champion', ?, ?, ?)",
                    [_now(), version, reason, json.dumps(evidence or {})])
        con.commit()
    except Exception:
        con.rollback()
        raise


def champion(con: duckdb.DuckDBPyConnection, stat: str) -> tuple[str, object] | None:
    row = con.execute("""SELECT version, path, model_type FROM model_registry WHERE stat = ? AND status = 'champion'
                         ORDER BY trained_at DESC LIMIT 1""", [stat]).fetchone()
    if not row:
        return None
    if row[2] in NEEDS_TORCH and not torch_available():
        # An ensemble was promoted but this image has no PyTorch. Keep the pick run going on the
        # newest retired LightGBM champion; its own version is what gets recorded with the bets.
        old = con.execute("""SELECT version, path FROM model_registry WHERE stat = ? AND status = 'retired'
                             AND model_type = 'lgbm' ORDER BY trained_at DESC LIMIT 1""", [stat]).fetchone()
        if not old:
            raise RuntimeError(f"champion {row[0]} needs PyTorch, which isn't installed, and {stat} has no "
                               "earlier LightGBM champion to fall back to")
        log.error("champion %s needs PyTorch, which isn't installed; using %s instead", row[0], old[0])
        row = old
    return row[0], joblib.load(model_file(row[1]))


def explainer(con: duckdb.DuckDBPyConnection, stat: str):
    """Latest GLM for a stat (trained alongside champions) for factor attributions."""
    row = con.execute("""SELECT path FROM model_registry WHERE stat = ? AND model_type = 'glm'
                         AND status IN ('champion', 'explainer') ORDER BY trained_at DESC LIMIT 1""",
                      [stat]).fetchone()
    return joblib.load(model_file(row[0])) if row else None


def bootstrap_champions(con: duckdb.DuckDBPyConnection, feats: pd.DataFrame, stats=LINED_STATS,
                        model_type: str = "lgbm") -> list[str]:
    """First-time setup: train a champion and a GLM explainer for every lined stat."""
    groups = load_groups(con)
    out = []
    for stat in stats:
        cfg = CHAMPION_CONFIG if model_type == "lgbm" else {}
        v = train_and_register(con, feats, stat, model_type, cfg, status="challenger", groups=groups)
        set_champion(con, v, "initial champion (Phase 4 harness winner)",
                     {"source": "phase 4 eval: lgbm beat baseline on all 7 stats"})
        g = train_and_register(con, feats, stat, "glm", status="explainer", groups=groups)
        out += [v, g]
    return out
