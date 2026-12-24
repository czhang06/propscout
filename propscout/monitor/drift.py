"""Which inputs to watch, and their PSI against the model's training window."""
from __future__ import annotations

import pandas as pd

from ..eval.harness import MIN_PRIOR_GAMES, ROTATION_MIN
from .metrics import PSIReference

TOP_N = 10
# Always watched, whatever their importance: the inputs a broken injury feed changes.
ALWAYS = ("report_ok", "tm_out_min", "tm_out_usg")
# Count up with the calendar, so one week never looks like the whole training window.
CALENDAR = ("games_szn", "team_game_no", "month")


def population(df: pd.DataFrame) -> pd.Series:
    """Rotation players with a few games this season: who gets a prop line. Used for the scores,
    the drift check and its reference, so all three describe the same players."""
    return (df["min_ewm4"] >= ROTATION_MIN) & (df["games_szn"] >= MIN_PRIOR_GAMES)


def top_features(model, stat: str, n: int = TOP_N) -> list[str]:
    """The model's n biggest features by gain. Models without importances (GLM) fall back to
    the form features that lead every LightGBM champion."""
    if hasattr(model, "importance"):
        names = model.importance()["feature"].tolist()
    else:
        names = [f"{stat}_ewm4", f"{stat}_ewm12", f"{stat}_szn", f"{stat}_l15", f"{stat}_l10", "min_ewm2", "min_l3"]
    return [f for f in names if f not in CALENDAR][:n]


def watched(models: dict[str, object]) -> list[str]:
    names = [f for stat, m in models.items() for f in top_features(m, stat)]
    return list(dict.fromkeys(names + list(ALWAYS)))


def psi_rows(reference: pd.DataFrame, current: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """reference: training rows; current: rows with week_start. Both already population-filtered."""
    out = []
    for f in features:
        if f not in reference or f not in current:
            continue
        ref = PSIReference(reference[f])
        for wk, g in current.groupby("week_start"):
            out.append({"week_start": wk, "feature": f, "psi": ref.psi(g[f]), "n": len(g), "n_ref": ref.n})
    return pd.DataFrame(out, columns=["week_start", "feature", "psi", "n", "n_ref"])
