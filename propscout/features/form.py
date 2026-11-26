"""Player form, per-minute rates, usage, minutes/role and variance features."""
from __future__ import annotations

import pandas as pd

from .base import ewm, expanding_mean, roll, safe_div, shift

FORM_STATS = ["pts", "reb", "ast", "stl", "blk", "fg3m", "pra", "fga", "fg3a", "fta", "tov"]
RATE_STATS = ["pts", "reb", "ast", "stl", "blk", "fg3m", "fga", "fg3a", "fta", "tov", "oreb", "dreb"]
CV_STATS = ["pts", "reb", "ast", "pra", "fg3m", "stl", "blk"]


def player_form(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    keys = df["player_id"]
    need = sorted(set(FORM_STATS + RATE_STATS + ["min", "starter_f", "usg_min"]))
    sh = shift(df, need)
    parts: dict[str, pd.DataFrame] = {}
    groups: dict[str, list[str]] = {"form": [], "rates": [], "minutes": [], "variance": []}

    for w in (3, 5, 10, 15):
        parts[f"l{w}"] = roll(sh[FORM_STATS], keys, w).add_suffix(f"_l{w}")
    for h in (4, 12):
        parts[f"ewm{h}"] = ewm(sh[FORM_STATS], keys, h).add_suffix(f"_ewm{h}")
    parts["med15"] = roll(sh[FORM_STATS], keys, 15, "median").add_suffix("_med15")
    szn = df.groupby(["player_id", "season"], sort=False)[FORM_STATS].shift(1)
    parts["szn"] = expanding_mean(szn, [df["player_id"], df["season"]]).add_suffix("_szn")
    parts["trend"] = (parts["l5"].values - parts["l15"].values)
    parts["trend"] = pd.DataFrame(parts["trend"], index=df.index, columns=[f"{s}_trend" for s in FORM_STATS])
    for k in ("l3", "l5", "l10", "l15", "ewm4", "ewm12", "med15", "szn", "trend"):
        groups["form"] += list(parts[k].columns)

    # Variance: these feed the distribution width, not just the mean.
    std15 = roll(sh[CV_STATS], keys, 15, "std").add_suffix("_std15")
    l15 = roll(sh[CV_STATS], keys, 15)
    cv = pd.DataFrame(safe_div(std15.values, l15.values), index=df.index, columns=[f"{s}_cv15" for s in CV_STATS])
    parts["std15"], parts["cv15"] = std15, cv
    groups["variance"] += list(std15.columns) + list(cv.columns)

    # Per-36 rates: ratio of exponentially weighted sums (same weights for stat and minutes).
    e = ewm(sh[RATE_STATS + ["min", "usg_min"]], keys, 12)
    rates = pd.DataFrame({f"{s}_p36": safe_div(e[s] * 36, e["min"]) for s in RATE_STATS}, index=df.index)
    rates["usg_ewm12"] = safe_div(e["usg_min"], e["min"])
    r5 = roll(sh[["usg_min", "min"]], keys, 5, "sum")
    rates["usg_l5"] = safe_div(r5["usg_min"], r5["min"])
    parts["rates"] = rates
    groups["rates"] += list(rates.columns)

    mins = pd.DataFrame(index=df.index)
    for w in (3, 5, 10):
        mins[f"min_l{w}"] = roll(sh[["min"]], keys, w)["min"]
    for h in (2, 4, 12):
        mins[f"min_ewm{h}"] = ewm(sh[["min"]], keys, h)["min"]
    mins["min_szn"] = expanding_mean(df.groupby(["player_id", "season"], sort=False)[["min"]].shift(1),
                                     [df["player_id"], df["season"]])["min"]
    mins["min_std10"] = roll(sh[["min"]], keys, 10, "std")["min"]
    mins["starter_rate10"] = roll(sh[["starter_f"]], keys, 10)["starter_f"]
    mins["started_last"] = sh["starter_f"]
    prev_date = df.groupby("player_id", sort=False)["game_date"].shift(1)
    mins["days_since_last"] = (df["game_date"] - prev_date).dt.days
    mins["games_szn"] = df.groupby(["player_id", "season"], sort=False).cumcount()
    parts["mins"] = mins
    groups["minutes"] += list(mins.columns)

    out = pd.concat(parts.values(), axis=1)
    # Post-game values (include the row's own game). Used ONLY to describe a player's
    # state for LATER games (teammate availability); never as a feature of this row.
    post = df.groupby("player_id", sort=False)[["min", "usg_min"]].transform(
        lambda x: x.ewm(halflife=4, min_periods=1).mean())
    out["_min_post"] = post["min"]
    out["_usg_post"] = safe_div(post["usg_min"], post["min"])
    return out, groups
