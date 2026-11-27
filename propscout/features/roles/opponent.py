"""Opponent defence by role tag.

For each opponent and tag: how much players with that tag beat or missed their
own pre-game per-36 rate against this opponent, exponentially weighted over the
opponent's earlier games and shrunk toward zero. Joined strictly before the game
date, so a game never sees itself or anything later.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..base import safe_div

AXIS_STATS = {"scoring": ["pts", "fg3a", "fta"], "playmaking": ["ast"], "rebounding": ["reb"]}
# How this opponent does against tonight's player's whole-player archetype.
ARCHETYPE_STATS = {"archetype": ["pts", "reb", "ast", "fg3a"]}
HALFLIFE = 12        # in tag-games for that opponent
SHRINK_GAMES = 5.0   # prior strength, in full games (36 minutes each)


def opp_vs_tag(df: pd.DataFrame, axis_stats: dict[str, list[str]] = AXIS_STATS) -> tuple[pd.DataFrame, list[str]]:
    out = pd.DataFrame(index=df.index)
    cols = []
    left = df[["game_date", "opp_abbr"]].copy()
    for axis, stats in axis_stats.items():
        tag = f"tag_{axis}"
        left[tag] = df[tag]
        for s in stats:
            rate_pre = df["reb_p36"] if s == "reb" else df[f"{s}_p36"]
            resid = pd.Series(safe_div(df[s] * 36, df["min"]), index=df.index) - rate_pre
            ok = resid.notna() & (df["min"] >= 5) & (df[tag] >= 0)
            daily = (pd.DataFrame({"opp_abbr": df.loc[ok, "opp_abbr"], tag: df.loc[ok, tag],
                                   "game_date": df.loc[ok, "game_date"],
                                   "A": resid[ok] * df.loc[ok, "min"], "M": df.loc[ok, "min"]})
                     .groupby(["opp_abbr", tag, "game_date"], as_index=False)[["A", "M"]].sum()
                     .sort_values("game_date"))
            ew = daily.groupby(["opp_abbr", tag], sort=False)[["A", "M"]].transform(
                lambda x: x.ewm(halflife=HALFLIFE).sum())
            daily["val"] = ew["A"] / (ew["M"] + 36 * SHRINK_GAMES)
            name = f"opp_{axis}_{s}_r36"
            lk = left.reset_index().sort_values("game_date")
            m = pd.merge_asof(lk, daily[["opp_abbr", tag, "game_date", "val"]], on="game_date",
                              by=["opp_abbr", tag], allow_exact_matches=False)
            out[name] = m.set_index("index")["val"].reindex(df.index)
            out.loc[df[tag] < 0, name] = np.nan
            cols.append(name)
            soft = _soft(df, axis, s, resid)
            if soft is not None:
                out[f"{name}_soft"] = soft
                cols.append(f"{name}_soft")
    return out, cols


def _soft(df: pd.DataFrame, axis: str, s: str, resid: pd.Series) -> pd.Series | None:
    """Soft version: opponent effect per tag aggregated with membership weights, then
    blended with this row's own membership probabilities."""
    pcols = sorted((c for c in df.columns if c.startswith(f"p_{axis}_")), key=lambda c: int(c.rsplit("_", 1)[1]))
    if not pcols:
        return None
    ok = resid.notna() & (df["min"] >= 5) & df[pcols[0]].notna()
    left = df[["game_date", "opp_abbr"]].reset_index().sort_values("game_date")
    total = pd.Series(0.0, index=df.index)
    for pc in pcols:
        w = df.loc[ok, pc]
        daily = (pd.DataFrame({"opp_abbr": df.loc[ok, "opp_abbr"], "game_date": df.loc[ok, "game_date"],
                               "A": w * resid[ok] * df.loc[ok, "min"], "M": w * df.loc[ok, "min"]})
                 .groupby(["opp_abbr", "game_date"], as_index=False)[["A", "M"]].sum()
                 .sort_values("game_date"))
        ew = daily.groupby("opp_abbr", sort=False)[["A", "M"]].transform(lambda x: x.ewm(halflife=HALFLIFE).sum())
        daily["val"] = ew["A"] / (ew["M"] + 36 * SHRINK_GAMES)
        m = pd.merge_asof(left, daily[["opp_abbr", "game_date", "val"]], on="game_date", by="opp_abbr",
                          allow_exact_matches=False)
        val = m.set_index("index")["val"].reindex(df.index)
        total = total + df[pc] * val.fillna(0.0)
    return total.where(df[pcols[0]].notna())
