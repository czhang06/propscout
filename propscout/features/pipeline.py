"""Feature pipeline: build_features(con) for history, build_features(con, as_of=D) for a slate.

Both paths run the same code. The leakage tests rebuild past dates with as_of and
check the features match the batch build exactly.
"""
from __future__ import annotations

import json
import logging
from datetime import date

import duckdb
import pandas as pd

from . import availability, base, context, form
from .roles import cluster, comparables, opponent, review

log = logging.getLogger(__name__)

ID_COLS = base.KEYS + ["is_target"]
TARGET_COLS = base.TARGETS + ["min", "fga", "fg3a", "fta", "tov"]


def build_features(con: duckdb.DuckDBPyConnection, as_of: date | None = None,
                   refit_roles: bool = False) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    groups: dict[str, list[str]] = {}
    df = base.combined(con, as_of)
    log.info("frame: %d rows (%d targets)", len(df), int(df["is_target"].sum()))

    f, g = form.player_form(df)
    df = pd.concat([df, f], axis=1)
    groups.update(g)

    df, g = context.attach(df, context.team_schedule(con, as_of))
    groups.update(g)

    df, g = availability.attach(con, df)
    groups.update(g)

    prof = cluster.profiles(df)
    models = cluster.load_or_fit(df, prof, refit=refit_roles)
    tags = review.apply_overrides(con, df, cluster.assign(prof, models))
    tags = pd.concat([tags, cluster.derived_tags(df, models)], axis=1)
    df = pd.concat([df, tags], axis=1)
    opp, opp_cols = opponent.opp_vs_tag(df)
    arch_opp, arch_opp_cols = opponent.opp_vs_tag(df, opponent.ARCHETYPE_STATS)
    df = pd.concat([df, opp, arch_opp], axis=1)
    arch = [c for c in tags.columns if c == "tag_archetype" or c.startswith("p_archetype_")]
    groups["roles"] = [c for c in tags.columns if c not in arch]
    groups["opp_by_role"] = opp_cols
    groups["archetype"] = arch + arch_opp_cols

    comp_table = comparables.build_table(con, sorted(df["season"].unique()))
    comp, comp_cols = comparables.opp_features(con, df, comp_table)
    df = pd.concat([df, comp], axis=1)
    groups["comparables"] = comp_cols

    df = df.copy()  # de-fragment after many column joins
    df["is_warmup"] = (df["season"] == cluster.FIT_SEASON).astype(int)
    feats = [c for cols in groups.values() for c in cols]
    keep = ID_COLS + ["is_warmup"] + [c for c in TARGET_COLS if c not in ID_COLS] + feats
    out = df.loc[df["is_target"], list(dict.fromkeys(keep))].reset_index(drop=True)
    return out, groups


def save_features(con: duckdb.DuckDBPyConnection, df: pd.DataFrame, groups: dict[str, list[str]]) -> None:
    con.register("_feat", df)
    try:
        con.execute("CREATE OR REPLACE TABLE features AS SELECT * FROM _feat")
    finally:
        con.unregister("_feat")
    con.execute("CREATE OR REPLACE TABLE feature_groups (grp VARCHAR, feature VARCHAR)")
    con.executemany("INSERT INTO feature_groups VALUES (?, ?)",
                    [(g, c) for g, cols in groups.items() for c in cols])
    from datetime import date as _d
    from .. import config
    table = comparables.build_table(con, sorted(df["season"].unique()))
    comparables.save_table(con, table, config.season_for(_d.today()))
    log.info("saved %d rows x %d features in %d groups", len(df),
             sum(len(v) for v in groups.values()), len(groups))
