"""Leakage tests against the real database (slow: run with `pytest -m slow`).

1. As-of rebuild: features built as of date D (history truncated to < D, D's
   rows have no stats) must equal the batch features for D's games.
2. Poison: overwrite every box score on or after D and flip every injury report
   printed after the first cutoff on D to "Out"; features for games on D and
   earlier must not change.
"""
from datetime import date

import duckdb
import numpy as np
import pandas as pd
import pytest

from propscout import config, db
from propscout.features.pipeline import build_features

pytestmark = pytest.mark.slow
AS_OF_DATES = [date(2024, 1, 15), date(2026, 11, 20)]
POISON_DATE = date(2025, 2, 3)
KEY = ["game_id", "player_id"]


@pytest.fixture(scope="module")
def real():
    if not config.DB_PATH.exists():
        pytest.skip("no local database")
    try:
        con = duckdb.connect(str(config.DB_PATH), read_only=True)
    except duckdb.IOException:
        pytest.skip("database busy")
    mem = db.connect(":memory:")
    mem.execute(f"ATTACH '{config.DB_PATH}' AS src (READ_ONLY)")
    con.close()
    for t in ("games", "player_games", "team_games", "player_starts", "injury_reports", "injury_status"):
        mem.execute(f"INSERT INTO {t} SELECT * FROM src.{t}")
    mem.execute("DETACH src")
    yield mem
    mem.close()


@pytest.fixture(scope="module")
def batch(real):
    df, groups = build_features(real)
    return df, [c for cols in groups.values() for c in cols]


def _compare(a: pd.DataFrame, b: pd.DataFrame, feats: list[str]) -> None:
    m = a.merge(b, on=KEY, suffixes=("_a", "_b"))
    m = m[m["team_abbr_a"] == m["team_abbr_b"]]  # a mid-day trade legitimately differs
    assert len(m) > 50, "too few rows to compare"
    bad = {}
    for f in feats:
        x, y = m[f"{f}_a"].astype(float).to_numpy(), m[f"{f}_b"].astype(float).to_numpy()
        ok = np.isclose(x, y, rtol=1e-7, atol=1e-9, equal_nan=True)
        if not ok.all():
            bad[f] = int((~ok).sum())
    assert not bad, f"features differ: {bad}"


def test_no_infinite_values(batch):
    df, feats = batch
    vals = df[feats].astype(float).to_numpy()
    assert not np.isinf(vals).any()


@pytest.mark.parametrize("d", AS_OF_DATES)
def test_as_of_rebuild_matches_batch(real, batch, d):
    df, feats = batch
    asof, _ = build_features(real, as_of=d)
    assert asof[["pts", "min"]].isna().all().all(), "as-of rows must not carry stats"
    _compare(df[df["game_date"] == pd.Timestamp(d)], asof, feats)


def test_poisoned_future_does_not_change_past(real, batch):
    df, feats = batch
    d = POISON_DATE
    real.execute("CREATE OR REPLACE TABLE _bk_pg AS SELECT * FROM player_games")
    real.execute("CREATE OR REPLACE TABLE _bk_tg AS SELECT * FROM team_games")
    real.execute("CREATE OR REPLACE TABLE _bk_is AS SELECT * FROM injury_status")
    try:
        first_cutoff = real.execute(
            f"SELECT min(tip_utc) - INTERVAL {config.CUTOFF_MINUTES} MINUTE FROM games WHERE game_date = ?",
            [d]).fetchone()[0]
        real.execute("""UPDATE player_games SET pts = 99, reb = 99, ast = 99, min = 48, fga = 50, fg3a = 30,
                        fta = 30, tov = 9, stl = 9, blk = 9, fg3m = 20, oreb = 20, dreb = 20
                        WHERE game_date >= ?""", [d])
        real.execute("UPDATE team_games SET pts = 200, fga = 150, tov = 40, oreb = 40, poss = 160 WHERE game_date >= ?", [d])
        real.execute("UPDATE injury_status SET status = 'Out' WHERE report_utc > ?", [first_cutoff])
        poisoned, _ = build_features(real)
    finally:
        real.execute("CREATE OR REPLACE TABLE player_games AS SELECT * FROM _bk_pg")
        real.execute("CREATE OR REPLACE TABLE team_games AS SELECT * FROM _bk_tg")
        real.execute("CREATE OR REPLACE TABLE injury_status AS SELECT * FROM _bk_is")
    # Compare the 3 days before D plus D's games whose own cutoff is at or before the
    # first poisoned report time (later games on D may legitimately use those reports).
    cutoff = lambda x: x["tip_utc"] - pd.Timedelta(minutes=config.CUTOFF_MINUTES)

    def window(x):
        before = (x["game_date"] < pd.Timestamp(d)) & (x["game_date"] >= pd.Timestamp(d) - pd.Timedelta(days=3))
        first_games = (x["game_date"] == pd.Timestamp(d)) & (cutoff(x) <= pd.Timestamp(first_cutoff))
        return x[before | first_games]

    w = window(df)
    assert (w["game_date"] == pd.Timestamp(d)).any(), "no game on D was compared"
    _compare(w, window(poisoned), feats)
