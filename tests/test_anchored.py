"""Market-anchored layer and settled-lines dataset."""
from datetime import datetime, timedelta

import duckdb
import numpy as np
import pandas as pd
import pytest

from propscout.learn import settled
from propscout.models import anchored as A


def synth(n=3000, seed=0, info=0.0, weeks=6):
    """Market is right on average; the model has `info` share of the true signal in segment s0 only."""
    rng = np.random.default_rng(seed)
    true = rng.normal(0, 0.6, n)                          # true logit
    market = true + rng.normal(0, 0.5, n)                 # market sees most of it
    seg = rng.choice(["s0", "s1", "s2"], n)
    model = market + rng.normal(0, 0.8, n) + np.where(seg == "s0", info * (true - market), 0)
    y = rng.random(n) < A.sigmoid(true)
    dates = pd.Timestamp("2026-11-30") + pd.to_timedelta(rng.integers(0, 7 * weeks, n), unit="D")
    return pd.DataFrame({"game_id": [f"g{i}" for i in range(n)], "player_id": 1, "stat": "pts", "book": "b",
                         "game_date": dates, "segment": seg, "p_over_fair": A.sigmoid(market),
                         "p_over_model": A.sigmoid(model), "went_over": y.astype(float),
                         "line_move": rng.normal(size=n)}).sort_values("game_date").reset_index(drop=True)


def test_zero_coefficients_return_the_market():
    df = synth(500)
    m = A.Anchored().fit(df)
    m._w = np.zeros_like(m._w)
    np.testing.assert_allclose(m.predict(df), np.clip(df["p_over_fair"], A.EPS, 1 - A.EPS), rtol=1e-9)


def test_noise_model_is_shrunk_towards_the_market():
    m = A.Anchored().fit(synth(4000, info=0.0))
    assert abs(m.coef_["beta0"]) < 0.1                    # pure-noise disagreement earns ~no weight


def test_informative_segment_gets_weight_and_unknown_segment_uses_global():
    df = synth(6000, info=1.0)
    m = A.Anchored().fit(df)
    t = m.segment_table().set_index("segment")
    assert t.loc["s0", "beta"] > t.loc["s1", "beta"] + 0.05
    new = df.head(50).assign(segment="never_seen")
    X, off, z = m._design(new)
    expected = A.sigmoid(off + m.coef_["b0"] + m.coef_["beta0"] * z)
    np.testing.assert_allclose(m.predict(new), expected, rtol=1e-9)


def test_walk_forward_uses_only_earlier_weeks():
    df = synth(4000)
    a = A.walk_forward(df, min_train=500)
    bad = df.copy()
    last = A.week_start(bad["game_date"]) == A.week_start(bad["game_date"]).max()
    bad.loc[last, "went_over"] = 1.0 - bad.loc[last, "went_over"]   # rewrite the future
    b = A.walk_forward(bad, min_train=500)
    keep = A.week_start(a["game_date"]) < A.week_start(df["game_date"]).max()
    np.testing.assert_allclose(a.loc[keep, "p_anchored"], b.loc[keep, "p_anchored"])
    assert (a.groupby(A.week_start(a["game_date"]))["fit_rows"].first().diff().dropna() > 0).all()


def test_eligibility_needs_out_of_sample_evidence_before_the_date():
    df = synth(9000, info=1.0, weeks=8)
    wf = A.walk_forward(df, min_train=1000)
    t = A.eligible_segments(wf).set_index("segment")
    assert t.loc["s0", "eligible"] and not t.loc["s1", "eligible"]
    early = A.eligible_segments(wf, before=wf["game_date"].min())
    assert early.empty


# ------------------------------------------------------------------ settled dataset
def _db(tmp_path):
    con = duckdb.connect(str(tmp_path / "t.duckdb"))
    con.execute("CREATE TABLE games (game_id VARCHAR, game_status INTEGER)")
    con.execute("CREATE TABLE player_games (game_id VARCHAR, player_id BIGINT, pts INT, reb INT, ast INT)")
    con.execute("""CREATE TABLE prop_lines (source VARCHAR, book VARCHAR, event_id VARCHAR, source_player_id VARCHAR,
                   market VARCHAR, line DOUBLE, is_main_line BOOLEAN, over_american INT, under_american INT,
                   seen_at TIMESTAMP, start_utc TIMESTAMP)""")
    con.execute("CREATE VIEW prop_open AS SELECT * FROM prop_lines")
    con.execute("CREATE TABLE role_families (axis VARCHAR, family_id INT, name VARCHAR, tag_ids VARCHAR, created_at TIMESTAMP)")
    con.execute("INSERT INTO role_families VALUES ('archetype', 0, 'bigs', '[0, 3]', now())")
    con.execute("INSERT INTO games VALUES ('g1', 3), ('g2', 1)")
    con.execute("INSERT INTO player_games VALUES ('g1', 7, 25, 5, 3)")
    tip = datetime(2026, 12, 10, 0, 0)
    con.execute("INSERT INTO prop_lines VALUES ('s','fd','e1','p7','player_points',23.5,true,-110,-110,?,?)",
                [tip - timedelta(hours=10), tip])
    return con, tip


def _run(tmp_path, tip, pts_in_parquet):
    d = tmp_path / "agent" / "20261209-pick-aaaaaa"
    d.mkdir(parents=True)
    pd.DataFrame([{
        "source": "s", "book": "fd", "event_id": "e1", "source_player_id": "p7", "market": "player_points",
        "game_id": g, "player_id": 7, "player_name": "X", "stat": "pts", "line": 24.5, "over_american": -110,
        "under_american": -110, "seen_at": tip - timedelta(hours=1), "tip_utc": tip, "game_date": tip.date(),
        "p_over_model": 0.55, "p_over_raw": 0.55, "p_over_fair": 0.5, "pts_ewm4": 22.0, "min_l3": 34.0,
        "min_szn": 32.0, "tm_out_min": 10.0, "b2b": 0, "tag_archetype": 3, "pts": pts_in_parquet,
        "team_abbr": "A", "opp_abbr": "B"} for g in ("g1", "g2")]).to_parquet(d / "predictions.parquet")


def test_settled_rows_use_pick_time_inputs_and_player_games_outcomes(tmp_path):
    con, tip = _db(tmp_path)
    _run(tmp_path, tip, pts_in_parquet=0)                 # garbage box score inside the run file
    df = settled.build(con, tmp_path)
    assert len(df) == 1                                   # g2 isn't final yet
    r = df.iloc[0]
    assert r["actual"] == 25 and r["went_over"] == 1.0    # from player_games, not the parquet
    assert r["line_move"] == pytest.approx(1.0) and r["family"] == "bigs" and r["segment"] == "bigs:pts"
    assert r["line_vs_recent"] == pytest.approx(2.5) and r["min_trend"] == pytest.approx(2.0)
    assert not set(settled.OUTCOME_COLS) & set(df.columns)   # no box-score columns leak through
