"""The Performance page's data: JSON shape from a small fixture database, the monitor_metrics switch,
and the few places where being honest needs code (partial weeks, thin bins, promotion vs refit)."""
import json
from datetime import date, datetime, timedelta

import joblib
import numpy as np
import pandas as pd
import pytest

from propscout import db, performance, public_demo
from propscout.eval.dist import poisson
from propscout.learn import registry

T0 = datetime(2026, 12, 7)  # a Monday


class FixedModel:
    """Stands in for a saved champion: Poisson around a feature column."""
    def predict(self, df, stat):
        return poisson(df["feat"].to_numpy(float), 90)


def _changelog(con, ts, version, stat, detail):
    con.execute("INSERT INTO model_registry VALUES (?, ?, 'lgbm', '{}', ?, ?, ?, 'champion', '{}')",
                [version, stat, ts.date(), ts, f"{version}.joblib"])
    con.execute("INSERT INTO changelog VALUES (?, 'champion', ?, ?, '{}')", [ts, version, detail])


@pytest.fixture
def world(con, tmp_path, monkeypatch):
    """Ten game days (Mon Dec 7 to Wed Dec 16), 40 players a day, one stat, two model versions."""
    monkeypatch.setattr(registry, "MODEL_DIR", tmp_path / "models")
    (tmp_path / "models").mkdir()
    _changelog(con, T0 - timedelta(days=1), "pts-a", "pts", "initial champion")
    _changelog(con, T0 + timedelta(days=7, hours=10), "pts-b", "pts", "refresh: no challenger clearly better")
    for v in ("pts-a", "pts-b"):
        joblib.dump(FixedModel(), tmp_path / "models" / f"{v}.joblib")
    rng = np.random.default_rng(1)
    for i in range(10):
        d = T0 + timedelta(days=i)
        gid, tip = f"g{i}", d + timedelta(hours=24)
        con.execute("INSERT INTO games VALUES (?, '2026-27', ?, ?, 'BOS', 'NYK', 3, ?)", [gid, d.date(), tip, tip])
        mu = rng.uniform(10, 25, 40)
        y = rng.poisson(mu)
        db.upsert(con, "player_games", pd.DataFrame({"game_id": gid, "player_id": range(40), "game_date": d.date(),
                                                     "pts": y, "reb": 5, "ast": 5}))
        line = np.floor(mu) + 0.5
        one = pd.DataFrame({
            "game_id": gid, "player_id": range(40), "game_date": pd.Timestamp(d), "stat": "pts", "book": "x", "line": line,
            "seen_at": tip - timedelta(hours=1), "tip_utc": tip, "model_version": "pts-a" if i < 7 else "pts-b",
            "model_mean": mu, "feat": mu, "p_over_model": FixedModel().predict(pd.DataFrame({"feat": mu}), "pts").p_over(line),
            "p_over_fair": 0.5, "over_american": -110, "under_american": -110, "pts": -1})  # a stray outcome column: ignored
        late = one.assign(seen_at=tip + timedelta(minutes=5), p_over_model=0.99, book="z")  # after tip-off: never counted
        feats = one[["game_id", "player_id", "game_date", "tip_utc", "feat", "pts"]].assign(
            min_ewm4=[30.0] * 38 + [12.0, 30.0], games_szn=[10] * 39 + [1], is_warmup=0, pts_l15=mu)  # 38 qualify
        run = tmp_path / "agent" / f"r{i}-pick-0"
        run.mkdir(parents=True)
        pd.concat([one, one.assign(book="y")]).to_parquet(run / "predictions.parquet")
        feats.to_parquet(run / "features.parquet")
        after = tmp_path / "agent" / f"r{i}-pick-1"
        after.mkdir()
        late.to_parquet(after / "predictions.parquet")
        feats.assign(feat=1.0).to_parquet(after / "features.parquet")
    bets = [("b1", "g0", False, "won", 10, 9.0, 0.02), ("b2", "g1", False, "lost", 10, -10.0, None),
            ("b3", "g8", False, "lost", 5, -5.0, -0.01), ("b4", "g9", False, "open", 5, None, None),
            ("b5", "g0", True, "won", 99, 90.0, 0.5)]  # practice run: ignored
    con.executemany("INSERT INTO paper_bets (bet_id, game_id, dry_run, status, stake, pnl, clv_p) VALUES (?, ?, ?, ?, ?, ?, ?)", bets)
    return con, tmp_path


def test_json_shape_and_values(world, tmp_path, monkeypatch):
    con, data_dir = world
    monkeypatch.setattr("propscout.export.OUT", tmp_path / "export")
    monkeypatch.setattr("propscout.config.DATA_DIR", data_dir)
    performance.export(con)
    d = json.loads((tmp_path / "export" / "performance.json").read_text())
    assert set(d) == {"generated_at", "last_game", "target_coverage", "live_origin", "weekly", "calibration", "min_bin",
                      "bets", "versions"}
    assert d["live_origin"] == "computed" and d["last_game"] == "2026-12-16"
    a, b = d["weekly"]
    assert (a["week_start"], a["n_nll"], a["versions"], a["partial"]) == ("2026-12-07", 7 * 38, ["pts-a"], False)
    assert (b["week_start"], b["n_nll"], b["versions"], b["partial"]) == ("2026-12-14", 2 * 38, ["pts-b"], True)
    assert {a["source"], b["source"]} == {"live"}
    assert 0.7 < a["coverage80"] < 0.9 and 2 < a["nll"] < 4   # the fixture's model is the true one
    c = d["calibration"][0]
    assert c["n"] == 400 and c["logloss_market"] == pytest.approx(np.log(2), abs=1e-4)
    assert c["logloss_model"] < 1  # the after-tip rows (P(over) = 0.99) would push it far above
    assert set(c["bins"]) == {"model", "market"} and sum(x["n"] for x in c["bins"]["model"]) == 400
    assert all(x["drawn"] == (x["n"] >= performance.MIN_BIN) for x in c["bins"]["model"])
    assert [x["units"] for x in d["bets"]["days"]] == [9, -1, -6]
    assert [(w["bets"], w["n_clv"]) for w in d["bets"]["weeks"]] == [(2, 1), (1, 1)]
    assert d["bets"]["open"] == 1 and d["bets"]["clv"]["n"] == 2 and d["bets"]["clv"]["lo"] is None  # two dates: no interval
    assert [v["kind"] for v in d["versions"]] == ["initial", "refit"]
    public = public_demo.sanitize(d)
    assert [(x["bets"], x["pnl"]) for x in public["bets"]["days"]] == []  # too few wins and losses to publish
    assert [w["pnl"] for w in public["bets"]["weeks"]] == [None, None]
    assert {k: v for k, v in public.items() if k != "bets"} == {k: v for k, v in d.items() if k != "bets"}


def test_monitor_table_replaces_the_fallback_and_keeps_sources_apart(world):
    con, data_dir = world
    con.execute("""CREATE TABLE IF NOT EXISTS monitor_metrics (week_start DATE, stat VARCHAR, model_version VARCHAR,
                   source VARCHAR, metric VARCHAR, value DOUBLE, n INTEGER, computed_at TIMESTAMP,
                   PRIMARY KEY (week_start, stat, model_version, source, metric))""")
    put = lambda *r: con.execute("INSERT INTO monitor_metrics VALUES (?, ?, ?, ?, ?, ?, ?, now()::TIMESTAMP)", list(r))
    assert performance.build(con, data_dir)["live_origin"] == "computed"          # table there but empty
    put(date(2026, 11, 30), "pts", "pts-z", "backfill", "nll", 3.3, 50)
    d = performance.build(con, data_dir)                                          # backfill only: live still computed
    assert d["live_origin"] == "computed" and [w["source"] for w in d["weekly"]] == ["backfill", "live", "live"]
    put(date(2026, 12, 7), "pts", "pts-a", "live", "nll", 3.0, 100)
    put(date(2026, 12, 7), "pts", "pts-b", "live", "nll", 4.0, 300)
    put(date(2026, 12, 7), "pts", "pts-a", "live", "ece_over", 0.1, 100)          # not a row mean: never averaged
    d = performance.build(con, data_dir)
    live = [w for w in d["weekly"] if w["source"] == "live"]
    assert d["live_origin"] == "monitor_metrics" and len(live) == 1
    assert live[0]["nll"] == pytest.approx(3.75) and live[0]["n_nll"] == 400 and "ece_over" not in live[0]


def test_model_that_does_not_reproduce_its_predictions_is_not_scored(world):
    con, data_dir = world
    path = registry.MODEL_DIR / "pts-b.joblib"
    joblib.dump(ShiftedModel(), path)
    assert [w["versions"] for w in performance.build(con, data_dir)["weekly"]] == [["pts-a"]]
    path.unlink()
    assert [w["versions"] for w in performance.build(con, data_dir)["weekly"]] == [["pts-a"]]


class ShiftedModel(FixedModel):
    def predict(self, df, stat):
        return super().predict(df.assign(feat=df["feat"] + 1), stat)


def test_promotion_is_told_apart_from_refit(con):
    _changelog(con, T0, "pts-1", "pts", "initial champion (Phase 4 harness winner)")
    _changelog(con, T0 + timedelta(1), "pts-2", "pts", "simplify: drop comparables from LightGBM")
    _changelog(con, T0 + timedelta(2), "pts-3", "pts", "refresh: no challenger clearly better; same config, newer data")
    _changelog(con, T0 + timedelta(3), "pts-4", "pts", "promoted: delta NLL -0.0100 [-0.0200, -0.0010] vs pts-3")
    assert [v["kind"] for v in performance.model_versions(con)] == ["initial", "manual", "refit", "promotion"]


def test_empty_database_exports_an_empty_page(con, tmp_path):
    d = performance.build(con, tmp_path)
    assert d["weekly"] == d["calibration"] == d["versions"] == d["bets"]["days"] == []
