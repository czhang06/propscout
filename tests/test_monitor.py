import json
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from propscout import config, db, tick
from propscout.eval import metrics as M
from propscout.eval.dist import Dist, poisson
from propscout.learn import registry
from propscout.monitor import backfill, drift, live, rules, store, weekly
from propscout.monitor import metrics as MM

W = pd.Timestamp("2026-12-14")
T = rules.THRESHOLDS


# ------------------------------------------------------------ metrics
def test_week_starts_on_monday():
    got = MM.week_start(["2026-12-14", "2026-12-20", "2026-12-21"])
    assert list(got) == [W, W, pd.Timestamp("2026-12-21")]


def test_scores_on_a_known_distribution():
    d = Dist(np.array([[0.5, 0.25, 0.25], [0.5, 0.25, 0.25]]))
    s = MM.score_dist(d, [0, 2])
    assert s["nll"].tolist() == pytest.approx([np.log(2), np.log(4)])
    assert s["ae"].tolist() == pytest.approx([0.75, 1.25])
    # y=0 covers probabilities 0-0.5, of which 0.1-0.5 is inside; y=2 covers 0.75-1, 0.75-0.9 inside
    assert s["cov80"].tolist() == pytest.approx([0.8, 0.6])


def test_coverage_is_80_percent_when_calibrated_even_for_small_counts():
    d = poisson(np.full(1, 1.3), 15)
    cov = MM.central_coverage(Dist(np.repeat(d.pmf, 15, axis=0)), np.arange(15))
    assert float((cov * d.pmf[0]).sum()) == pytest.approx(0.8)
    rng = np.random.default_rng(0)
    y = rng.poisson(1.3, 20_000)
    pit = M.randomized_pit(Dist(np.repeat(d.pmf, len(y), axis=0)), y, rng)
    many = MM.central_coverage(Dist(np.repeat(d.pmf, len(y), axis=0)), y).mean()
    assert many == pytest.approx(((pit >= 0.1) & (pit <= 0.9)).mean(), abs=0.01)  # the harness's measure


def test_weekly_metrics_are_per_week_stat_and_version():
    key = {"week_start": W, "stat": "pts"}
    dist = pd.DataFrame([{**key, "model_version": "a", "nll": 1.0, "ae": 2.0, "cov80": 1.0},
                         {**key, "model_version": "a", "nll": 3.0, "ae": 4.0, "cov80": 0.0},
                         {**key, "model_version": "b", "nll": 9.0, "ae": 9.0, "cov80": 1.0}])
    over = pd.DataFrame([{**key, "model_version": "a", "p": 0.75, "went_over": o} for o in (1.0, 1.0, 1.0, 0.0)]
                        + [{**key, "model_version": "b", "p": 0.9, "went_over": 0.0}])
    m = MM.weekly_metrics(dist, over).set_index(["model_version", "metric"])
    assert m.loc[("a", "nll"), "value"] == 2 and m.loc[("a", "mae"), "value"] == 3
    assert m.loc[("a", "coverage80"), "value"] == 0.5 and m.loc[("a", "nll"), "n"] == 2
    assert m.loc[("a", "ece_over"), "value"] == pytest.approx(0) and m.loc[("a", "ece_over"), "n"] == 4
    assert m.loc[("b", "ece_over"), "value"] == pytest.approx(0.9)


def test_psi():
    rng = np.random.default_rng(1)
    ref = MM.PSIReference(rng.normal(size=20_000))
    assert ref.psi(rng.normal(size=600)) < 0.05
    assert ref.psi(rng.normal(1, 1, size=600)) > 0.5
    # exact value for a flag: 80/20 -> 50/50
    flag = MM.PSIReference([0] * 80 + [1] * 20)
    assert flag.psi([0, 1]) == pytest.approx((0.5 - 0.8) * np.log(0.5 / 0.8) + (0.5 - 0.2) * np.log(0.5 / 0.2))


def test_psi_sees_zero_spikes_and_missing_values():
    rng = np.random.default_rng(2)
    base = np.where(rng.random(5000) < 0.35, 0.0, rng.gamma(2, 20, 5000))
    ref = MM.PSIReference(base)
    assert ref.psi(base[:600]) < 0.05
    assert ref.psi(np.zeros(300)) > 1      # the missing-injury-report bug
    assert ref.psi(np.full(300, np.nan)) > 1
    ones = MM.PSIReference(np.ones(500))   # a flag that was always 1
    assert ones.psi(np.ones(50)) == pytest.approx(0) and ones.psi(np.zeros(50)) > 1


# ------------------------------------------------------------ rules
def _m(value, metric, week=W, n=600, stat="pts", version="v", source="live"):
    return {"week_start": week, "stat": stat, "model_version": version, "source": source, "metric": metric,
            "value": value, "n": n}


def _rules(rows, drift_rows=()):
    a = rules.evaluate(pd.DataFrame(rows), pd.DataFrame(list(drift_rows)))
    return a["rule"].tolist()


@pytest.mark.parametrize("value,alerts", [(0.70, 0), (0.90, 0), (0.6999, 1), (0.9001, 1), (0.8, 0)])
def test_coverage_boundary(value, alerts):
    assert _rules([_m(value, "coverage80")]) == ["coverage"] * alerts


def test_calibration_boundary():
    assert _rules([_m(T.ece_max, "ece_over")]) == []
    assert _rules([_m(T.ece_max + 1e-6, "ece_over")]) == ["calibration"]


def _history(k, value=3.0, gap=1):
    return [_m(value, "nll", W - pd.Timedelta(weeks=gap + i)) for i in range(k)]


def test_nll_boundary_and_history():
    worse, equal = 3.0 + T.nll_margin + 1e-6, 3.0 + T.nll_margin - 1e-9
    assert _rules(_history(4) + [_m(worse, "nll")]) == ["nll"]
    assert _rules(_history(4) + [_m(equal, "nll")]) == []
    assert _rules(_history(T.nll_min_weeks - 1) + [_m(worse, "nll")]) == []  # too little history
    assert _rules(_history(4, gap=T.nll_lookback_weeks + 1) + [_m(worse, "nll")]) == []  # last season's
    assert _rules(_history(4) + [_m(2.0, "nll")]) == []  # better is never an alert


def test_nll_baseline_is_the_last_four_weeks_across_versions():
    rows = _history(4) + [_m(9.0, "nll", W - pd.Timedelta(weeks=5), version="old"), _m(3.2, "nll", version="new")]
    a = rules.evaluate(pd.DataFrame(rows), pd.DataFrame())
    assert a["rule"].tolist() == ["nll"] and a["threshold"].iloc[0] == pytest.approx(3.0 + T.nll_margin)
    assert _rules(_history(4) + [_m(3.2, "nll", source="backfill")]) == []  # sources never mix


def test_small_weeks_are_never_judged():
    n = T.min_n - 1
    assert _rules([_m(0.1, "coverage80", n=n), _m(0.9, "ece_over", n=n)] + _history(4) + [_m(9, "nll", n=n)]) == []
    assert _rules([_m(0.1, "coverage80", n=T.min_n)]) == ["coverage"]
    # two versions in one week are judged together
    assert _rules([_m(0.1, "coverage80", n=n, version=v) for v in "ab"]) == ["coverage"]


def test_drift_boundary():
    row = {"week_start": W, "source": "live", "feature": "pts_ewm4", "n": T.min_n}
    assert _rules([], [{**row, "psi": T.psi_max}]) == []
    assert _rules([], [{**row, "psi": T.psi_max + 1e-6}]) == ["drift"]
    assert _rules([], [{**row, "psi": 5.0, "n": T.min_n - 1}]) == []
    team = {**row, "feature": "tm_out_min"}
    assert _rules([], [{**team, "psi": T.psi_max_team}]) == []
    assert _rules([], [{**team, "psi": T.psi_max_team + 1e-6}]) == ["drift"]
    assert _rules([], [{**row, "feature": "days_since_last", "psi": 5.0}]) == []


# ------------------------------------------------------------ storage
def test_rerun_replaces_the_week_and_nothing_else(con):
    m = pd.DataFrame([_m(0.5, "coverage80"), _m(0.8, "coverage80", W - pd.Timedelta(weeks=1))]).drop(columns="source")
    d = pd.DataFrame([{"week_start": W, "feature": "x", "psi": 1.0, "n": 500, "n_ref": 9}])
    store.save(con, "backfill", m, d)
    store.save(con, "live", m, d)
    count = lambda: [con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
                     for t in ("monitor_metrics", "monitor_drift", "monitor_alerts")]
    before = count()
    assert before == [4, 2, 4]
    store.save(con, "live", m, d)
    assert count() == before
    # box scores were corrected: the week no longer alerts, and the old alert goes away
    a = store.save(con, "live", m.head(1).assign(value=0.8), d.assign(psi=0.0))
    assert a.empty and count() == [4, 2, 2]
    store.save(con, "live", m.head(0), d.head(0))  # nothing scored: history is kept
    assert count() == [4, 2, 2]


# ------------------------------------------------------------ live scoring, end to end
class FakeModel:
    def predict(self, df, stat):
        return poisson(df["mu"].to_numpy(), 90)

    def importance(self):
        return pd.DataFrame({"feature": ["mu", "team_game_no"], "gain": [2.0, 1.0]})


@pytest.fixture
def world(con, tmp_path, monkeypatch):
    """Two slates in the week of 2026-12-14, one pick run each, and one model per slate."""
    monkeypatch.setattr(registry, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    (tmp_path / "models").mkdir()
    import joblib
    rng = np.random.default_rng(3)
    joblib.dump(FakeModel(), tmp_path / "models" / "m.joblib")
    for v, through in (("good", "2026-12-13"), ("leaky", "2026-12-16")):
        con.execute("INSERT INTO model_registry VALUES (?, 'pts', 'lgbm', '{}', ?, ?, 'm.joblib', 'retired', '{}')",
                    [v, through, datetime(2026, 12, 14)])
    train = pd.DataFrame({"game_date": pd.Timestamp("2026-12-01"), "mu": rng.normal(20, 4, 900), "report_ok": 1.0,
                          "tm_out_min": 5.0, "tm_out_usg": 0.1, "min_ewm4": 30.0, "games_szn": 10})
    con.register("_t", train)
    con.execute("CREATE TABLE features AS SELECT * FROM _t")
    for day, version, gid in (("20261215", "good", "g1"), ("20261216", "leaky", "g2")):
        n = 400
        tip = pd.Timestamp(day) + pd.Timedelta(days=1)
        f = pd.DataFrame({"game_id": gid, "player_id": np.arange(n), "game_date": pd.Timestamp(day), "tip_utc": tip,
                          "mu": rng.normal(20, 4, n), "pts": np.nan, "pts_l15": 1.0, "min_ewm4": 30.0,
                          "games_szn": 10, "is_warmup": 0, "report_ok": 1.0, "tm_out_min": 5.0, "tm_out_usg": 0.1})
        f.loc[0, "min_ewm4"] = 5.0  # not a rotation player
        d = tmp_path / "agent" / f"{day}-pick-aaaaaa"
        d.mkdir(parents=True)
        f.to_parquet(d / "features.parquet")
        p = f.assign(stat="pts", book="b", source="s", event_id="e", source_player_id="x", market="m",
                     seen_at=tip - pd.Timedelta(hours=1), line=19.5, model_version=version, p_over_fair=0.5,
                     model_mean=FakeModel().predict(f, "pts").mean(), p_over_model=0.5)
        p.to_parquet(d / "predictions.parquet")
        db.upsert(con, "games", pd.DataFrame([{"game_id": gid, "game_date": pd.Timestamp(day), "game_status": 3}]))
        # player 1 did not play
        db.upsert(con, "player_games", pd.DataFrame(
            {"game_id": gid, "player_id": np.delete(np.arange(n), 1), "pts": np.delete(rng.poisson(f["mu"]), 1),
             "reb": 1, "ast": 1}))
    return con


def test_live_scoring_uses_the_saved_run_and_refuses_leaky_models(world, tmp_path):
    r = live.score(world, W, W + pd.Timedelta(days=7), tmp_path)
    m = r["metrics"].set_index("metric")
    assert set(m["model_version"]) == {"good"}         # trained through game day: never scored
    assert r["skipped"] == 398
    assert m.loc["nll", "n"] == 398                    # 400 less one bench player and one who sat out
    assert 0.7 < m.loc["coverage80", "value"] < 0.9
    assert r["max_mean_diff"] == pytest.approx(0, abs=1e-9)
    assert set(r["drift"]["feature"]) == {"mu", "report_ok", "tm_out_min", "tm_out_usg"}  # not team_game_no


def test_weekly_job_runs_once_and_is_idempotent(world, tmp_path):
    monday = datetime(2026, 12, 21, 11, 0)  # 6 AM ET
    assert weekly.last_complete_week(monday) == date(2026, 12, 14)
    assert weekly.last_complete_week(datetime(2026, 12, 21, 4, 0)) == date(2026, 12, 7)  # still Sunday in ET
    assert not weekly.run_if_due(world, monday)        # box scores not loaded yet
    world.execute("INSERT INTO tick_log VALUES ('logs', '2026-12-21', ?)", [monday])
    assert weekly.run_if_due(world, monday)
    rows = world.execute("SELECT * EXCLUDE computed_at FROM monitor_metrics ORDER BY metric").fetchall()
    assert len(rows) == 5
    assert not weekly.run_if_due(world, monday)
    weekly.run(world, monday, data_dir=tmp_path)
    assert world.execute("SELECT * EXCLUDE computed_at FROM monitor_metrics ORDER BY metric").fetchall() == rows
    s = json.loads((tmp_path / store.STATUS_FILE).read_text())
    assert s["status"] == "ok" and s["week_start"] == "2026-12-14"


def test_a_failing_monitor_never_breaks_the_tick(con, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    now = datetime(2026, 12, 21, 11, 0)
    con.execute("INSERT INTO tick_log VALUES ('logs', '2026-12-21', ?)", [now])
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise RuntimeError("bad week")
    monkeypatch.setattr(live, "score", boom)
    monkeypatch.setattr(tick.nba, "ingest_schedule", lambda *a, **k: None)
    tick.run_tick(con, now)
    tick.run_tick(con, now)                            # one try a day, not one every ten minutes
    assert calls == [1]
    assert json.loads((tmp_path / store.STATUS_FILE).read_text())["status"] == "error"
    assert con.execute("SELECT count(*) FROM tick_log WHERE kind = 'monitor'").fetchone()[0] == 0


# ------------------------------------------------------------ backfill
def test_backfill_is_walk_forward_and_named_apart_from_production():
    rng = np.random.default_rng(4)
    days = pd.date_range("2022-08-01", "2022-12-31", freq="D").repeat(4)
    f = pd.DataFrame({"game_date": days, "mu": rng.normal(20, 4, len(days)), "is_warmup": 0, "pts_l15": 20.0,
                      "min_ewm4": 30.0, "games_szn": 10, "report_ok": 1.0, "tm_out_min": 5.0, "tm_out_usg": 0.1})
    f["pts"] = rng.poisson(f["mu"])
    for c in ("pts_l5", "pts_ewm12", "pts_szn"):
        f[c] = 20.0
    seen = []

    class Spy(FakeModel):
        def fit(self, train, stat):
            self.through = train["game_date"].max()

        def predict(self, df, stat):
            seen.append((self.through, df["game_date"].min()))
            return super().predict(df, stat)

    r = backfill.run(f, lambda stat: ("lgbm", Spy()), ["pts"], refit_months=2, start=date(2022, 10, 1))
    seen_clean = seen[::2]  # each month is predicted twice: clean, then without the injury report
    assert len(seen_clean) == 3 and all(through < first for through, first in seen)
    assert seen_clean[0][0] == seen_clean[1][0] != seen_clean[2][0]  # refit every second month
    bad, r = r["no_report"], r["clean"]
    assert set(r["metrics"]["model_version"]) == {"backfill-walkforward-lgbm-pts"}
    assert not r["drift"].duplicated(["week_start", "feature"]).any()
    assert not r["metrics"].duplicated(["week_start", "stat", "model_version", "metric"]).any()
    d = bad["drift"].set_index("feature")["psi"]
    assert d["tm_out_min"].min() > 1 and d["mu"].equals(r["drift"].set_index("feature")["psi"]["mu"])


def test_thinning_lowers_the_mean_by_a_tenth():
    d = backfill.thin(poisson(np.array([20.0]), 90), 0.9)
    assert d.mean()[0] == pytest.approx(18) and d.var()[0] == pytest.approx(18)


def test_models_without_importances_still_get_watched_features():
    names = drift.watched({"pts": object()})
    assert "pts_ewm4" in names and "report_ok" in names
