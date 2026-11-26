from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from propscout import db
from propscout.eval import dist as D
from propscout.eval import harness, market, metrics
from propscout.models import baselines


# ------------------------------------------------------------------ distributions
def test_poisson_p_over_matches_scipy():
    d = D.poisson(np.array([4.2, 10.0]), 40)
    assert np.allclose(d.p_over(np.array([3.5, 10.5])), [stats.poisson.sf(3, 4.2), stats.poisson.sf(10, 10.0)])
    assert np.allclose(d.mean(), [4.2, 10.0], atol=1e-6)


def test_normal_and_negbin_are_proper_and_tail_folded():
    for d in (D.normal(np.array([25.0, 2.0, 85.0]), np.array([7.0, 3.0, 10.0]), 90),
              D.negbin(np.array([5.0, 0.4]), np.array([9.0, 0.3]), 40)):
        assert np.allclose(d.pmf.sum(axis=1), 1.0)
        assert (d.pmf >= 0).all()
    d = D.normal(np.array([85.0]), np.array([10.0]), 90)
    assert d.pmf[0, -1] > 0.25  # upper tail lands in the last bin, not lost


def test_whole_number_line_excludes_push():
    d = D.Dist(np.array([[0.25, 0.5, 0.25]]))
    assert np.isclose(d.p_over(np.array([1.0])), 0.5)  # 0.25 over / (1 - 0.5 push)
    assert np.isclose(d.p_over(np.array([0.5])), 0.75)


def test_scores():
    point = D.Dist(np.eye(5)[[2]])
    assert metrics.crps(point, [2])[0] == 0 and metrics.nll(point, [2])[0] == 0
    assert metrics.crps(point, [4])[0] == 2  # off by two bins
    p = np.array([0.9, 0.1])
    assert np.isclose(metrics.brier(p, [1, 0]).mean(), 0.01)
    rng = np.random.default_rng(0)
    pit = metrics.randomized_pit(D.poisson(np.full(20000, 3.0), 30), rng.poisson(3.0, 20000), rng)
    assert metrics.pit_ks(pit) < 0.02  # calibrated forecasts give uniform PIT


# ------------------------------------------------------------------ market
def test_devig():
    po, pu = market.american_to_prob([-112]), market.american_to_prob([-118])
    assert np.isclose(po + pu, 1.0696, atol=1e-3)
    fair = market.devig(po, pu)
    assert np.isclose(fair + market.devig(pu, po), 1.0)
    pw = market.devig(po, pu, "power")
    assert np.isclose(pw + market.devig(pu, po, "power"), 1.0, atol=1e-6)
    assert np.isclose(market.american_to_decimal([150, -200]), [2.5, 1.5]).all()


def test_lined_rows_match_game_player_and_outcome(con):
    con.execute("INSERT INTO games VALUES ('0022600001','2026-27','2026-11-27','2026-11-28 00:00:00','NYK','MIA',3, now()::TIMESTAMP)")
    con.execute("""INSERT INTO player_games (game_id, player_id, game_date, player_name, player_key, pts, reb, ast, stl, blk, fg3m)
                   VALUES ('0022600001', 7, '2026-11-27', 'Jalen Brunson', 'jalenbrunson', 31, 3, 7, 1, 0, 4)""")
    row = dict(source="s", book="fanduel", event_id="e", start_utc=datetime(2026, 11, 28, 0, 0), home_team="h",
               away_team="a", home_abbr="NY", away_abbr="MIA", source_player_id="p", player_name="Jalen Brunson",
               player_key="jalenbrunson", market="player_points", line=28.5, is_main_line=True,
               over_american=-106, under_american=-125, over_decimal=1.9, under_decimal=1.8,
               price_updated_at=datetime(2026, 11, 27, 22), seen_at=datetime(2026, 11, 27, 23, 50), run_label="close")
    db.upsert(con, "prop_lines", pd.DataFrame([row]))
    df = market.lined_rows(con, "close")
    assert len(df) == 1
    r = df.iloc[0]
    assert (r.game_id, r.player_id, r.stat, r.actual, r.went_over) == ("0022600001", 7, "pts", 31, 1.0)
    assert 0.47 < r.p_over_fair < 0.49


# ------------------------------------------------------------------ harness
def _feats(n_days=120, players=4):
    rng = np.random.default_rng(0)
    rows = []
    for p in range(players):
        for i, d in enumerate(pd.date_range("2022-09-01", periods=n_days, freq="D")):
            m = 10 + 3 * p
            rows.append({"game_id": f"g{i}", "player_id": p, "game_date": d, "is_warmup": 0, "season": "2022-23",
                         "pts": rng.poisson(m), "pts_ewm12": m, "pts_l5": m, "pts_szn": m, "pts_l15": m,
                         "pts_std15": np.sqrt(m), "min_ewm4": 30.0, "games_szn": i})
    return pd.DataFrame(rows)


class Spy(baselines.RecentAverage):
    name = "spy"

    def __init__(self):
        self.seen = []

    def fit(self, train, stat):
        self.last_train_max = pd.Timestamp(train["game_date"].max())
        super().fit(train, stat)

    def predict(self, df, stat):
        self.seen.append((self.last_train_max, pd.Timestamp(df["game_date"].min())))
        return super().predict(df, stat)


def test_harness_trains_strictly_before_each_test_month():
    spy = Spy()
    res = harness.run(_feats(), [spy], ["pts"], start=date(2022, 10, 1))
    assert len(spy.seen) == 3  # Oct, Nov, Dec
    assert all(tr < te for tr, te in spy.seen)
    assert res.rows["game_date"].min() >= pd.Timestamp("2022-10-01")


def test_monthly_splits_are_ordered_and_disjoint():
    s = harness.monthly_splits(pd.Series(pd.date_range("2022-10-15", "2023-01-10")), start=date(2022, 10, 1))
    assert s[0][0] == pd.Timestamp("2022-10-01") and len(s) == 4
    assert all(a < b for a, b in s) and all(s[i][1] <= s[i + 1][0] for i in range(len(s) - 1))


def test_bootstrap_ci_covers_mean_and_resamples_groups():
    v = np.r_[np.zeros(100), np.ones(100)]
    g = np.r_[np.zeros(100), np.ones(100)]       # two groups: CI must be wide
    mean, lo, hi = harness.bootstrap_mean(v, g, n_boot=500)
    assert mean == 0.5 and lo <= 0.0 + 1e-9 and hi >= 1.0 - 1e-9
    g2 = np.arange(200)                          # many groups: CI tight
    _, lo2, hi2 = harness.bootstrap_mean(v, g2, n_boot=500)
    assert hi2 - lo2 < 0.2
