"""Phase 4 models: GLM regression, LightGBM distribution model, refit cadence, ablation table."""
from datetime import date

import duckdb
import numpy as np
import pandas as pd
import pytest

from propscout import db
from propscout.eval import ablation, harness, metrics
from propscout.eval import dist as D
from propscout.models.lgbm import LGBMDistribution
from propscout.models.regression import CountRegression


def synth(n=6000, seed=0):
    """Rows where reb ~ NB with log-mean linear in a 'form' column and an 'opponent' column."""
    rng = np.random.default_rng(seed)
    form = rng.gamma(4, 1.5, n)
    opp = rng.normal(0, 1, n)
    mu = np.exp(np.log(form + 0.5) * 0.9 + 0.15 * opp)
    alpha = 0.1
    y = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mu))
    return pd.DataFrame({
        "game_date": pd.date_range("2022-10-01", periods=n, freq="h"), "game_id": [f"g{i}" for i in range(n)],
        "player_id": rng.integers(0, 300, n), "reb": y, "reb_ewm12": form, "opp_allowed_reb100_ewm": opp,
        "reb_std15": np.sqrt(mu + alpha * mu ** 2), "reb_l15": mu, "games_szn": 15, "min_ewm4": 30.0,
        "tag_rebounding": rng.integers(-1, 4, n), "noise": rng.normal(size=n),
    })


def test_glm_recovers_effects_and_dispersion():
    df = synth()
    g = CountRegression(player_dispersion=False)
    g.fit(df.iloc[:5000], "reb")
    coef = g.coefficients().set_index("term")
    assert coef.loc["opp_allowed_reb100_ewm", "beta"] > 0.1           # true +0.15 per sd
    assert coef.loc["reb_ewm12", "beta"] > 0.3
    assert 0.05 < g.alpha_ < 0.2                                      # true alpha 0.1
    d = g.predict(df.iloc[5000:], "reb")
    assert np.allclose(d.pmf.sum(axis=1), 1)
    pit = metrics.randomized_pit(d, df.iloc[5000:]["reb"], np.random.default_rng(0))
    assert metrics.pit_ks(pit) < 0.06


def test_glm_learns_preprocessing_on_train_only():
    df = synth()
    g = CountRegression()
    train = df.iloc[:3000]
    g.fit(train, "reb")
    shifted = df.iloc[3000:].assign(opp_allowed_reb100_ewm=lambda x: x.opp_allowed_reb100_ewm + 100)
    g.predict(shifted, "reb")  # must not refit scaling on test rows
    assert abs(g.means_["opp_allowed_reb100_ewm"]) < 0.2


def test_lgbm_fits_proper_distribution_and_drops_groups():
    df = synth(4000)
    groups = {"form": ["reb_ewm12"], "opponent": ["opp_allowed_reb100_ewm"], "roles": ["tag_rebounding"],
              "junk": ["noise"]}
    m = LGBMDistribution(groups)
    m.fit(df.iloc[:3500], "reb")
    d = m.predict(df.iloc[3500:], "reb")
    assert np.allclose(d.pmf.sum(axis=1), 1) and (d.var() >= d.mean() * 0.99).all()
    no_opp = LGBMDistribution(groups, exclude_groups=("opponent",))
    no_opp.fit(df.iloc[:3500], "reb")
    assert "opp_allowed_reb100_ewm" not in no_opp.features_ and no_opp.name.endswith("-no_opponent")


def test_lgbm_half_normal_shape_keeps_the_mean_and_makes_low_games_likelier():
    df = synth(4000)
    groups = {"form": ["reb_ewm12"], "opponent": ["opp_allowed_reb100_ewm"], "roles": ["tag_rebounding"]}
    nb, half = LGBMDistribution(groups), LGBMDistribution(groups, shape="half_normal")
    for m in (nb, half):
        m.fit(df.iloc[:3500], "reb")
    a, b = nb.predict(df.iloc[3500:], "reb"), half.predict(df.iloc[3500:], "reb")
    assert np.allclose(b.pmf.sum(axis=1), 1) and abs((a.mean() - b.mean()).mean()) < 0.1
    assert b.pmf[:, 0].mean() > a.pmf[:, 0].mean() and half.name.endswith("-half_normal")
    del nb.shape                                     # a champion pickled before the option existed
    assert np.array_equal(nb.predict(df.iloc[3500:], "reb").pmf, a.pmf)


def test_refit_cadence_still_trains_strictly_before():
    from test_eval import Spy, _feats
    spy = Spy()
    spy.refit_months = 2
    calls = []
    orig = spy.fit
    spy.fit = lambda train, stat: (calls.append(pd.Timestamp(train["game_date"].max())), orig(train, stat))
    harness.run(_feats(n_days=150), [spy], ["pts"], start=date(2022, 10, 1))
    assert len(calls) == 2  # Oct and Dec fits; Nov and Jan reuse them
    assert all(tr < te for tr, te in spy.seen)


def test_pit_coverage_is_80_percent_for_calibrated_small_counts():
    rng = np.random.default_rng(1)
    d = D.poisson(np.full(30000, 0.6), 15)
    y = rng.poisson(0.6, 30000)
    pit = metrics.randomized_pit(d, y, rng)
    assert abs(((pit >= 0.1) & (pit <= 0.9)).mean() - 0.8) < 0.01
    assert metrics.interval_coverage(d, y) > 0.85  # the integer interval over-covers


def test_ablation_table_verdicts():
    summ = pd.DataFrame([
        {"model": "m-no_form", "stat": "pts", "population": "rotation", "metric": "delta_nll", "value": 0.02,
         "ci_lo": 0.01, "ci_hi": 0.03, "n": 10},
        {"model": "m-no_form", "stat": "pts", "population": "rotation", "metric": "delta_nll_by_player",
         "value": 0.02, "ci_lo": 0.005, "ci_hi": 0.035, "n": 10},
        {"model": "m-no_pace", "stat": "pts", "population": "rotation", "metric": "delta_nll", "value": 0.001,
         "ci_lo": 0.0005, "ci_hi": 0.002, "n": 10},
        {"model": "m-no_pace", "stat": "pts", "population": "rotation", "metric": "delta_nll_by_player",
         "value": 0.001, "ci_lo": -0.001, "ci_hi": 0.003, "n": 10},
    ])
    t = ablation.table(harness.RunResult("r", pd.DataFrame(), summ, pd.DataFrame())).set_index("removed")
    assert t.loc["form", "verdict"] == "helps"
    assert t.loc["pace", "verdict"] == "no clear effect"  # the player-clustered CI crosses zero


def test_connect_retry_gives_up_after_deadline(monkeypatch, tmp_path):
    calls = []

    def locked(path):
        calls.append(path)
        raise duckdb.IOException("locked")

    monkeypatch.setattr(db.duckdb, "connect", locked)
    monkeypatch.setattr("time.sleep", lambda s: None)
    with pytest.raises(duckdb.IOException):
        db.connect(tmp_path / "x.duckdb", retry_seconds=0)
    assert len(calls) == 1


def test_glm_drops_columns_missing_in_training_window():
    df = synth(3000).assign(comp_opp_reb_r36=np.nan)
    g = CountRegression()
    g.fit(df.iloc[:2500], "reb")
    assert "comp_opp_reb_r36" not in g.cols_
    later = df.iloc[2500:].assign(comp_opp_reb_r36=0.5)  # appears later: ignored by this fit
    assert np.isfinite(g.predict(later, "reb").mean()).all()
