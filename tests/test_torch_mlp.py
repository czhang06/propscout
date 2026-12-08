"""Experimental PyTorch MLP: valid distributions, train-only preprocessing, determinism, harness run."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from propscout.eval import harness  # noqa: E402
from propscout.models.torch_mlp import Preprocessor, TorchMLP  # noqa: E402

GROUPS = {"form": ["reb_ewm12", "reb_l15"], "opponent": ["opp_allowed_reb100_ewm"], "roles": ["tag_rebounding"],
          "noise": ["noise"]}


def synth(n=4000, seed=0):
    """reb ~ NB with log-mean driven by form and opponent; one game per player-hour over ~5 months."""
    rng = np.random.default_rng(seed)
    form = rng.gamma(4, 1.5, n)
    opp = rng.normal(0, 1, n)
    mu = np.exp(np.log(form + 0.5) * 0.9 + 0.15 * opp)
    alpha = 0.1
    y = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mu))
    return pd.DataFrame({
        "game_date": pd.date_range("2022-10-01", periods=n, freq="55min"), "game_id": [f"g{i}" for i in range(n)],
        "player_id": rng.integers(0, 300, n), "reb": y, "reb_ewm12": form, "reb_l5": form, "reb_szn": form, "reb_l15": mu,
        "opp_allowed_reb100_ewm": opp, "tag_rebounding": rng.integers(-1, 4, n), "noise": rng.normal(size=n),
        "games_szn": 15, "min_ewm4": 30.0, "is_warmup": 0,
    })


def small(**kw):
    return TorchMLP(GROUPS, hidden=(32, 16), max_epochs=8, patience=2, batch_size=256, threads=1, **kw)


def test_valid_distribution_and_interval_order():
    df = synth()
    m = small()
    m.fit(df.iloc[:3000], "reb")
    d = m.predict(df.iloc[3000:], "reb")
    assert d.pmf.shape == (1000, 40)
    assert np.allclose(d.pmf.sum(axis=1), 1.0) and (d.pmf >= 0).all()
    lo, med, hi = d.quantile(0.1), d.quantile(0.5), d.quantile(0.9)
    assert (lo <= med).all() and (med <= hi).all()
    # It learns something: predicted means track the true signal.
    assert np.corrcoef(d.mean(), df["reb_l15"].iloc[3000:])[0, 1] > 0.8


def test_preprocessor_uses_training_rows_only():
    df = synth()
    train, test = df.iloc[:3000], df.iloc[3000:].copy()
    pre = Preprocessor().fit(train, list(GROUPS["form"]) + ["noise", "tag_rebounding"])
    stats = (pre.medians_.copy(), pre.means_.copy(), pre.sds_.copy())
    test[["reb_ewm12", "reb_l15", "noise"]] = 1e6          # absurd future values
    Z = pre.transform(test)
    for before, after in zip(stats, (pre.medians_, pre.means_, pre.sds_)):
        pd.testing.assert_series_equal(before, after)
    assert np.abs(Z[:, :3]).max() <= 6.0                     # clipped, not re-scaled to the new data
    # The fit statistics are exactly those of the training rows.
    assert pre.means_["noise"] == pytest.approx(train["noise"].mean())


def test_poisoned_future_does_not_change_earlier_predictions():
    """Run the harness on clean data and on data with garbage in the last month: every
    month scored before the poisoned one must get identical predictions."""
    df = synth()
    bad = df.copy()
    last = pd.to_datetime(bad["game_date"]) >= pd.Timestamp("2023-02-01")
    bad.loc[last, ["reb", "reb_ewm12", "noise"]] = [99, 1e5, 1e5]
    kw = dict(stats=["reb"], start=date(2022, 12, 1), end=date(2023, 2, 1))
    a = harness.run(df, [small()], **kw).rows
    b = harness.run(bad, [small()], **kw).rows
    pd.testing.assert_series_equal(a["mean"], b["mean"])


def test_same_seed_same_predictions():
    df = synth()
    preds = []
    for _ in range(2):
        m = small()
        m.fit(df.iloc[:3000], "reb")
        preds.append(m.predict_mean(df.iloc[3000:]))
    np.testing.assert_array_equal(preds[0], preds[1])


def test_harness_end_to_end_with_lgbm_reference():
    from propscout.models.lgbm import LGBMDistribution
    df = synth()
    lg = LGBMDistribution(GROUPS)
    res = harness.run(df, [lg, small()], ["reb"], start=date(2022, 12, 1), reference=lg.name)
    s = res.summary
    mlp = s[(s.model == "mlp_nb") & (s.population == "all")].set_index("metric")
    assert {"nll", "crps", "coverage80", "delta_nll", "delta_nll_by_player"} <= set(mlp.index)
    assert 0.6 < mlp.loc["coverage80", "value"] < 0.95
    assert ("mlp_nb", "reb") in res.fit_seconds


def test_pmf_average_is_a_valid_mixture():
    from propscout.models.ensemble import PmfAverage
    from propscout.models.lgbm import LGBMDistribution
    df = synth()
    a, b = LGBMDistribution(GROUPS), small()
    ens = PmfAverage([a, b])
    ens.fit(df.iloc[:3000], "reb")
    test = df.iloc[3000:]
    d = ens.predict(test, "reb")
    assert np.allclose(d.pmf.sum(axis=1), 1.0)
    np.testing.assert_allclose(d.pmf, (a.predict(test, "reb").pmf + b.predict(test, "reb").pmf) / 2)
    assert ens.name == "avg(lgbm_nb+mlp_nb)" and ens.refit_months == 3
