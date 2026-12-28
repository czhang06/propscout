"""The ensemble as an optional weekly challenger: off by default, harmless without PyTorch,
and saved ensembles reload exactly. Tests using `needs_torch` run in CI's PyTorch job."""
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

from propscout import config
from propscout.eval import dist as D
from propscout.learn import ensemble_report, registry, retrain

registry_build = registry.build                 # the real one; the `reg` fixture replaces it

GROUPS = {"form": ["pts_ewm12", "pts_l15"], "comparables": ["comp"], "noise": ["noise"]}
FLAG = "PROPSCOUT_ENSEMBLE_CHALLENGER"
ENS = registry.ENSEMBLE


@pytest.fixture
def needs_torch():
    pytest.importorskip("torch")


class ConstModel:
    def __init__(self, mu):
        self.mu = mu

    def fit(self, train, stat):
        pass

    def predict(self, df, stat):
        return D.poisson(np.full(len(df), self.mu), D.STAT_MAX[stat])


def feats(n=4000):
    rng = np.random.default_rng(0)
    form = rng.gamma(20, 1.0, n)
    return pd.DataFrame({
        "game_date": pd.date_range("2025-10-20", periods=n, freq="h"), "game_id": [f"g{i}" for i in range(n)],
        "player_id": rng.integers(0, 50, n), "pts": rng.poisson(form), "pts_ewm12": form, "pts_l15": form,
        "comp": rng.normal(size=n), "noise": rng.normal(size=n), "min_ewm4": 30.0, "games_szn": 10, "is_warmup": 0})


@pytest.fixture
def reg(monkeypatch, tmp_path, con):
    """Registry in a temp folder whose models are constants; `means` sets each type's prediction."""
    means = {"lgbm": 20.0, "glm": 14.0, ENS: 14.0}
    built = []

    def build(mtype, groups, cfg=None):
        built.append(mtype)
        if mtype in registry.NEEDS_TORCH and not registry.torch_available():
            raise RuntimeError("needs PyTorch")
        return ConstModel(means[mtype])

    monkeypatch.setattr(registry, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(registry, "load_groups", lambda con: {})
    monkeypatch.setattr(registry, "build", build)
    return means, built


def champion(con, df, mtype="lgbm", cfg=None):
    v = registry.train_and_register(con, df, "pts", mtype, cfg or {"exclude_groups": ["comparables"]})
    registry.set_champion(con, v, "init")
    return v


class BlockTorch:
    @staticmethod
    def find_spec(name, path=None, target=None):
        if name == "torch":
            raise ModuleNotFoundError("No module named 'torch'")


def no_torch(monkeypatch):
    """`import torch` fails as it does in the published image (a None in sys.modules upsets scipy)."""
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(sys, "meta_path", [BlockTorch, *sys.meta_path])


# ------------------------------------------------------------------ flag off = the old gate
def test_flag_is_off_by_default_and_needs_an_explicit_yes(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    assert not config.ensemble_challenger()
    for v, want in (("", False), ("0", False), ("false", False), ("1", True), ("True", True), ("on", True)):
        monkeypatch.setenv(FLAG, v)
        assert config.ensemble_challenger() is want


def test_flag_off_leaves_the_gate_as_it_was(monkeypatch, con, reg):
    monkeypatch.delenv(FLAG, raising=False)
    monkeypatch.setattr(registry, "torch_available", lambda: pytest.fail("PyTorch must not even be looked for"))
    assert retrain.weekly_challengers("reb") is retrain.CHALLENGERS and retrain.weekly_challengers("ast") is retrain.CHALLENGERS
    assert retrain.weekly_challengers("pts") == retrain.weekly_challengers("pra") == [*retrain.CHALLENGERS, retrain.SHAPE_CHALLENGER]
    assert registry_build("lgbm", GROUPS, retrain.SHAPE_CHALLENGER[1]).shape == "half_normal"
    assert registry_build("lgbm", GROUPS, retrain.CHALLENGERS[0][1]).shape == "negbin"
    assert [m for m, _ in retrain.CHALLENGERS] == ["lgbm", "lgbm", "glm"]
    df = feats()
    v = champion(con, df)
    reg[1].clear()
    out = retrain.challenge(con, df, "pts")
    # champion, comparables-in LightGBM, GLM, the other shape on the holdout; then the refresh and the explainer
    assert reg[1] == ["lgbm", "lgbm", "glm", "lgbm", "lgbm", "glm"]
    assert out["decision"] == "refreshed" and out["champion"] == v
    assert list(out) == ["stat", "decision", "version", "holdout_start", "n_test", "champion", "champion_nll",
                         "challengers"]


# ------------------------------------------------------------------ flag on
def test_flag_on_adds_the_ensemble_and_the_gate_can_promote_it(monkeypatch, con, reg):
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setattr(registry, "torch_available", lambda: True)
    means, _ = reg
    df = feats()
    champion(con, df)
    out = retrain.challenge(con, df, "pts")
    assert out["decision"] == "refreshed" and [c["model_type"] for c in out["challengers"]] == ["lgbm", "glm", "lgbm", ENS]
    means["lgbm"], means[ENS] = 14.0, 20.0
    out = retrain.challenge(con, df, "pts")
    assert out["decision"] == "promoted" and f"-{ENS}-" in out["version"]


def test_flag_on_without_torch_warns_and_runs_the_normal_check(monkeypatch, con, reg, caplog):
    monkeypatch.setenv(FLAG, "1")
    no_torch(monkeypatch)
    df = feats()
    champion(con, df)
    out = retrain.challenge(con, df, "pts")
    assert out["decision"] == "refreshed" and ENS not in [c["model_type"] for c in out["challengers"]]
    assert "PyTorch isn't installed" in caplog.text


def test_a_failing_ensemble_fit_does_not_stop_the_weekly_job(monkeypatch, con, reg):
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setattr(registry, "torch_available", lambda: True)
    real = registry.build

    def build(mtype, groups, cfg=None):
        if mtype == ENS:
            raise MemoryError("boom")
        return real(mtype, groups, cfg)

    monkeypatch.setattr(registry, "build", build)
    df = feats()
    champion(con, df)
    out = retrain.challenge(con, df, "pts")
    assert out["decision"] == "refreshed" and out["failed"][0]["model_type"] == ENS


# ------------------------------------------------------------------ an ensemble champion, then no PyTorch
def test_ensemble_champion_without_torch_falls_back_to_lightgbm(monkeypatch, con, reg, caplog):
    monkeypatch.setattr(registry, "torch_available", lambda: True)
    df = feats()
    old = champion(con, df)
    ens = champion(con, df, ENS)
    assert registry.champion(con, "pts")[0] == ens
    monkeypatch.setattr(registry, "torch_available", lambda: False)
    assert registry.champion(con, "pts")[0] == old              # pick runs keep going on LightGBM
    out = retrain.challenge(con, df, "pts")                     # and the weekly job moves back to it
    assert "-lgbm-" in out["version"]
    reason = con.execute("SELECT detail FROM changelog ORDER BY ts DESC LIMIT 1").fetchone()[0]
    assert "back to LightGBM" in reason
    assert registry.champion(con, "pts")[0] == out["version"]


def test_ensemble_champion_without_torch_or_lightgbm_says_why(monkeypatch, con, reg):
    monkeypatch.setattr(registry, "torch_available", lambda: True)
    champion(con, feats(), ENS)
    monkeypatch.setattr(registry, "torch_available", lambda: False)
    with pytest.raises(RuntimeError, match="needs PyTorch"):
        registry.champion(con, "pts")


def test_build_without_torch_says_how_to_get_it(monkeypatch):
    no_torch(monkeypatch)
    with pytest.raises(RuntimeError, match="WITH_TORCH=1"):
        registry.build(ENS, GROUPS, {})


# ------------------------------------------------------------------ report helpers
def test_the_report_gate_compares_the_same_candidates_as_the_weekly_check(monkeypatch):
    seen = {}
    monkeypatch.setattr(ensemble_report, "_load", lambda con: (None, GROUPS))
    monkeypatch.setattr(ensemble_report, "_champion_config", lambda con, stat: ("lgbm", {}, "v1"))
    monkeypatch.setattr(ensemble_report, "_emit", lambda *a, **k: None)
    monkeypatch.setattr(retrain, "compare", lambda feats, stat, mt, cfg, challengers, groups:
                        seen.update({stat: challengers}) or {"challengers": []})
    ensemble_report.gate(None, ["pts", "reb"])
    assert seen == {s: [*retrain.base_challengers(s), retrain.ENSEMBLE_CHALLENGER] for s in ("pts", "reb")}
    assert retrain.SHAPE_CHALLENGER in seen["pts"] and retrain.SHAPE_CHALLENGER not in seen["reb"]


def test_walk_forward_only_trains_on_earlier_weeks():
    df = feats()
    props = df[df["game_date"] >= "2026-02-01"].iloc[::20].assign(stat="pts", line=20.5)
    seen = []

    class Spy(ConstModel):
        def fit(self, train, stat):
            seen.append(train["game_date"].max())

    r = ensemble_report.walk_forward(df, props, {"p": lambda: Spy(20.0)}, "pts")
    assert len(r) == len(props) and len(seen) == r["week"].nunique() > 1
    assert (r["trained_through"] < r["week"]).all() and (r["game_date"] >= r["week"]).all()


# ------------------------------------------------------------------ the real models
def test_real_ensemble_goes_through_the_gate_and_reloads_exactly(needs_torch, monkeypatch, tmp_path, con):
    from propscout.models.torch_mlp import TorchMLP
    monkeypatch.setattr(TorchMLP.__init__, "__defaults__",
                        tuple(3 if d == 40 else d for d in TorchMLP.__init__.__defaults__))  # 3 epochs, for speed
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setattr(registry, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(registry, "load_groups", lambda con: GROUPS)
    df = feats()
    champion(con, df)
    res = retrain.compare(df, "pts", "lgbm", {"exclude_groups": ["comparables"]}, [retrain.ENSEMBLE_CHALLENGER], GROUPS)
    assert "failed" not in res and res["challengers"][0]["model_type"] == ENS and res["challengers"][0]["n"] > 0

    model = registry.build(ENS, GROUPS, {"exclude_groups": ["comparables"]})
    model.fit(df, "pts")
    assert model.members[1].features_ == ["pts_ewm12", "pts_l15", "noise"]   # same exclusions as LightGBM
    joblib.dump(model, tmp_path / "m.joblib")
    again = joblib.load(tmp_path / "m.joblib")
    np.testing.assert_array_equal(model.predict(df, "pts").pmf, again.predict(df, "pts").pmf)

    v = champion(con, df, ENS)                                       # and through the registry
    version, loaded = registry.champion(con, "pts")
    assert version == v
    np.testing.assert_array_equal(model.predict(df, "pts").pmf, loaded.predict(df, "pts").pmf)
