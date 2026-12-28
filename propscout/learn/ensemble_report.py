"""Measurements behind docs/decisions/ensemble.md. Reads the database; promotes and writes nothing.

  python -m propscout.learn.ensemble_report gate      the weekly gate's comparison, ensemble included
  python -m propscout.learn.ensemble_report rolling   production LightGBM vs ensemble, rolling monthly splits
  python -m propscout.learn.ensemble_report market    both models vs the no-vig market on settled props
  python -m propscout.learn.ensemble_report cost --variant lgbm|ensemble
                                                      wall time, memory and slate prediction time of a weekly retrain

The live gate covers pts, reb, ast and pra. For fg3m, stl and blk there is no champion, so `gate`
runs the same comparison code against LightGBM with the live champions' feature set and says so.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import threading
import time
import warnings
from datetime import date
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

from .. import config
from ..eval import harness, metrics
from ..models.anchored import week_start
from . import registry, retrain, settled

ALL_STATS = ("pts", "reb", "ast", "pra", "fg3m", "stl", "blk")
STAND_IN = ("lgbm", {"exclude_groups": ["comparables"]})   # every live champion's config, Dec 2026


def _emit(kind: str, **kw) -> None:
    print(json.dumps({"kind": kind, **kw}, default=str), flush=True)


def _load(con) -> tuple[pd.DataFrame, dict]:
    return con.execute("SELECT * FROM features").df(), registry.load_groups(con)


def _champion_config(con, stat: str) -> tuple[str, dict, str]:
    row = con.execute("SELECT version, model_type, config FROM model_registry WHERE stat = ? AND status = 'champion'",
                      [stat]).fetchone()
    if row:
        return row[1], json.loads(row[2] or "{}"), row[0]
    return (*STAND_IN, "none (stand-in config; the live gate does not cover this stat)")


# ------------------------------------------------------------------ gate
def gate(con, stats) -> None:
    feats, groups = _load(con)
    for stat in stats:
        mtype, cfg, version = _champion_config(con, stat)
        res = retrain.compare(feats, stat, mtype, cfg, [*retrain.base_challengers(stat), retrain.ENSEMBLE_CHALLENGER], groups)
        promoted = [r for r in res["challengers"] if r["ci_hi"] < 0]
        best = min(promoted, key=lambda r: r["delta_nll"])["model_type"] if promoted else None
        _emit("gate", stat=stat, champion=version, would_promote=best, **res)


# ------------------------------------------------------------------ rolling
def rolling(con, stats, start: date) -> None:
    feats, groups = _load(con)
    lgbm, ens = registry.build(*_order(STAND_IN, groups)), registry.build(*_order(retrain.ENSEMBLE_CHALLENGER, groups))
    for stat in stats:
        res = harness.run(feats, [lgbm, ens], [stat], start=start, reference=lgbm.name)
        s = res.summary[(res.summary.population == "rotation") & (res.summary.model == ens.name)].set_index("metric")
        out = {}
        for m in ("nll", "crps"):
            a, b = s.loc[f"delta_{m}"], s.loc[f"delta_{m}_by_player"]
            out[m] = {"delta": a.value, "ci_lo": min(a.ci_lo, b.ci_lo), "ci_hi": max(a.ci_hi, b.ci_hi)}
        rows = res.rows[res.rows["rotation"] & (res.rows["model"] == lgbm.name)]
        _emit("rolling", stat=stat, start=start, end=rows["game_date"].max(), n=len(rows),
              months=int(pd.to_datetime(rows["game_date"]).dt.to_period("M").nunique()), **out)


def _order(spec: tuple[str, dict], groups: dict) -> tuple:
    return spec[0], groups, spec[1]


# ------------------------------------------------------------------ market
def walk_forward(feats: pd.DataFrame, props: pd.DataFrame, make: dict, stat: str) -> pd.DataFrame:
    """P(over) for each settled prop from models fit only on games before that prop's week."""
    props = props[props["stat"] == stat].copy()
    props["week"] = week_start(props["game_date"])
    dates = pd.to_datetime(feats["game_date"])
    parts = []
    for wk, g in props.groupby("week"):
        train = feats[(dates < wk) & feats[stat].notna()]
        cols = {}
        for name, build in make.items():
            m = build()
            m.fit(train, stat)
            cols[name] = m.predict(g, stat).p_over(g["line"].to_numpy())
        parts.append(g.assign(trained_through=train["game_date"].max(), **cols))
    return pd.concat(parts, ignore_index=True)


def pick_time_props(con, groups: dict) -> pd.DataFrame:
    """Settled props joined to the feature values the agent saved when it priced them."""
    feats = sorted({c for cols in groups.values() for c in cols})
    d = settled.build(con)
    d = d.drop(columns=[c for c in feats if c in d])  # settled fills gaps in some; use the saved values
    key = ["run_id", "game_id", "player_id", "stat", "book"]
    parts = []
    for rid in d["run_id"].unique():
        p = pd.read_parquet(config.DATA_DIR / "agent" / rid / "predictions.parquet")
        parts.append(p.assign(run_id=rid)[key + [c for c in feats if c in p]].drop_duplicates(key))
    out = d.merge(pd.concat(parts, ignore_index=True), on=key, how="left", validate="one_to_one")
    assert len(out) == len(d)
    return out


def _delta(d: np.ndarray, df: pd.DataFrame) -> dict:
    m, lo_d, hi_d = harness.bootstrap_mean(d, df["game_date"].to_numpy())
    _, lo_p, hi_p = harness.bootstrap_mean(d, df["player_id"].to_numpy())
    return {"delta": m, "ci_lo": min(lo_d, lo_p), "ci_hi": max(hi_d, hi_p)}


def market(con, stats) -> None:
    feats, groups = _load(con)
    props = pick_time_props(con, groups)
    make = {"p_lgbm": lambda: registry.build(*_order(STAND_IN, groups)),
            "p_ens": lambda: registry.build(*_order(retrain.ENSEMBLE_CHALLENGER, groups))}
    done = []
    for stat in [s for s in stats if s in settled.STATS]:
        done.append(walk_forward(feats, props, make, stat))
        _market_row(stat, done[-1])
    _market_row("all", pd.concat(done, ignore_index=True))


def _market_row(name: str, r: pd.DataFrame) -> None:
    ll = {k: metrics.binary_logloss(r[c], r["went_over"])
          for k, c in (("lgbm", "p_lgbm"), ("ensemble", "p_ens"), ("market", "p_over_fair"))}
    _emit("market", stat=name, n=len(r), games=int(r["game_id"].nunique()), first=r["game_date"].min(),
          last=r["game_date"].max(), weeks=int(r["week"].nunique()),
          leak_free=bool((pd.to_datetime(r["trained_through"]) < r["week"]).all()),
          logloss={k: float(v.mean()) for k, v in ll.items()},
          lgbm_vs_market=_delta(ll["lgbm"] - ll["market"], r),
          ensemble_vs_market=_delta(ll["ensemble"] - ll["market"], r),
          ensemble_vs_lgbm=_delta(ll["ensemble"] - ll["lgbm"], r))


# ------------------------------------------------------------------ cost
class PeakRSS:
    """Highest resident memory of this process while the block runs, sampled every 0.1 s (Linux)."""

    @staticmethod
    def now_mb() -> float:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024
        return float("nan")

    def __enter__(self):
        self.peak, self._stop = self.now_mb(), threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def _run(self):
        while not self._stop.wait(0.1):
            self.peak = max(self.peak, self.now_mb())

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


def cost(con, stats, variant: str, build: bool) -> None:
    """The model fits of one weekly retrain, in one process like the real job: score the champion's
    config and every challenger on the holdout, refit the winner on all rows, fit the explainer GLM.
    `ensemble` adds the ensemble challenger and assumes it wins (the final refit is the ensemble)."""
    from importlib.metadata import version
    _emit("setup", variant=variant, cpus=os.cpu_count(), lightgbm=version("lightgbm"),
          torch=version("torch") if registry.torch_available() and variant == "ensemble" else None)
    t0 = time.perf_counter()
    with PeakRSS() as mem:
        if build:
            from ..features.pipeline import build_features
            feats, groups = build_features(con)
        else:
            feats, groups = _load(con)
    _emit("features", built=build, rows=len(feats), seconds=time.perf_counter() - t0, peak_rss_mb=mem.peak)
    extra = [retrain.ENSEMBLE_CHALLENGER] if variant == "ensemble" else []
    slate = _slate(feats)
    total, fits, preds = 0.0, {}, {}
    for stat in stats:
        mtype, cfg, _ = _champion_config(con, stat)
        final = retrain.ENSEMBLE_CHALLENGER if extra else (mtype, cfg)
        t = time.perf_counter()
        with PeakRSS() as mem:
            retrain.compare(feats, stat, mtype, cfg, [*retrain.base_challengers(stat), *extra], groups)
            t_gate = time.perf_counter() - t
            train = feats[feats[stat].notna()]
            model, glm = registry.build(*_order(final, groups)), registry.build("glm", groups)
            model.fit(train, stat)
            t_final = time.perf_counter() - t - t_gate
            glm.fit(train, stat)
        fits[stat] = time.perf_counter() - t
        total += fits[stat]
        preds[stat] = _predict_time(model, slate, stat)
        _emit("retrain", variant=variant, stat=stat, seconds=fits[stat], gate_seconds=t_gate,
              final_fit_seconds=t_final, peak_rss_mb=mem.peak, **preds[stat])
    _emit("total", variant=variant, stats=len(stats), retrain_seconds=total, slate_rows=len(slate),
          slate_date=slate["game_date"].max(), slate_games=int(slate["game_id"].nunique()),
          slate_load_predict_seconds=sum(p["load_s"] + p["predict_s"] for p in preds.values()),
          process_peak_rss_mb=_max_rss_mb())


def _slate(feats: pd.DataFrame) -> pd.DataFrame:
    """The busiest night of the newest 14 days in the table."""
    d = pd.to_datetime(feats["game_date"])
    recent = feats[d > d.max() - pd.Timedelta(days=14)]
    return recent[recent["game_date"] == recent.groupby("game_date")["game_id"].nunique().idxmax()]


def _predict_time(model, slate: pd.DataFrame, stat: str) -> dict:
    """What a pick run does with a champion: load the saved file, predict the slate. Median of 5."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "m.joblib"
        joblib.dump(model, path)
        load, pred = [], []
        for _ in range(5):
            t = time.perf_counter()
            m = joblib.load(path)
            load.append(time.perf_counter() - t)
            t = time.perf_counter()
            m.predict(slate, stat)
            pred.append(time.perf_counter() - t)
        return {"load_s": float(np.median(load)), "predict_s": float(np.median(pred)),
                "file_mb": path.stat().st_size / 1e6}


def _max_rss_mb() -> float:
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="propscout.learn.ensemble_report")
    p.add_argument("what", choices=["gate", "rolling", "market", "cost"])
    p.add_argument("--stats", nargs="+", default=list(ALL_STATS))
    p.add_argument("--start", default="2025-10-01", help="rolling: first test month")
    p.add_argument("--variant", choices=["lgbm", "ensemble"], default="lgbm", help="cost")
    p.add_argument("--build-features", action="store_true", help="cost: rebuild the features first, like the weekly job")
    args = p.parse_args(argv)
    warnings.filterwarnings("ignore")
    con = duckdb.connect(str(config.DB_PATH), read_only=True)
    con.execute("SET TimeZone = 'UTC'")
    {"gate": lambda: gate(con, args.stats), "rolling": lambda: rolling(con, args.stats, date.fromisoformat(args.start)),
     "market": lambda: market(con, args.stats),
     "cost": lambda: cost(con, args.stats, args.variant, args.build_features)}[args.what]()


if __name__ == "__main__":
    main()
