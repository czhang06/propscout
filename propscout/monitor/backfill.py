"""History for the monitor: the production config, walk-forward over past seasons.

The harness's saved results are totals over all dates, so they can't be regrouped by week; this
refits the same way (harness splits, mask and synthetic line) and keeps weekly scores. Each fit
sees only rows before the first month it is used for.

P(over) here is at the harness's synthetic line, since no real lines exist before Nov 2026, and
is not recalibrated. Compare it with live P(over) metrics only loosely.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from scipy.stats import binom

from ..eval import harness
from ..eval.dist import Dist
from . import drift, rules
from . import metrics as MM

log = logging.getLogger(__name__)
CSV_DIR = Path(__file__).parent / "backfill_results"
RULES = ("nll", "coverage", "calibration", "drift")

# Faults to try the alerts on. Simulated: never stored as history.
# no_report: the inputs of the real bug fixed on 2026-11-26 (README, "the under bias"). With no
#   injury report in force, everything about absent teammates read zero.
# low10: right inputs, but every projection 10% too low (each point kept with probability 0.9).
NO_REPORT = {"report_ok": 0.0, "tm_out_n": 0.0, "tm_out_min": 0.0, "tm_out_usg": 0.0, "tm_q_min": 0.0,
             "exp_usg_boost": 0.0, "exp_min_boost": 0.0, "exp_pts36_boost": 0.0, "own_status_code": 0.0}
SCENARIOS = ("clean", "no_report", "low10")


def version_name(model_type: str, stat: str) -> str:
    """Never a production version: those are <stat>-<type>-<timestamp>-<id>."""
    return f"backfill-walkforward-{model_type}-{stat}"


def thin(d: Dist, keep: float) -> Dist:
    """The distribution of a count when each unit is kept with probability `keep`."""
    k = d.support
    return Dist(d.pmf @ binom.pmf(k[None, :], k[:, None], keep))


def _break(df: pd.DataFrame, scenario: str) -> pd.DataFrame:
    return df.assign(**{k: v for k, v in NO_REPORT.items() if k in df}) if scenario == "no_report" else df


def run(feats: pd.DataFrame, make_model, stats, refit_months: int = 1, start=harness.EVAL_START,
        end=None) -> dict:
    """{scenario: {"metrics", "drift"}}. make_model(stat) -> (model_type, unfitted model).
    Every scenario uses the same fits, trained on clean data; only the scored rows are broken."""
    dates = pd.to_datetime(feats["game_date"])
    pop = drift.population(feats)
    dist_rows = {s: [] for s in SCENARIOS}
    over_rows = {s: [] for s in SCENARIOS}
    names: dict = {}
    for stat in stats:
        mask = harness.eval_mask(feats, stat)
        for i, (a, b) in enumerate(harness.monthly_splits(dates[mask], start, end)):
            if i % refit_months == 0:
                mtype, model = make_model(stat)
                model.fit(feats[(dates < a) & feats[stat].notna()], stat)
                fit_before = a
            test = feats[mask & pop & (dates >= a) & (dates < b)]
            if test.empty:
                continue
            names.setdefault((a, b, fit_before), {})[stat] = drift.top_features(model, stat)
            y = test[stat].to_numpy(int)
            line = harness.synthetic_line(test, stat)
            key = {"week_start": MM.week_start(test["game_date"]).to_numpy(), "stat": stat,
                   "model_version": version_name(mtype, stat)}
            clean = model.predict(test, stat)
            for s in SCENARIOS:
                d = {"clean": lambda: clean, "low10": lambda: thin(clean, 0.9),
                     "no_report": lambda: model.predict(_break(test, "no_report"), stat)}[s]()
                dist_rows[s].append(MM.score_dist(d, y).assign(**key))
                over_rows[s].append(pd.DataFrame({**key, "p": d.p_over(line), "went_over": (y > line).astype(float)}))
        log.info("monitor backfill: %s done", stat)

    cur = feats[pop & (feats["is_warmup"] == 0)]
    cur = cur.assign(week_start=MM.week_start(cur["game_date"]).to_numpy())
    return {s: {"metrics": MM.weekly_metrics(pd.concat(dist_rows[s]), pd.concat(over_rows[s])),
                "drift": _drift(feats[pop], _break(cur, s), names)} for s in SCENARIOS}


def _drift(train: pd.DataFrame, cur: pd.DataFrame, names: dict) -> pd.DataFrame:
    """A week can straddle two fits; it is measured against the earlier training window."""
    day, train_day = pd.to_datetime(cur["game_date"]), pd.to_datetime(train["game_date"])
    parts, seen = [], set()
    for (a, b, fit_before), by_stat in sorted(names.items()):
        cols = list(dict.fromkeys([f for fs in by_stat.values() for f in fs] + list(drift.ALWAYS)))
        weeks = [w for w in cur.loc[(day >= a) & (day < b), "week_start"].unique() if w not in seen]
        seen.update(weeks)
        parts.append(drift.psi_rows(train[train_day < fit_before], cur[cur["week_start"].isin(weeks)], cols))
    return pd.concat(parts, ignore_index=True)


def write_csv(res: dict) -> None:
    CSV_DIR.mkdir(exist_ok=True)
    for scenario, frames in res.items():
        for name, df in frames.items():
            if (scenario, name) == ("low10", "drift"):
                continue  # its inputs are the clean ones
            df = df.assign(week_start=pd.to_datetime(df["week_start"]).dt.date)
            df.to_csv(CSV_DIR / f"{scenario}_{name}.csv", index=False, float_format="%.6g", lineterminator="\n")


def read_csv(scenario: str = "clean") -> tuple[pd.DataFrame, pd.DataFrame]:
    drift_of = "clean" if scenario == "low10" else scenario
    return tuple(pd.read_csv(CSV_DIR / f, parse_dates=["week_start"])
                 for f in (f"{scenario}_metrics.csv", f"{drift_of}_drift.csv"))


def season(dates) -> pd.Series:
    d = pd.to_datetime(pd.Series(dates))
    return d.dt.year.where(d.dt.month >= 8, d.dt.year - 1)


def detection(scenario: str, t: rules.Thresholds = rules.THRESHOLDS, first_season: int = 0) -> pd.DataFrame:
    """Share of judged weeks in which each rule fires if that week alone is broken (its baseline
    is the clean weeks before it)."""
    clean, bad, dr = read_csv()[0], *read_csv(scenario)
    clean, bad, dr = (x.assign(source="backfill") for x in (clean, bad, dr))
    judged = clean[(clean["metric"] == "nll") & (clean["n"] >= t.min_n)]
    weeks = sorted(judged.loc[season(judged["week_start"]) >= first_season, "week_start"].unique())
    hits = []
    for w in weeks:
        before = clean[(clean["week_start"] < w) & (clean["week_start"] >= w - pd.Timedelta(weeks=t.nll_lookback_weeks))]
        a = rules.evaluate(pd.concat([before, bad[bad["week_start"] == w]]),
                           dr[dr["week_start"] == w], t)
        fired = set(a.loc[a["week_start"] == w, "rule"])
        hits.append({r: r in fired for r in RULES} | {"any": bool(fired)})
    h = pd.DataFrame(hits)
    return pd.DataFrame({"weeks": len(h), "fired": h.sum(), "share": h.mean().round(3)})


def summarize_alerts(metrics: pd.DataFrame, alerts: pd.DataFrame, min_n: int) -> pd.DataFrame:
    """Per season: weeks judged, weeks with any alert, and alerts by rule."""
    nll = metrics[(metrics["metric"] == "nll") & (metrics["n"] >= min_n)]
    wk = nll["week_start"].drop_duplicates()
    out = wk.groupby(season(wk)).agg(judged="size")
    a = alerts.assign(season=season(alerts["week_start"]))
    out["weeks_alerting"] = a.groupby("season")["week_start"].nunique()
    for rule in RULES:
        out[rule] = a[a["rule"] == rule].groupby("season").size()
    out.index.name = "season"
    return out.fillna(0).astype(int)
