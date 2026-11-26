"""Feature-group ablations: refit a model with one group removed at a time and
measure the change vs the full model on the same harness rows.

delta_nll > 0 (with a CI above zero) means removing the group hurt, i.e. the
group helps. Groups whose removal makes no clear difference are candidates to
drop or rework.
"""
from __future__ import annotations

from datetime import date
from typing import Callable

import pandas as pd

from . import harness


def run(feats: pd.DataFrame, make_model: Callable[[tuple[str, ...]], object], groups: list[str],
        stats: list[str], start: date, end: date | None = None) -> harness.RunResult:
    full = make_model(())
    models = [full] + [make_model((g,)) for g in groups]
    return harness.run(feats, models, stats, start=start, end=end, reference=full.name)


def table(res: harness.RunResult) -> pd.DataFrame:
    """One row per (stat, removed group): delta NLL with the wider of the date/player CIs."""
    s = res.summary[res.summary["population"] == "rotation"]
    d = s[s.metric == "delta_nll"].merge(
        s[s.metric == "delta_nll_by_player"][["model", "stat", "ci_lo", "ci_hi"]],
        on=["model", "stat"], suffixes=("", "_p"))
    d["removed"] = d["model"].str.split("-no_").str[1]
    d["ci_lo"] = d[["ci_lo", "ci_lo_p"]].min(axis=1)
    d["ci_hi"] = d[["ci_hi", "ci_hi_p"]].max(axis=1)
    d["verdict"] = ["helps" if lo > 0 else "hurts" if hi < 0 else "no clear effect"
                    for lo, hi in zip(d["ci_lo"], d["ci_hi"])]
    return d[["stat", "removed", "value", "ci_lo", "ci_hi", "verdict", "n"]].rename(
        columns={"value": "delta_nll"}).sort_values(["stat", "delta_nll"], ascending=[True, False])
