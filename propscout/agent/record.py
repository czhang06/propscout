"""The honest betting record, and the only place allowed to say whether there is an edge.

Bankroll bets only (dry runs never count). Every interval is a 95% bootstrap that resamples whole
game dates, because bets on the same night are not independent.

Two versions of each number are kept apart:
  recorded  at the line and price stored on the bet
  offer     at the line and price on the book when the bet was placed (see agent/clv.py)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import duckdb
import numpy as np
import pandas as pd

from .. import config
from ..eval.harness import bootstrap_mean
from ..eval.market import american_to_decimal
from . import clv

STATES = ("not_enough_bets", "no_edge_shown", "edge_supported")


@dataclass(frozen=True)
class Estimate:
    n: int
    mean: float | None = None
    lo: float | None = None
    hi: float | None = None


@dataclass(frozen=True)
class Verdict:
    state: str           # one of STATES
    n: int               # settled bets the verdict rests on
    needed: int
    reasons: tuple[str, ...]


def _mean(values: pd.Series, dates: pd.Series) -> Estimate:
    v = values.astype(float)
    ok = v.notna()
    if not ok.any():
        return Estimate(0)
    return Estimate(int(ok.sum()), *bootstrap_mean(v[ok].to_numpy(), dates[ok].to_numpy()))


def _return_on_stake(pnl: pd.Series, stake: pd.Series, dates: pd.Series) -> Estimate:
    """Total P&L over total stake, resampling dates."""
    if pnl.empty:
        return Estimate(0)
    per = pd.DataFrame({"p": pnl, "s": stake, "d": dates}).groupby("d")[["p", "s"]].sum().to_numpy()
    idx = np.random.default_rng(0).integers(0, len(per), size=(1000, len(per)))
    boots = per[idx, 0].sum(1) / per[idx, 1].sum(1)
    return Estimate(len(pnl), float(pnl.sum() / stake.sum()), *(float(q) for q in np.quantile(boots, [.025, .975])))


def flat_pnl(side: str, line: float, odds_american: float, actual: float) -> float:
    """Profit on a 1-unit bet; 0 for a push."""
    if actual == line:
        return 0.0
    won = actual > line if side == "over" else actual < line
    return float(american_to_decimal(odds_american)) - 1 if won else -1.0


def record(con: duckdb.DuckDBPyConnection, dispersion: dict | None = None) -> dict:
    """Measure every bankroll bet. Read-only: CLV is recomputed from the stored line snapshots."""
    b = con.execute("""SELECT b.*, g.game_date FROM paper_bets b JOIN games g USING (game_id)
                       WHERE NOT b.dry_run ORDER BY b.placed_at, b.bet_id""").df()
    count = b["status"].value_counts()
    out = {s: int(count.get(s, 0)) for s in ("won", "lost", "push", "void", "open")}
    done = b[b["status"].isin(["won", "lost", "push"])]
    decided = done[done["status"] != "push"]
    out.update(settled=len(done), dates=int(done["game_date"].nunique()), pnl=float(done["pnl"].sum()),
               staked=float(decided["stake"].sum()), hit_rate=_mean(decided["status"].eq("won"), decided["game_date"]))
    d = done.drop(columns=clv_cols(done)).merge(clv.compute(con, done, dispersion), on="bet_id")
    out["missing"] = {str(k): int(v) for k, v in d["missing"].dropna().value_counts().items()}
    out["return_stake_weighted"] = _return_on_stake(decided["pnl"], decided["stake"], decided["game_date"])
    flat = [flat_pnl(r.side, r.line, r.odds_american, r.actual) for r in d.itertuples()]
    out["return_flat"] = _mean(pd.Series(flat, index=d.index, dtype=float), d["game_date"])
    o = d[d["offer_line"].notna()]
    offer = [flat_pnl(r.side, r.offer_line, r.offer_odds_american, r.actual) for r in o.itertuples()]
    out["return_offer_flat"] = _mean(pd.Series(offer, index=o.index, dtype=float), o["game_date"])
    out["offer_line_changed"] = int((o["offer_line"].astype(float) != o["line"]).sum())
    out["clv"] = _mean(d["clv_p"], d["game_date"])
    out["clv_recorded"] = _mean(d["clv_recorded_p"], d["game_date"])
    age = con.execute("""SELECT date_diff('minute', p.seen_at, b.placed_at) / 60.0 AS h
                         FROM paper_bets b JOIN predictions p USING (run_id, game_id, player_id, stat, book)
                         WHERE NOT b.dry_run""").df()["h"]
    out["price_age_hours"] = [round(float(x), 1) for x in (age.min(), age.median(), age.max())] if len(age) else None
    pos = d["clv_p"].astype(float)
    out["beat_close"] = _mean((pos > 0).astype(float).where(pos.notna()), d["game_date"])
    out["ev_close_offer"] = _mean(d["ev_close_offer"], d["game_date"])
    out["ev_close_recorded"] = _mean(d["ev_close_recorded"], d["game_date"])
    return out


def clv_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in clv.COLS if c in df]


def verdict(rec: dict, bar: dict | None = None) -> Verdict:
    """Does the record support an edge? Every condition of config.EDGE_BAR must hold, for bets that
    have a measured CLV. Any doubt (too few bets, a missing number) means no."""
    bar = bar or config.EDGE_BAR
    c = rec["clv"]
    # A bet counts only if its return and its CLV were both measured, at a price really on offer.
    n = min(rec["settled"], c.n, rec["return_offer_flat"].n)
    need = bar["min_settled_bets"]
    if n < need:
        return Verdict("not_enough_bets", n, need, (
            f"{n} settled bets have a measured CLV ({rec['settled']} settled in all); the bar needs {need}.",))
    fails = []
    if c.mean is None or not c.mean > bar["min_avg_clv"]:
        fails.append(f"Average CLV is {_pct(c.mean)}, not above {bar['min_avg_clv']:.0%}.")
    for name, key in (("recorded", "return_stake_weighted"), ("on-offer, flat-stake", "return_offer_flat")):
        e = rec[key]
        if e.lo is None or not e.lo > bar["min_return_ci_lo"]:
            fails.append(f"The {name} return's 95% CI [{_pct(e.lo)}, {_pct(e.hi)}] is not entirely above "
                         f"{bar['min_return_ci_lo']:.0%}.")
    if fails:
        return Verdict("no_edge_shown", n, need, tuple(fails))
    return Verdict("edge_supported", n, need, (
        f"{n} bets, average CLV {_pct(c.mean)}, and both return CIs are above zero.",))


def _pct(v: float | None) -> str:
    return "n/a" if v is None or math.isnan(v) else f"{v:+.1%}"


def _line(label: str, e: Estimate, sign: bool = True) -> str:
    if not e.n:
        return f"  {label:<44} n/a"
    f = "+.2%" if sign else ".1%"
    return f"  {label:<44} {e.mean:{f}}  [{e.lo:{f}}, {e.hi:{f}}]  n={e.n}"


def format_record(rec: dict, v: Verdict) -> str:
    r = rec["return_offer_flat"]
    lines = [
        f"Paper bets: {rec['settled']} settled over {rec['dates']} game dates "
        f"({rec['won']} won, {rec['lost']} lost, {rec['push']} push), {rec['void']} void, {rec['open']} open",
        f"P&L at recorded prices: {rec['pnl']:+.2f} units on {rec['staked']:.2f} staked", "",
        "Mean and 95% CI (resampling game dates)",
        _line("hit rate", rec["hit_rate"], sign=False),
        _line("return, stake-weighted, recorded price", rec["return_stake_weighted"]),
        _line("return, flat stake, recorded price", rec["return_flat"]),
        _line("return, flat stake, price on offer", rec["return_offer_flat"]),
        _line("CLV vs price on offer (headline)", rec["clv"]),
        _line("CLV vs recorded price", rec["clv_recorded"]),
        _line("beat the close (share with CLV > 0)", rec["beat_close"], sign=False),
        _line("expected return at close, price on offer", rec["ev_close_offer"]),
        _line("expected return at close, recorded price", rec["ev_close_recorded"]), "",
        f"No CLV for {sum(rec['missing'].values())} bets; two-sided price missing at: {rec['missing'] or 'none'}",
        f"Line on offer differed from the recorded line on {rec['offer_line_changed']} bets",
    ]
    if rec["price_age_hours"]:
        lines.append("Recorded price was already {} to {} hours old when the bet was placed (median {})".format(
            rec["price_age_hours"][0], rec["price_age_hours"][2], rec["price_age_hours"][1]))
    if r.n:
        half = (r.hi - r.lo) / 2 * math.sqrt(r.n / v.needed)
        lines.append(f"Expected half-width of the on-offer return CI at {v.needed} bets: +/-{half:.1%}")
    return "\n".join(lines + ["", f"VERDICT: {v.state} (n={v.n}, needs {v.needed})", *(f"  - {x}" for x in v.reasons)])


def as_json(rec: dict, v: Verdict) -> dict:
    return {**{k: asdict(x) if isinstance(x, Estimate) else x for k, x in rec.items()}, "verdict": asdict(v)}
