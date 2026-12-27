"""Copy the dashboard's JSON snapshots into a folder for the public demo (GitHub Pages).

The public copy drops sportsbook prices: the odds come from a licensed odds API whose
terms may not allow public redisplay. Dropping the price fields is not enough, because the
numbers around them give a price away:
  - the exact no-vig probability nearly identifies the over/under pair, so market
    probabilities (and the edges and closing-line values built on them) are rounded to 1%,
    and averages of them need MIN_TOTAL props;
  - one bet's stake, profit or expected value gives its price, so those go, and money totals
    are published only when they cover MIN_TOTAL wins and MIN_TOTAL losses, in whole units;
  - explanations quote prices and market chances, so those are hidden or rounded in the text.
The exact price can't be read off, though a rounded chance still allows a close estimate.
Lines, model numbers and won/lost results stay. Server file paths are dropped too.

    propscout publish-demo --out /var/lib/propscout/demo/data
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from . import config

# Keys removed anywhere in the exported JSON.
DROP_KEYS = frozenset({"odds", "odds_american", "close_odds_american", "over_american", "under_american",
                       "open_exposure", "report_path", "features_path", "predictions_path"})
# Removed from a single bet or prop.
BET_DROP_KEYS = frozenset({"ev", "stake", "pnl", "kelly_f"})
MIN_TOTAL = 3
MONEY_KEYS = frozenset({"staked", "pnl", "units", "balance", "amount", "bankroll"})
# market probability -> (the model's probability, the edge between them) in the same record
MARKET_KEYS = {"market_p": ("model_p", "edge"), "p_over_fair": ("p_over_model", "edge_over")}
PRICE_KEYS = ("odds", "odds_american", "close_odds_american")
# An American price in text: a sign and three or more digits (-110, +123), not a decimal or a percentage.
PRICE_TEXT = re.compile(r"(?<![\w.])[+\-\u2212\u2013]\d{3,}(?!\d|\.\d|%)")
HIDDEN = "[price hidden]"


def _clean_text(rec: dict, public: dict) -> str:
    """Hide prices, and give market chances and edges as the rounded values published next to the text."""
    text = PRICE_TEXT.sub(HIDDEN, rec["explanation"])
    for p in {abs(int(rec[k])) for k in PRICE_KEYS if rec.get(k) is not None}:
        # the bet's own price without its sign; "per 100" is a rate, not a price
        text = re.sub(rf"(?<![\w.])(?<!per )(?<!per-){p}(?!\d|\.\d|%)", HIDDEN, text)
    exact = [(100 * abs(rec[k]), 100 * abs(public[k])) for k in ("market_p", "edge") if rec.get(k) is not None]

    def rounded(m: re.Match) -> str:
        return next((f"{pub:.0f}" for true, pub in exact if abs(float(m[0]) - true) < 0.11), m[0])

    text = re.sub(r"(?<![\d.+\-\u2212\u2013])\d+\.\d+(?=\s?%| percent|[- ](?:percentage[- ])?point)", rounded, text)
    return text


def _round_market(rec: dict) -> dict:
    out = dict(rec)
    for market, (model, edge) in MARKET_KEYS.items():
        if out.get(market) is not None:
            out[market] = round(out[market], 2)
            if out.get(edge) is not None and out.get(model) is not None:
                out[edge] = round(out[model] - out[market], 2)
    if out.get("clv_p") is not None:
        out["clv_p"] = round(out["clv_p"], 2)
    return out


def _enough(row: dict) -> bool:
    """With one or two winners (or losers), equal stakes let the profit be split back into single bets."""
    return min(row.get("won") or 0, row.get("lost") or 0) >= MIN_TOTAL


def _daily_ledger(rows: list[dict]) -> list[dict]:
    """Closing balances: one row per day, a day with too few wins or losses joined to the next one."""
    out: list[dict] = []
    amount, won, lost, settled, shown_day = 0.0, 0, 0, 0, None
    for r in rows:
        if shown_day not in (None, str(r["ts"])[:10]):
            amount, won, lost, settled, shown_day = 0.0, 0, 0, 0, None
        if r["event"] != "settle":
            out.append({"ts": r["ts"], "event": r["event"], "amount": r["amount"], "balance": r["balance"], "settled": 0})
            continue
        amount, settled = amount + r["amount"], settled + 1
        won, lost = won + (r["amount"] > 0), lost + (r["amount"] < 0)
        if not _enough({"won": won, "lost": lost}):
            continue
        row = {"ts": r["ts"], "event": "settle", "amount": round(amount), "balance": round(r["balance"]), "settled": settled}
        if shown_day is None:
            out.append(row)
        else:
            out[-1] = row
        shown_day = str(r["ts"])[:10]
    return out


def _join_small_days(days: list[dict]) -> list[dict]:
    """Daily totals: a day with too few wins or losses is counted in the next one (the newest waits)."""
    out: list[dict] = []
    held: dict | None = None
    for d in days:
        if held:
            d = {**d, **{k: d[k] + held[k] for k in ("bets", "won", "lost", "staked", "pnl")}}
        held = None if _enough(d) else d
        if held is None:
            out.append(d)
    return out


def sanitize(obj: Any) -> Any:
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    if not isinstance(obj, dict):
        return PRICE_TEXT.sub(HIDDEN, obj) if isinstance(obj, str) else obj
    is_bet = "side" in obj and "line" in obj
    out = {}
    public = _round_market(obj)
    for k, v in public.items():
        if k in DROP_KEYS or (is_bet and k in BET_DROP_KEYS):
            continue
        if k == "ledger":
            out[k] = _daily_ledger(v)
        elif k == "days":
            out[k] = sanitize(_join_small_days(v))
        elif k == "explanation" and v:
            out[k] = _clean_text(obj, public)
        elif k in MONEY_KEYS and isinstance(v, (int, float)):
            out[k] = round(v)
        else:
            out[k] = sanitize(v)
    if isinstance(out.get("market"), list):  # calibration bins
        out["market"] = [{**b, "mean_pred": round(b["mean_pred"], 2)} for b in out["market"] if b["n"] >= MIN_TOTAL]
    if "clv" in out and out.get("n_clv", MIN_TOTAL) < MIN_TOTAL:
        out["clv"] = None
    if "won" in out and "lost" in out and not _enough(out):
        out.update({k: None for k in ("staked", "pnl", "units", "roi", "roi_lo", "roi_hi") if k in out})
    return out


def publish(out: Path, src: Path | None = None) -> int:
    """Write sanitized copies of every exported JSON file under `out`. Returns the file count."""
    src = Path(src or config.EXPORT_DIR)
    bets = src / "bets.json"
    ledger = sanitize(json.loads(bets.read_text(encoding="utf-8"))).get("ledger") if bets.exists() else None
    if not (src / "meta.json").exists():
        raise FileNotFoundError(f"no dashboard export in {src}; run `propscout export` first")
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    n = 0
    for f in sorted(src.rglob("*.json")):
        dest = tmp / f.relative_to(src)
        dest.parent.mkdir(parents=True, exist_ok=True)
        d = sanitize(json.loads(f.read_text(encoding="utf-8")))
        if ledger and f.name == "meta.json" and f.parent == src:
            d["bankroll"] = ledger[-1]["balance"]  # the live balance minus this one could be a single bet
        dest.write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")
        n += 1
    shutil.rmtree(out, ignore_errors=True)  # swap in whole; a player page stays as long as the export folder keeps it
    tmp.rename(out)
    return n
