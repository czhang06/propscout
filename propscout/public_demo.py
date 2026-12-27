"""Copy the dashboard's JSON snapshots into a folder for the public demo (GitHub Pages).

The public copy drops sportsbook prices: the odds come from a licensed odds API whose
terms may not allow public redisplay. Dropping the price fields is not enough, because the
numbers around them give a price away:
  - the exact no-vig probability nearly identifies the over/under pair, so market
    probabilities (and the edges and closing-line values built on them) are rounded to 1%;
  - one bet's stake, profit or expected value gives its price, so those go, and totals are
    published only when they cover MIN_TOTAL won or lost bets, in whole units;
  - explanations quote prices and market chances, so those are hidden or rounded in the text.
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

    text = re.sub(r"(?<![\d.])\d+\.\d+(?=\s?%|[- ](?:percentage[- ])?point)", rounded, text)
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


def _decided(row: dict) -> int:
    return (row.get("won") or 0) + (row.get("lost") or 0)


def _daily_ledger(rows: list[dict]) -> list[dict]:
    """Closing balances: one row per day, a day with too few settled bets joined to the next one."""
    out: list[dict] = []
    amount, settled, day = 0.0, 0, None
    for r in rows:
        if day not in (None, str(r["ts"])[:10]) and settled >= MIN_TOTAL:
            amount, settled, day = 0.0, 0, None
        if r["event"] != "settle":
            out.append({"ts": r["ts"], "event": r["event"], "amount": r["amount"], "balance": r["balance"], "settled": 0})
            continue
        amount, settled = amount + r["amount"], settled + 1
        row = {"ts": r["ts"], "event": "settle", "amount": round(amount), "balance": round(r["balance"]), "settled": settled}
        if settled == MIN_TOTAL:
            out.append(row)
        elif settled > MIN_TOTAL:
            out[-1] = row
        day = str(r["ts"])[:10]
    return out


def _join_small_days(days: list[dict]) -> list[dict]:
    """Daily totals: a day with too few won or lost bets is counted in the next one (the newest waits)."""
    out: list[dict] = []
    held: dict | None = None
    for d in days:
        if held:
            d = {**d, **{k: d[k] + held[k] for k in ("bets", "won", "lost", "staked", "pnl")}}
        held = d if _decided(d) < MIN_TOTAL else None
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
    if "won" in out and "lost" in out and _decided(out) < MIN_TOTAL:  # a total that is really one or two bets
        out.update({k: None for k in ("staked", "pnl", "units", "roi", "roi_lo", "roi_hi") if k in out})
    return out


def publish(out: Path, src: Path | None = None) -> int:
    """Write sanitized copies of every exported JSON file under `out`. Returns the file count."""
    src = Path(src or config.EXPORT_DIR)
    if not (src / "meta.json").exists():
        raise FileNotFoundError(f"no dashboard export in {src}; run `propscout export` first")
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    n = 0
    for f in sorted(src.rglob("*.json")):
        dest = tmp / f.relative_to(src)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(sanitize(json.loads(f.read_text(encoding="utf-8"))), separators=(",", ":")),
                        encoding="utf-8")
        n += 1
    shutil.rmtree(out, ignore_errors=True)  # swap in whole; a player page stays as long as the export folder keeps it
    tmp.rename(out)
    return n
