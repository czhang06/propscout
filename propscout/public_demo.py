"""Copy the dashboard's JSON snapshots into a folder for the public demo (GitHub Pages).

The public copy drops sportsbook prices: the odds come from a licensed odds API whose
terms may not allow public redisplay. A price can also be worked out from a single bet's
stake, profit or expected value, so those go too, as do prices quoted in explanations.
Lines, model numbers, no-vig market probabilities, won/lost results, closing-line value and
daily and overall profit stay. Server file paths are dropped too.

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
                       "report_path", "features_path", "predictions_path"})
# Removed from a single bet or prop only (totals keep them): each gives the price away together
# with the numbers that stay.
BET_DROP_KEYS = frozenset({"ev", "stake", "pnl", "kelly_f"})
PRICE_KEYS = ("odds", "odds_american", "close_odds_american")
# An American price in text: a sign and three or more digits (-110, +123), not a decimal or a percentage.
PRICE_TEXT = re.compile(r"(?<![\w.])[+\-\u2212\u2013]\d{3,}(?!\d|\.\d|%)")
HIDDEN = "[price hidden]"


def _hide_prices(text: str, prices: set[int]) -> str:
    text = PRICE_TEXT.sub(HIDDEN, text)
    for p in prices:  # the bet's own price, also when written without its sign
        text = re.sub(rf"(?<![\w.]){p}(?!\d|\.\d|%)", HIDDEN, text)
    return text


def _daily_ledger(rows: list[dict]) -> list[dict]:
    """One row per day (closing balance, total settled): a single bet's entry would show its profit."""
    days: dict[str, dict] = {}
    for r in rows:
        d = days.setdefault(str(r["ts"])[:10], {"amount": 0.0, "settled": 0})
        d.update(ts=r["ts"], event=r["event"], balance=r["balance"])
        if r["event"] == "settle":
            d["amount"] = round(d["amount"] + r["amount"], 4)
            d["settled"] += 1
    return list(days.values())


def sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        is_bet = "side" in obj and "line" in obj
        if obj.get("bets") == 1:  # a day's or week's total that is really one bet
            obj = {k: v for k, v in obj.items() if k != "staked"}
        out = {k: _daily_ledger(v) if k == "ledger" else sanitize(v) for k, v in obj.items()
               if k not in DROP_KEYS and not (is_bet and k in BET_DROP_KEYS)}
        if out.get("explanation"):
            prices = {abs(int(obj[k])) for k in PRICE_KEYS if obj.get(k) is not None}
            out["explanation"] = _hide_prices(out["explanation"], prices)
        return out
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    return PRICE_TEXT.sub(HIDDEN, obj) if isinstance(obj, str) else obj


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
