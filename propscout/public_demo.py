"""Copy the dashboard's JSON snapshots into a folder for the public demo (GitHub Pages).

The public copy drops sportsbook prices: the odds come from a licensed odds API whose
terms may not allow public redisplay. Lines, model numbers, no-vig market probabilities,
bet results and closing-line value stay. Server file paths are dropped too.

    propscout publish-demo --out /var/lib/propscout/demo/data
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from . import config

# Keys removed anywhere in the exported JSON.
DROP_KEYS = frozenset({"odds", "odds_american", "close_odds_american", "over_american", "under_american",
                       "report_path", "features_path", "predictions_path"})


def sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items() if k not in DROP_KEYS}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    return obj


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
    shutil.rmtree(out, ignore_errors=True)  # swap in whole, so players who left the export disappear too
    tmp.rename(out)
    return n
