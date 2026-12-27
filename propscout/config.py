"""Paths, constants and environment for PropScout."""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.environ.get("PROPSCOUT_DATA", ROOT / "data"))
# The dashboard's JSON snapshots and built site. Overridable so a container can keep
# them on a mounted volume (see Dockerfile and deploy/k8s).
EXPORT_DIR = Path(os.environ.get("PROPSCOUT_EXPORT", ROOT / "dashboard" / "public" / "data"))
DIST_DIR = Path(os.environ.get("PROPSCOUT_DIST", ROOT / "dashboard" / "dist"))
DB_PATH = DATA_DIR / "propscout.duckdb"
CACHE_DIR = DATA_DIR / "cache"

ET = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")

# Features for a game are computed as of tip-off minus this many minutes.
CUTOFF_MINUTES = 60
# A pick run normally starts just before the cutoff. If a slow tick or a failed run used up that
# window, it may still start until this long before tip-off (a run has taken up to 31 minutes).
# It then records predictions but places no bets: see agent/nodes.place_bets.
PICK_LATEST_MINUTES = 40
# The closing-line snapshot is taken by the first tick from CLOSE_MINUTES + 12 to 2 minutes before
# tip-off, so in practice about 20 minutes before.
CLOSE_MINUTES = 10

# Closing-line value (agent/clv.py). A snapshot older than this before tip is not a closing line.
CLOSE_MAX_AGE_MINUTES = 30
# The snapshot this close to placed_at is the price that was really on offer for the bet.
OFFER_MAX_GAP_MINUTES = 10
# Negative-binomial dispersion (variance = mean + d * mean^2), used to compare prices at two
# different lines. From past box scores: `propscout agent clv-check`.
LINE_DISPERSION = {"pts": 0.124, "reb": 0.055, "ast": 0.055, "pra": 0.082}

# The bar for claiming a betting edge (agent/record.py). Every condition must hold.
# Set 2026-12-23, AFTER the first 108 bets had settled and been looked at, and before any later
# result. Don't change it to fit results; a change needs a new date here and in the README.
EDGE_BAR = {
    "min_settled_bets": 400,   # settled bets with a measured CLV
    "min_avg_clv": 0.0,        # average CLV must be above this
    "min_return_ci_lo": 0.0,   # lower end of the 95% CI on return must be above this
}

# 2019-20 (bubble) and 2020-21 (COVID) are skipped on purpose.
FIRST_SEASON = 2021

SEASON_TYPES = ("Regular Season", "PlayIn", "Playoffs")

PROP_MARKETS = (
    "player_points",
    "player_rebounds",
    "player_assists",
    "player_points_+_rebounds_+_assists",
)


def ensemble_challenger() -> bool:
    """Should the weekly gate also try the LightGBM + PyTorch average? Off unless
    PROPSCOUT_ENSEMBLE_CHALLENGER is 1/true/yes/on (docs/decisions/ensemble.md)."""
    return os.environ.get("PROPSCOUT_ENSEMBLE_CHALLENGER", "").strip().lower() in ("1", "true", "yes", "on")


def lines_main_only() -> bool:
    """Should price snapshots ask for main lines only? Alternate lines are about four fifths of a
    snapshot and nothing reads them. Off unless PROPSCOUT_LINES_MAIN_ONLY is 1/true/yes/on: rows
    the API has not yet marked main or alternate would be left out too."""
    return os.environ.get("PROPSCOUT_LINES_MAIN_ONLY", "").strip().lower() in ("1", "true", "yes", "on")


def season_str(start_year: int) -> str:
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def season_for(d: date) -> str:
    """NBA season containing date d ('2026-27' for Nov 2026)."""
    return season_str(d.year if d.month >= 8 else d.year - 1)


def all_seasons(today: date | None = None) -> list[str]:
    today = today or date.today()
    last = int(season_for(today)[:4])
    return [season_str(y) for y in range(FIRST_SEASON, last + 1)]


def sharpapi_key() -> str:
    key = os.environ.get("SHARPAPI_KEY", "").strip()
    if not key:
        raise RuntimeError("SHARPAPI_KEY is not set; add it to propscout/.env")
    return key
