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
# Snapshot taken this close to tip-off is treated as the closing line.
CLOSE_MINUTES = 10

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
