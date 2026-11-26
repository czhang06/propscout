"""Rate limiting, retries and an on-disk response cache."""
from __future__ import annotations

import hashlib
import json
import logging
import random
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .. import config

log = logging.getLogger(__name__)


class RateLimiter:
    """Enforces a minimum gap between calls (process-wide per instance)."""

    def __init__(self, min_interval: float, jitter: float = 0.0):
        self.min_interval = min_interval
        self.jitter = jitter
        self._last = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            gap = self.min_interval + random.uniform(0, self.jitter)
            sleep_for = self._last + gap - time.monotonic()
            if sleep_for > 0:
                time.sleep(sleep_for)
            self._last = time.monotonic()


def retry(fn: Callable[[], Any], tries: int = 4, base_delay: float = 3.0, what: str = "call") -> Any:
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:  # network errors, timeouts, throttling
            if attempt == tries:
                raise
            delay = base_delay * 2 ** (attempt - 1)
            log.warning("%s failed (%s); retry %d/%d in %.0fs", what, e, attempt, tries - 1, delay)
            time.sleep(delay)


class DiskCache:
    """JSON / bytes cache keyed by (namespace, params). ttl=None means forever."""

    def __init__(self, root: Path | None = None):
        self.root = Path(root or config.CACHE_DIR)

    def _path(self, namespace: str, key: dict, ext: str) -> Path:
        digest = hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:20]
        return self.root / namespace / f"{digest}.{ext}"

    def _fresh(self, p: Path, ttl: float | None) -> bool:
        return p.exists() and (ttl is None or time.time() - p.stat().st_mtime < ttl)

    def get_json(self, namespace: str, key: dict, fetch: Callable[[], Any], ttl: float | None) -> Any:
        p = self._path(namespace, key, "json")
        if self._fresh(p, ttl):
            return json.loads(p.read_text(encoding="utf-8"))
        data = fetch()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(p)
        return data

    def get_bytes(self, namespace: str, key: dict, fetch: Callable[[], bytes | None],
                  ttl: float | None) -> bytes | None:
        """Like get_json, but caches 'missing' (None) too, as an empty .miss file."""
        p = self._path(namespace, key, "bin")
        miss = p.with_suffix(".miss")
        if self._fresh(p, ttl):
            return p.read_bytes()
        if self._fresh(miss, ttl):
            return None
        data = fetch()
        p.parent.mkdir(parents=True, exist_ok=True)
        if data is None:
            miss.touch()
            return None
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(p)
        return data
