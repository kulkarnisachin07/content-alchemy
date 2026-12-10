"""Cache for web searches and downloaded pages (SQLite, with expiry).

Repeating a research topic (demos, prompt tuning, refining a blog) would run
the same searches and download the same pages again. With the cache those
come from disk in milliseconds and cost nothing; only the LLM call runs again.

* Searches are keyed by provider + query (case and spacing ignored) + result count.
  Empty results and errors are never cached, so a failure is retried next time.
* Pages are keyed by URL. A page that couldn't be used (403, timeout, PDF) is
  cached too, but for a shorter time, so a slow or blocked site doesn't slow
  every run, and a temporary failure is retried within the hour.

`CachedSearch` wraps any `SearchProvider`, so the research agent doesn't know
the cache exists. `PageFetcher(cache=...)` uses the page table.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from contentalchemy.integrations.search import SearchProvider, SearchResponse, SearchResult

logger = logging.getLogger("contentalchemy.cache")

DEFAULT_TTL_S = 24 * 3600
FAILED_PAGE_TTL_S = 3600

SCHEMA = """
CREATE TABLE IF NOT EXISTS searches (
    key TEXT PRIMARY KEY, provider TEXT, query TEXT, response TEXT, saved_at REAL
);
CREATE TABLE IF NOT EXISTS pages (
    url TEXT PRIMARY KEY, text TEXT, error TEXT, saved_at REAL
);
"""


class SearchCache:
    def __init__(self, db_path: str | Path, ttl_s: float = DEFAULT_TTL_S,
                 failed_page_ttl_s: float = FAILED_PAGE_TTL_S, clock: Callable[[], float] = time.time):
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Searches and page downloads run in worker threads; one connection, guarded by a lock.
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        self.ttl_s = ttl_s
        self.failed_page_ttl_s = min(failed_page_ttl_s, ttl_s)
        self._clock = clock
        with self._lock, self._db:
            self._db.executescript(SCHEMA)
            self._db.execute("DELETE FROM searches WHERE saved_at < ?", (clock() - ttl_s,))
            self._db.execute("DELETE FROM pages WHERE saved_at < ?", (clock() - ttl_s,))

    # --- searches ------------------------------------------------------------ #

    def get_search(self, provider: str, query: str, max_results: int) -> SearchResponse | None:
        row = self._one("SELECT response, saved_at FROM searches WHERE key = ?",
                        _search_key(provider, query, max_results))
        if row is None or self._expired(row[1], self.ttl_s):
            return None
        return SearchResponse.model_validate_json(row[0])

    def put_search(self, response: SearchResponse, max_results: int) -> None:
        key = _search_key(response.provider, response.query, max_results)
        self._write("INSERT OR REPLACE INTO searches VALUES (?, ?, ?, ?, ?)",
                    key, response.provider, response.query, response.model_dump_json(), self._clock())

    # --- pages --------------------------------------------------------------- #

    def get_page(self, url: str) -> tuple[str | None, str | None] | None:
        """(text, error) as saved, or None if the page isn't cached or has expired."""
        row = self._one("SELECT text, error, saved_at FROM pages WHERE url = ?", url)
        if row is None:
            return None
        text, error, saved_at = row
        if self._expired(saved_at, self.ttl_s if text else self.failed_page_ttl_s):
            return None
        return text, error

    def put_page(self, url: str, text: str | None, error: str | None) -> None:
        self._write("INSERT OR REPLACE INTO pages VALUES (?, ?, ?, ?)", url, text, error, self._clock())

    # --- housekeeping -------------------------------------------------------- #

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {table: self._db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                    for table in ("searches", "pages")}

    def clear(self) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM searches")
            self._db.execute("DELETE FROM pages")

    def close(self) -> None:
        self._db.close()

    def _expired(self, saved_at: float, ttl_s: float) -> bool:
        return self._clock() - saved_at > ttl_s

    def _one(self, sql: str, *args: Any) -> tuple | None:
        with self._lock:
            return self._db.execute(sql, args).fetchone()

    def _write(self, sql: str, *args: Any) -> None:
        with self._lock, self._db:
            self._db.execute(sql, args)


class CachedSearch(SearchProvider):
    """A search provider that answers repeated queries from the cache."""

    def __init__(self, inner: SearchProvider, cache: SearchCache):
        # No super().__init__: the wrapped provider owns the HTTP client.
        self.inner = inner
        self.cache = cache
        self.name = inner.name
        self.cost_per_search_usd = inner.cost_per_search_usd

    def search(self, query: str, max_results: int = 5) -> SearchResponse:
        start = time.perf_counter()
        hit = self.cache.get_search(self.name, query, max_results)
        if hit is not None:
            latency_ms = (time.perf_counter() - start) * 1000
            logger.info("search hit provider=%s query=%r results=%d latency_ms=%.0f",
                        self.name, query, len(hit.results), latency_ms)
            return hit.model_copy(update={"cached": True, "latency_ms": latency_ms, "cost_usd": 0.0})
        response = self.inner.search(query, max_results)  # errors propagate and are not cached
        if response.results:
            self.cache.put_search(response, max_results)
        return response

    def fetch(self, query: str, max_results: int) -> dict[str, Any]:
        return self.inner.fetch(query, max_results)

    def parse(self, raw: dict[str, Any]) -> list[SearchResult]:
        return self.inner.parse(raw)


def _search_key(provider: str, query: str, max_results: int) -> str:
    normalised = " ".join(query.lower().split())
    return hashlib.sha256(json.dumps([provider, normalised, max_results]).encode()).hexdigest()
