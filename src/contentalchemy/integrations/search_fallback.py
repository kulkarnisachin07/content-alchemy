"""Search fallback chain: retry → next provider → circuit breaker.

    query ──▶ SerpAPI ──(temporary error: retry once)──▶ still failing, or no results?
                                                            └──▶ Tavily ──▶ ... ──▶ SearchError

* A retryable error (timeout, 429, 5xx) is retried once after a short pause.
  A permanent one (bad key, quota used up) moves straight to the next provider.
* No results also moves on: another engine may find something.
* Circuit breaker: after `failure_threshold` failures in a row a provider is
  skipped for `cooldown_s`, so a dead provider doesn't cost every query a
  timeout. One success resets its count.

The response says which provider answered and, if it wasn't the first, why
(`SearchResponse.fallback_reason`), so the research report can mention it.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from contentalchemy.integrations.search import SearchError, SearchProvider, SearchResponse, SearchResult

logger = logging.getLogger("contentalchemy.search")


class FallbackSearch(SearchProvider):
    def __init__(
        self,
        providers: list[SearchProvider],
        retries: int = 1,
        retry_delay_s: float = 0.5,
        failure_threshold: int = 3,
        cooldown_s: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if not providers:
            raise ValueError("FallbackSearch needs at least one provider")
        # No super().__init__: each provider owns its HTTP client.
        self.providers = providers
        self.name = " → ".join(p.name for p in providers)
        self.cost_per_search_usd = None
        self.retries = retries
        self.retry_delay_s = retry_delay_s
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()  # the research agent searches from several threads
        self._failures = {p.name: 0 for p in providers}
        self._open_until = {p.name: 0.0 for p in providers}

    def search(self, query: str, max_results: int = 5) -> SearchResponse:
        reasons: list[str] = []
        empty: SearchResponse | None = None
        for provider in self.providers:
            if self._is_open(provider.name):
                reasons.append(f"{provider.name} skipped (failing, circuit open)")
                continue
            response = self._try(provider, query, max_results, reasons)
            if response is None:
                continue
            if response.results:
                if reasons:
                    logger.info("fallback query=%r answered_by=%s because=%s", query, provider.name, "; ".join(reasons))
                return response.model_copy(update={"fallback_reason": "; ".join(reasons) or None})
            reasons.append(f"{provider.name} found nothing")
            empty = empty or response
        if empty is not None:  # nobody found anything, but nobody was broken either
            return empty.model_copy(update={"fallback_reason": "; ".join(reasons)})
        raise SearchError(self.name, "; ".join(reasons), retryable=False)

    def _try(self, provider: SearchProvider, query: str, max_results: int, reasons: list[str]) -> SearchResponse | None:
        for attempt in range(self.retries + 1):
            try:
                response = provider.search(query, max_results)
            except SearchError as e:
                if e.retryable and attempt < self.retries:
                    self._sleep(self.retry_delay_s)
                    continue
                self._record(provider.name, ok=False)
                reasons.append(f"{e}")
                return None
            self._record(provider.name, ok=True)
            return response
        return None  # unreachable: the loop always returns

    def _is_open(self, name: str) -> bool:
        with self._lock:
            return self._clock() < self._open_until[name]

    def _record(self, name: str, ok: bool) -> None:
        with self._lock:
            if ok:
                self._failures[name] = 0
                return
            self._failures[name] += 1
            if self._failures[name] >= self.failure_threshold:
                self._open_until[name] = self._clock() + self.cooldown_s
                self._failures[name] = 0
                logger.warning("circuit open provider=%s for %.0fs", name, self.cooldown_s)

    def fetch(self, query: str, max_results: int) -> dict[str, Any]:
        raise NotImplementedError("FallbackSearch only implements search()")

    def parse(self, raw: dict[str, Any]) -> list[SearchResult]:
        raise NotImplementedError("FallbackSearch only implements search()")
