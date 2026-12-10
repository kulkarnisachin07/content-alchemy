"""Provider-neutral web search interface.

The research agent depends only on `SearchProvider` and `SearchResult`, never
on a vendor's response format, so SerpAPI and Tavily (and Perplexity later)
are interchangeable and can sit in a fallback chain.

Each client splits a search into `fetch` (one HTTP call, raw JSON back) and
`parse` (raw JSON -> SearchResults). Tests feed recorded JSON to `parse`, and
the fixture recorder calls `fetch`.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Any

import httpx
from pydantic import BaseModel

logger = logging.getLogger("contentalchemy.search")

DEFAULT_TIMEOUT_S = 30.0
MAX_CONTENT_CHARS = 20_000  # page text kept per result; enough for synthesis, keeps state small


class SearchResult(BaseModel):
    title: str
    url: str
    snippet: str                 # short extract shown by the search engine
    content: str | None = None   # full page text, when the provider supplies it (Tavily does, SerpAPI doesn't)
    published: str | None = None  # date as the provider gives it, if any


class SearchResponse(BaseModel):
    query: str
    provider: str
    results: list[SearchResult]
    latency_ms: float
    cost_usd: float | None = None  # estimated at the provider's paid rate; free-tier calls cost nothing
    cached: bool = False           # answered from the search cache (cost 0)
    fallback_reason: str | None = None  # set by FallbackSearch when a later provider answered


class SearchError(RuntimeError):
    """A search failed. `retryable` tells the fallback chain whether trying again could help
    (timeouts, rate limits, server errors) or not (bad key, quota used up)."""

    def __init__(self, provider: str, message: str, retryable: bool):
        super().__init__(f"{provider}: {message}")
        self.provider = provider
        self.retryable = retryable


class SearchProvider(ABC):
    name: str
    cost_per_search_usd: float | None = None

    def __init__(self, http: httpx.Client | None = None, timeout_s: float = DEFAULT_TIMEOUT_S):
        self._http = http or httpx.Client(timeout=timeout_s)  # injectable: tests pass a mock transport

    def search(self, query: str, max_results: int = 5) -> SearchResponse:
        start = time.perf_counter()
        raw = self.fetch(query, max_results)
        results = self.parse(raw)[:max_results]
        response = SearchResponse(
            query=query,
            provider=self.name,
            results=results,
            latency_ms=(time.perf_counter() - start) * 1000,
            cost_usd=self.cost_per_search_usd,
        )
        log_search(response)
        return response

    @abstractmethod
    def fetch(self, query: str, max_results: int) -> dict[str, Any]:
        """One API call; returns the provider's JSON. Raises SearchError."""

    @abstractmethod
    def parse(self, raw: dict[str, Any]) -> list[SearchResult]:
        """Provider JSON -> results, best first."""

    def _send(self, request: httpx.Request) -> dict[str, Any]:
        """Send a request and map transport/HTTP failures to SearchError."""
        try:
            response = self._http.send(request)
        except httpx.TimeoutException:
            raise SearchError(self.name, "timed out", retryable=True) from None
        except httpx.TransportError as e:
            raise SearchError(self.name, f"network error: {type(e).__name__}", retryable=True) from None

        try:
            data = response.json()
        except ValueError:
            data = {}
        if response.status_code >= 400:
            detail = _error_detail(data) or response.reason_phrase
            retryable = response.status_code == 429 or response.status_code >= 500
            raise SearchError(self.name, f"HTTP {response.status_code}: {detail}", retryable=retryable)
        return data


def log_search(response: SearchResponse) -> None:
    """One log line per search — raw data for the service comparison doc."""
    cost = f"${response.cost_usd:.4f}" if response.cost_usd is not None else "unknown"
    logger.info(
        "provider=%s latency_ms=%.0f results=%d with_content=%d cost=%s",
        response.provider, response.latency_ms, len(response.results),
        sum(1 for r in response.results if r.content), cost,
    )


def clip(text: str | None, limit: int = MAX_CONTENT_CHARS) -> str | None:
    if not text or not text.strip():
        return None
    text = text.strip()
    return text if len(text) <= limit else text[:limit]


def _error_detail(data: Any) -> str:
    if not isinstance(data, dict):
        return ""
    detail = data.get("error") or data.get("detail") or data.get("message") or ""
    if isinstance(detail, dict):  # Tavily: {"detail": {"error": "..."}}
        detail = detail.get("error") or str(detail)
    return str(detail)
