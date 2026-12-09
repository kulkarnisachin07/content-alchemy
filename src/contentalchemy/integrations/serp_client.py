"""SerpAPI (Google results) implementation of `SearchProvider`.

Returns titles, links and snippets only; page text is fetched separately
(step D2). Docs: https://serpapi.com/search-api
"""

from __future__ import annotations

from typing import Any

import httpx

from contentalchemy.core.config import Settings, get_settings
from contentalchemy.integrations.base import ProviderNotConfiguredError
from contentalchemy.integrations.search import DEFAULT_TIMEOUT_S, SearchError, SearchProvider, SearchResult

ENDPOINT = "https://serpapi.com/search.json"
NO_RESULTS = "hasn't returned any results"  # SerpAPI reports an empty search as an "error" with HTTP 200


class SerpAPIClient(SearchProvider):
    name = "serpapi"
    # Estimate at the entry paid plan (about $75 for 5,000 searches); the free tier costs nothing.
    # Check https://serpapi.com/pricing — this only feeds cost estimates in logs and docs.
    cost_per_search_usd = 0.015

    def __init__(self, settings: Settings | None = None, http: httpx.Client | None = None,
                 timeout_s: float = DEFAULT_TIMEOUT_S):
        settings = settings or get_settings()
        key = settings.serpapi_api_key.get_secret_value().strip() if settings.serpapi_api_key else ""
        if not key:
            raise ProviderNotConfiguredError("SERPAPI_API_KEY is not set")
        self._key = key
        super().__init__(http, timeout_s)

    def fetch(self, query: str, max_results: int) -> dict[str, Any]:
        params = {"engine": "google", "q": query, "num": max_results, "api_key": self._key}
        data = self._send(httpx.Request("GET", ENDPOINT, params=params))
        error = data.get("error")
        if error and NO_RESULTS not in error:
            raise SearchError(self.name, error, retryable=False)
        return data

    def parse(self, raw: dict[str, Any]) -> list[SearchResult]:
        results = []
        for item in raw.get("organic_results", []):
            if not item.get("link") or not item.get("title"):
                continue
            results.append(SearchResult(
                title=item["title"],
                url=item["link"],
                snippet=item.get("snippet", ""),
                published=item.get("date"),
            ))
        return results
