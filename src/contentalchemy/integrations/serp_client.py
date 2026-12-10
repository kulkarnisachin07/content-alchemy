"""SerpAPI (Google results) implementation of `SearchProvider`.

Returns titles, links and snippets only; page text is fetched separately
(step D2). Docs: https://serpapi.com/search-api
"""

from __future__ import annotations

from typing import Any
from urllib.parse import parse_qs, urlsplit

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
            url = real_url(item.get("link") or "")
            if not url or not item.get("title"):
                continue
            results.append(SearchResult(
                title=item["title"],
                url=url,
                snippet=item.get("snippet", ""),
                published=item.get("date"),
            ))
        return results


def real_url(link: str) -> str | None:
    """SerpAPI sometimes gives a Google redirect (google.com/url?q=... or /goto?url=...) instead of
    the page itself. Return the page URL inside it, or None when there isn't one (an opaque token):
    Google answers those with 403, and the link would be useless as a citation."""
    parts = urlsplit(link)
    host = parts.netloc.lower().removeprefix("www.")
    if not (host.startswith("google.") and parts.path in ("/url", "/goto")):
        return link
    query = parse_qs(parts.query)
    for key in ("url", "q"):
        target = (query.get(key) or [""])[0]
        if target.startswith(("http://", "https://")):
            return target
    return None
