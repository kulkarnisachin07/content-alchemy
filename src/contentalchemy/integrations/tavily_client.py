"""Tavily implementation of `SearchProvider`.

Built for AI agents: results come with cleaned page text (`raw_content`),
so no separate page fetch is needed. Docs: https://docs.tavily.com
"""

from __future__ import annotations

from typing import Any

import httpx

from contentalchemy.core.config import Settings, get_settings
from contentalchemy.integrations.base import ProviderNotConfiguredError
from contentalchemy.integrations.search import DEFAULT_TIMEOUT_S, SearchProvider, SearchResult, clip

ENDPOINT = "https://api.tavily.com/search"


class TavilyClient(SearchProvider):
    name = "tavily"
    # A basic search uses 1 credit; estimate at the pay-as-you-go rate (about $0.008/credit).
    # The free tier covers 1,000 credits a month. Check https://tavily.com/pricing.
    cost_per_search_usd = 0.008

    def __init__(self, settings: Settings | None = None, http: httpx.Client | None = None,
                 timeout_s: float = DEFAULT_TIMEOUT_S):
        settings = settings or get_settings()
        key = settings.tavily_api_key.get_secret_value().strip() if settings.tavily_api_key else ""
        if not key:
            raise ProviderNotConfiguredError("TAVILY_API_KEY is not set")
        self._key = key
        super().__init__(http, timeout_s)

    def fetch(self, query: str, max_results: int) -> dict[str, Any]:
        body = {
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",      # 1 credit; "advanced" costs 2
            "include_raw_content": True,  # full page text, so no separate fetch step
        }
        request = httpx.Request("POST", ENDPOINT, json=body, headers={"Authorization": f"Bearer {self._key}"})
        return self._send(request)

    def parse(self, raw: dict[str, Any]) -> list[SearchResult]:
        results = []
        for item in raw.get("results", []):
            if not item.get("url") or not item.get("title"):
                continue
            results.append(SearchResult(
                title=item["title"],
                url=item["url"],
                snippet=item.get("content") or "",
                content=clip(item.get("raw_content")),
                published=item.get("published_date"),
            ))
        return results
