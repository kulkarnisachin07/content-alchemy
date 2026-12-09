"""Run one live web search with a provider and print the results.

Usage:
  .venv/bin/python scripts/search.py "cold brew market trends"
  .venv/bin/python scripts/search.py "cold brew market trends" --provider tavily -n 3
  .venv/bin/python scripts/search.py "cold brew market trends" --fetch    # also download SerpAPI's pages
"""

import argparse
import sys

from contentalchemy.integrations.base import ProviderNotConfiguredError
from contentalchemy.integrations.page_fetcher import PageFetcher
from contentalchemy.integrations.search import SearchError
from contentalchemy.integrations.serp_client import SerpAPIClient
from contentalchemy.integrations.tavily_client import TavilyClient

PROVIDERS = {"serpapi": SerpAPIClient, "tavily": TavilyClient}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query")
    parser.add_argument("--provider", choices=list(PROVIDERS), default="serpapi")
    parser.add_argument("-n", type=int, default=5, help="number of results (default 5)")
    parser.add_argument("--fetch", action="store_true", help="download pages that came without text")
    args = parser.parse_args()

    try:
        response = PROVIDERS[args.provider]().search(args.query, max_results=args.n)
    except ProviderNotConfiguredError as e:
        print(f"❌ {e}. Add it to .env.")
        return 1
    except SearchError as e:
        print(f"❌ {e} (retryable: {e.retryable})")
        return 1

    results = response.results
    if args.fetch:
        results = PageFetcher().fill_content(results)

    for i, r in enumerate(results, 1):
        page = f"{len(r.content):,} chars of page text" if r.content else "no page text"
        date = f" · {r.published}" if r.published else ""
        print(f"\n[{i}] {r.title}{date}\n    {r.url}\n    {r.snippet[:160]}\n    ({page})")
    cost = f"${response.cost_usd:.3f}" if response.cost_usd is not None else "unknown"
    print(f"\n{response.provider}: {len(results)} results in {response.latency_ms:.0f}ms, "
          f"est. {cost} at paid rates; page text for {sum(1 for r in results if r.content)}/{len(results)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
