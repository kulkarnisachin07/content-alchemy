"""Run the research agent once (live LLM + search calls) and print the report.

Usage:
  .venv/bin/python scripts/research.py "AI in B2B marketing"
  .venv/bin/python scripts/research.py "cold brew market" --provider tavily --stats
  .venv/bin/python scripts/research.py "remote work trends" --audience "HR leaders" -v   # -v: log each call
  .venv/bin/python scripts/research.py "AI in B2B marketing" --mode full                  # more sources, 2 LLM calls

  .venv/bin/python scripts/research.py "AI in B2B marketing" --no-cache                    # search again
  .venv/bin/python scripts/research.py --clear-cache

Lite mode (default, RESEARCH_MODE in .env): 1 LLM call, 2 searches. Full: 2 LLM calls, 3 searches.
Searches and pages are cached for SEARCH_CACHE_HOURS (default 24), so a repeat costs only the LLM call.
"""

import argparse
import logging
import sys

from contentalchemy.agents.research_agent import MODES, SEARCH_PROVIDERS, make_research_agent
from contentalchemy.core.config import get_settings
from contentalchemy.integrations.base import ProviderNotConfiguredError


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("topic", nargs="?")
    parser.add_argument("--request", help="the user's full message (default: 'Research <topic>')")
    parser.add_argument("--provider", choices=SEARCH_PROVIDERS, default="serpapi")
    parser.add_argument("--mode", choices=list(MODES), help="lite or full (default: RESEARCH_MODE from .env)")
    parser.add_argument("--audience")
    parser.add_argument("--stats", action="store_true", help="the user asked for data/statistics")
    parser.add_argument("-v", "--verbose", action="store_true", help="log every LLM call, search and page fetch")
    parser.add_argument("--no-cache", action="store_true", help="skip the cache: search and download everything again")
    parser.add_argument("--clear-cache", action="store_true", help="empty the search cache and exit")
    args = parser.parse_args()
    if args.clear_cache:
        return clear_cache()
    if not args.topic:
        parser.error("a topic is required")
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="  · %(name)s %(message)s")

    try:
        agent = make_research_agent(args.provider, mode=args.mode, cache=not args.no_cache)
    except ProviderNotConfiguredError as e:
        print(f"❌ {e}. Add it to .env.")
        return 1

    report, cost, latency_ms = agent.research(
        args.topic, args.request or f"Research {args.topic}", args.audience, args.stats
    )
    print(report.to_markdown())
    print("\n---\nSearch queries: " + "; ".join(report.queries))
    read = sum(s.read_page for s in report.sources)
    llm_cost = f"${cost:.4f}" if cost is not None else "unknown"
    print(f"{len(report.sources)} sources ({read} with page text), {len(report.key_points)} key points, "
          f"{len(report.stats)} stats kept, {len(report.notes)} notes. "
          f"{latency_ms / 1000:.1f}s, LLM cost {llm_cost} (search cost not included)")
    return 0


def clear_cache() -> int:
    from contentalchemy.integrations.search_cache import SearchCache

    db = get_settings().search_cache_db
    cache = SearchCache(db)
    before = cache.stats()
    cache.clear()
    cache.close()
    print(f"Cleared {before['searches']} searches and {before['pages']} pages from {db}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
