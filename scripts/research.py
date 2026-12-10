"""Run the research agent once (live LLM + search calls) and print the report.

Usage:
  .venv/bin/python scripts/research.py "AI in B2B marketing"
  .venv/bin/python scripts/research.py "cold brew market" --provider tavily --stats
  .venv/bin/python scripts/research.py "remote work trends" --audience "HR leaders" -v   # -v: log each call
  .venv/bin/python scripts/research.py "AI in B2B marketing" --mode full                  # more sources, 2 LLM calls

Lite mode (default, RESEARCH_MODE in .env): 1 LLM call, 2 searches. Full: 2 LLM calls, 3 searches.
"""

import argparse
import logging
import sys

from contentalchemy.agents.research_agent import MODES, SEARCH_PROVIDERS, make_research_agent
from contentalchemy.integrations.base import ProviderNotConfiguredError


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("topic")
    parser.add_argument("--request", help="the user's full message (default: 'Research <topic>')")
    parser.add_argument("--provider", choices=SEARCH_PROVIDERS, default="serpapi")
    parser.add_argument("--mode", choices=list(MODES), help="lite or full (default: RESEARCH_MODE from .env)")
    parser.add_argument("--audience")
    parser.add_argument("--stats", action="store_true", help="the user asked for data/statistics")
    parser.add_argument("-v", "--verbose", action="store_true", help="log every LLM call, search and page fetch")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="  · %(name)s %(message)s")

    try:
        agent = make_research_agent(args.provider, mode=args.mode)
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


if __name__ == "__main__":
    sys.exit(main())
