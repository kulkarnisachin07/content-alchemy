"""Record real search responses as test fixtures (live calls: 1 search per provider).

Usage:
  .venv/bin/python scripts/record_search_fixtures.py
  .venv/bin/python scripts/record_search_fixtures.py --query "cold brew coffee market trends"

Writes tests/fixtures/search/<provider>.json. Responses are trimmed (fewer
results, shorter page text) to keep the repo small, and a file is never
written if the API key appears anywhere in it.
"""

import argparse
import json
import sys
from pathlib import Path

from contentalchemy.core.config import get_settings
from contentalchemy.integrations.serp_client import SerpAPIClient
from contentalchemy.integrations.tavily_client import TavilyClient

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "search"
MAX_RESULTS = 5
KEEP_PAGE_CHARS = 2_000
# search_metadata is left out: it links to the account's SerpAPI search archive.
SERP_KEYS = ("search_parameters", "search_information", "organic_results")
SERP_RESULT_KEYS = ("position", "title", "link", "displayed_link", "snippet", "date", "source")  # drop favicons etc.


def trim_serpapi(raw: dict) -> dict:
    trimmed = {k: raw[k] for k in SERP_KEYS if k in raw}
    trimmed["organic_results"] = [
        {k: item[k] for k in SERP_RESULT_KEYS if k in item} for item in raw.get("organic_results", [])[:MAX_RESULTS]
    ]
    return trimmed


def trim_tavily(raw: dict) -> dict:
    trimmed = {k: v for k, v in raw.items() if k != "request_id"}
    trimmed["results"] = []
    for item in raw.get("results", [])[:MAX_RESULTS]:
        item = dict(item)
        if item.get("raw_content"):
            item["raw_content"] = item["raw_content"][:KEEP_PAGE_CHARS]
        trimmed["results"].append(item)
    return trimmed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--query", default="cold brew coffee market trends")
    args = parser.parse_args()

    settings = get_settings()
    secrets = [s.get_secret_value() for s in (settings.serpapi_api_key, settings.tavily_api_key) if s]
    OUT.mkdir(parents=True, exist_ok=True)

    for client, trim in ((SerpAPIClient(), trim_serpapi), (TavilyClient(), trim_tavily)):
        raw = trim(client.fetch(args.query, MAX_RESULTS))
        text = json.dumps(raw, indent=2, ensure_ascii=False)
        if any(secret and secret in text for secret in secrets):
            print(f"❌ {client.name}: response contains an API key — not saved")
            return 1
        path = OUT / f"{client.name}.json"
        path.write_text(text + "\n", encoding="utf-8")
        print(f"✅ {client.name}: {len(client.parse(raw))} results -> {path.relative_to(Path.cwd())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
