"""Route one message with the real Query Handler (one or two live LLM calls).

Usage:
  .venv/bin/python scripts/route.py "Write a LinkedIn post about remote work"
  .venv/bin/python scripts/route.py "Make it shorter" --artifact "blog_1:blog:Cold Brew Guide"
  .venv/bin/python scripts/route.py "Now an image for it" --prior "Write a blog on cold brew" \\
      --artifact "blog_1:blog:Cold Brew Guide"

--artifact is id:type:title (type = research_report | blog | linkedin_post | image); repeatable.
"""

import argparse
import sys

from contentalchemy.agents.query_handler import QueryHandler
from contentalchemy.core.models import ArtifactRef, RouteContext
from contentalchemy.integrations.base import ProviderNotConfiguredError
from contentalchemy.integrations.openai_client import OpenAIClient


def parse_artifact(value: str) -> ArtifactRef:
    artifact_id, artifact_type, title = value.split(":", 2)
    return ArtifactRef(id=artifact_id, type=artifact_type, title=title)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("message")
    parser.add_argument("--artifact", action="append", default=[], type=parse_artifact)
    parser.add_argument("--prior", action="append", default=[], help="an earlier user message; repeatable")
    args = parser.parse_args()

    try:
        handler = QueryHandler(OpenAIClient())
    except ProviderNotConfiguredError as e:
        sys.exit(f"❌ {e}. Copy .env.example to .env and add your key.")

    result = handler.route(args.message, RouteContext(prior_messages=args.prior, artifacts=args.artifact))
    route = result.route

    print(f"\nintent:  {route.intent}")
    print(f"plan:    {route.plan}")
    print(f"topic:   {route.topic}")
    print(f"params:  {route.params.provided()}")
    if route.target_artifact_id:
        print(f"target:  {route.target_artifact_id}")
    if route.source_artifact_id:
        print(f"source:  {route.source_artifact_id}")
    if route.reply:
        print(f"reply:   {route.reply}")

    cost = f"${result.cost_usd:.5f}" if result.cost_usd is not None else "unknown"
    print(f"\nattempts={result.attempts}  fell_back={result.fell_back}  "
          f"latency={result.latency_ms:.0f}ms  cost={cost}")
    if result.problems:
        print("problems:", *result.problems, sep="\n  - ")


if __name__ == "__main__":
    main()
