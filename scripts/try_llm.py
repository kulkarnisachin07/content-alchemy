"""Make ONE live call to OpenAI and print the reply with its usage.

Usage:  .venv/bin/python scripts/try_llm.py "Say hello in five words"
Needs OPENAI_API_KEY in .env. Costs a fraction of a cent.
"""

import logging
import sys

from contentalchemy.integrations.base import ProviderNotConfiguredError
from contentalchemy.integrations.openai_client import OpenAIClient


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    prompt = " ".join(sys.argv[1:]) or "Say hello in five words."
    try:
        client = OpenAIClient()
    except ProviderNotConfiguredError as e:
        sys.exit(f"❌ {e}. Copy .env.example to .env and add your key.")
    response = client.complete(prompt)
    print(f"\n{response.text}\n")
    cost = f"${response.cost_usd:.6f}" if response.cost_usd is not None else "unknown"
    print(f"model={response.model}  tokens={response.input_tokens}+{response.output_tokens}  "
          f"latency={response.latency_ms:.0f}ms  cost={cost}")


if __name__ == "__main__":
    main()
