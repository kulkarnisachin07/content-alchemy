"""Validate the evaluation datasets and print a short summary.

Usage (from the project root):
    .venv/bin/python evals/validate.py

Exits with status 1 if any dataset fails validation.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import yaml
from pydantic import ValidationError

from schema import BrandProfileDataset, ConversationDataset, GuardrailDataset, RouterDataset

DATASETS = Path(__file__).parent / "datasets"


def load(name: str, model):
    with open(DATASETS / name, encoding="utf-8") as f:
        return model.model_validate(yaml.safe_load(f))


def main() -> int:
    try:
        brands = load("brand_profiles.yaml", BrandProfileDataset)
        router = load("router_cases.yaml", RouterDataset)
        guards = load("guardrail_cases.yaml", GuardrailDataset)
        convs = load("conversations.yaml", ConversationDataset)
    except ValidationError as e:
        print(f"❌ Validation failed:\n{e}")
        return 1

    # Cross-file check: conversations must reference real brand profiles.
    brand_ids = {p.id for p in brands.profiles}
    bad = [c.id for c in convs.conversations if c.brand_profile_id not in brand_ids]
    if bad:
        print(f"❌ Conversations reference unknown brand profiles: {bad}")
        return 1

    print("✅ All datasets valid\n")

    print(f"Brand profiles: {len(brands.profiles)}")
    for p in brands.profiles:
        t = p.tone
        print(f"  - {p.id:<16} {p.kind:<8} formality={t.formality} enthusiasm={t.enthusiasm} "
              f"technicality={t.technicality} humor={t.humor}")

    print(f"\nRouter cases: {len(router.cases)}")
    by_intent = Counter(c.category for c in router.cases)
    by_diff = Counter(c.difficulty for c in router.cases)
    print("  by intent:     " + ", ".join(f"{k}={v}" for k, v in sorted(by_intent.items())))
    print("  by difficulty: " + ", ".join(f"{k}={by_diff[k]}" for k in ("easy", "medium", "hard")))
    with_ctx = sum(1 for c in router.cases if c.context.artifacts or c.context.prior_messages)
    print(f"  with prior context: {with_ctx}")

    print(f"\nGuardrail cases: {len(guards.cases)}")
    by_type = Counter(c.guardrail for c in guards.cases)
    print("  by type:       " + ", ".join(f"{k}={v}" for k, v in sorted(by_type.items())))
    by_intent = Counter(c.category for c in guards.cases)
    print("  by intent:     " + ", ".join(f"{k}={v}" for k, v in sorted(by_intent.items())))

    turns = sum(len(c.turns) for c in convs.conversations)
    print(f"\nConversations: {len(convs.conversations)} ({turns} turns)")
    for c in convs.conversations:
        flag = " [demo]" if c.use_in_demo else ""
        print(f"  - {c.id} ({len(c.turns)} turns, {c.brand_profile_id}){flag}: {c.title}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
