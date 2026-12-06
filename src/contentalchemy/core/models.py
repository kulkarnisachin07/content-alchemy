"""Shared vocabulary for routing and artifacts.

Used by the app (Query Handler, workflow) and by the eval datasets
(`evals/schema.py`), so both always agree on the same intents and steps.
"""

from __future__ import annotations

import re
from typing import Literal

Intent = Literal[
    "research",  # research report only
    "blog",      # SEO blog post
    "linkedin",  # LinkedIn post(s)
    "image",     # image only
    "multi",     # two or more formats in one request
    "series",    # multi-part campaign / content series
    "refine",    # change an existing artifact
    "chat",      # small talk / help / off-topic — no content generated
    "clarify",   # request is too vague; router must ask a question
    "refuse",    # harmful / deceptive request (defamation, fake reviews) — decline, generate nothing
]

# Intents that never run an agent: the plan is empty and no artifact is created.
NO_CONTENT_INTENTS = ("chat", "clarify", "refuse")

Step = Literal["research", "strategist", "blog", "linkedin", "image"]

# Canonical execution order. Plans must list steps in this order; the
# blog / linkedin / image steps may later run in parallel.
STEP_ORDER: dict[str, int] = {
    "research": 0,
    "strategist": 1,
    "blog": 2,
    "linkedin": 3,
    "image": 4,
}

ArtifactType = Literal["research_report", "blog", "linkedin_post", "image"]

# Artifact ids follow "<type-prefix>_<n>", e.g. blog_1, linkedin_2.
ARTIFACT_PREFIX: dict[str, str] = {
    "research_report": "research",
    "blog": "blog",
    "linkedin_post": "linkedin",
    "image": "image",
}
ARTIFACT_ID_RE = re.compile(r"^(research|blog|linkedin|image)_\d+$")

# Parameters the Query Handler is allowed to extract.
ALLOWED_PARAMS = {
    "tone",            # e.g. "casual", "formal", "inspirational"
    "audience",        # e.g. "startup founders"
    "keywords",        # list[str] — SEO keywords requested by the user
    "word_count",      # int — approximate target length
    "length",          # "short" | "medium" | "long" when no number is given
    "num_variants",    # int — e.g. 3 LinkedIn post options
    "n_parts",         # int — number of parts in a series
    "style",           # image style, e.g. "flat illustration", "photorealistic"
    "aspect_ratio",    # e.g. "16:9", "1:1"
    "platform_target", # where an image will be used, e.g. "blog_header", "linkedin"
    "include_stats",   # bool — user explicitly asked for data/statistics
    "change_request",  # str — short summary of what a refine should change
}


def check_plan_order(plan: list[str]) -> None:
    """Raise ValueError if a plan repeats a step or lists steps out of order."""
    if len(plan) != len(set(plan)):
        raise ValueError(f"plan has duplicate steps: {plan}")
    if [STEP_ORDER[s] for s in plan] != sorted(STEP_ORDER[s] for s in plan):
        raise ValueError(f"plan steps must be in canonical order {list(STEP_ORDER)}: {plan}")


def check_artifact_id(value: str | None) -> str | None:
    """Raise ValueError unless `value` is None or looks like blog_1 / image_2."""
    if value is not None and not ARTIFACT_ID_RE.match(value):
        raise ValueError(f"artifact id '{value}' must look like blog_1 / linkedin_2 / image_1 / research_1")
    return value
