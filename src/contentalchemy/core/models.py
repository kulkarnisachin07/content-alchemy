"""Shared vocabulary and models for routing and artifacts.

Used by the app (Query Handler, workflow) and by the eval datasets
(`evals/schema.py`), so both always agree on the same intents and steps.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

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



class RouteParams(BaseModel):
    """Parameters the Query Handler may extract. `None` means "not mentioned"."""

    tone: str | None = Field(None, description='e.g. "casual", "formal", "inspirational"')
    audience: str | None = Field(None, description='e.g. "startup founders"')
    keywords: list[str] | None = Field(None, description="SEO keywords the user explicitly asked for")
    word_count: int | None = Field(None, description="Target length when the user gives a number")
    length: Literal["short", "medium", "long"] | None = Field(None, description="Target length when no number is given")
    num_variants: int | None = Field(None, description="Number of alternative versions, e.g. 3 LinkedIn posts")
    n_parts: int | None = Field(None, description="Number of parts in a content series")
    style: str | None = Field(None, description='Image style, e.g. "flat illustration", "photorealistic"')
    aspect_ratio: str | None = Field(None, description='e.g. "16:9", "1:1"')
    platform_target: str | None = Field(None, description='Where an image will be used, e.g. "blog_header", "linkedin"')
    include_stats: bool | None = Field(None, description="True only if the user explicitly asked for data/statistics")
    change_request: str | None = Field(None, description="For refine: short summary of what should change")

    def provided(self) -> dict[str, Any]:
        """Only the parameters that were actually extracted."""
        return self.model_dump(exclude_none=True)


# Parameter names the Query Handler is allowed to extract.
ALLOWED_PARAMS = frozenset(RouteParams.model_fields)


class ArtifactRef(BaseModel):
    """A piece of content that already exists in the session."""

    id: str
    type: ArtifactType
    title: str


class RouteContext(BaseModel):
    """What the router knows besides the new message."""

    prior_messages: list[str] = Field(default_factory=list, description="Earlier user messages, oldest first")
    artifacts: list[ArtifactRef] = Field(default_factory=list)


class RoutePlan(BaseModel):
    """The Query Handler's decision for one user message."""

    intent: Intent
    plan: list[Step] = Field(description="Agents to run, in canonical order; empty for chat/clarify/refuse")
    topic: str | None = Field(None, description="Short topic of the requested content; null when there is none")
    params: RouteParams = Field(default_factory=RouteParams)
    target_artifact_id: str | None = Field(None, description="For refine: id of the artifact to change")
    source_artifact_id: str | None = Field(None, description="Existing artifact used as input, e.g. blog_1 -> LinkedIn post")
    reply: str | None = Field(
        None, description="For chat/clarify/refuse: the message to show the user; null otherwise"
    )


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
