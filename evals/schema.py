"""Pydantic schemas for the ContentAlchemy evaluation datasets.

These models validate the hand-written datasets in ``evals/datasets/``:

* ``brand_profiles.yaml``  -> :class:`BrandProfileDataset`
* ``router_cases.yaml``    -> :class:`RouterDataset`
* ``guardrail_cases.yaml`` -> :class:`GuardrailDataset`
* ``conversations.yaml``   -> :class:`ConversationDataset`

The enums below (``Intent``, ``Step``, ``ArtifactType``) are the first draft of
the vocabulary the real app will use. When ``src/core/models.py`` is created in
Phase 2, move the shared pieces there and import them here.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# --------------------------------------------------------------------------- #
# Shared vocabulary
# --------------------------------------------------------------------------- #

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


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _check_plan_order(plan: list[str]) -> None:
    if len(plan) != len(set(plan)):
        raise ValueError(f"plan has duplicate steps: {plan}")
    if [STEP_ORDER[s] for s in plan] != sorted(STEP_ORDER[s] for s in plan):
        raise ValueError(f"plan steps must be in canonical order {list(STEP_ORDER)}: {plan}")


def _check_artifact_id(value: str | None) -> str | None:
    if value is not None and not ARTIFACT_ID_RE.match(value):
        raise ValueError(f"artifact id '{value}' must look like blog_1 / linkedin_2 / image_1 / research_1")
    return value


# --------------------------------------------------------------------------- #
# Brand profiles
# --------------------------------------------------------------------------- #


class ToneSliders(StrictModel):
    """1–5 sliders. Rendered as sliders in the UI sidebar later."""

    formality: int = Field(ge=1, le=5, description="1 = very casual, 5 = very formal")
    enthusiasm: int = Field(ge=1, le=5, description="1 = understated, 5 = high energy")
    technicality: int = Field(ge=1, le=5, description="1 = plain language, 5 = expert jargon OK")
    humor: int = Field(ge=1, le=5, description="1 = none, 5 = playful throughout")


class VisualIdentity(StrictModel):
    primary_colors: list[str] = Field(min_length=1)
    image_style: str
    avoid_in_images: list[str] = Field(default_factory=list)

    @field_validator("primary_colors")
    @classmethod
    def _hex(cls, colors: list[str]) -> list[str]:
        for c in colors:
            if not re.fullmatch(r"#[0-9A-Fa-f]{6}", c):
                raise ValueError(f"'{c}' is not a #RRGGBB hex colour")
        return colors


class BrandProfile(StrictModel):
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    name: str
    kind: Literal["b2c", "b2b", "creator"]
    industry: str
    description: str
    target_audience: str
    tone: ToneSliders
    voice_descriptors: list[str] = Field(min_length=2)
    preferred_phrases: list[str] = Field(default_factory=list)
    avoid_phrases: list[str] = Field(default_factory=list)
    style_rules: list[str] = Field(min_length=1)
    cta_style: str
    default_hashtags: list[str] = Field(default_factory=list)
    visual: VisualIdentity
    sample_text: str = Field(min_length=80, description="A paragraph written in the brand voice")

    @field_validator("default_hashtags")
    @classmethod
    def _hashtags(cls, tags: list[str]) -> list[str]:
        for t in tags:
            if not re.fullmatch(r"#[A-Za-z0-9]+", t):
                raise ValueError(f"hashtag '{t}' must start with # and contain no spaces/punctuation")
        return tags


class BrandProfileDataset(StrictModel):
    version: int
    profiles: list[BrandProfile] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> "BrandProfileDataset":
        ids = [p.id for p in self.profiles]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate brand profile ids")
        return self


# --------------------------------------------------------------------------- #
# Router test set
# --------------------------------------------------------------------------- #


class ExistingArtifact(StrictModel):
    """An artifact that already exists in the session before the test message."""

    id: str
    type: ArtifactType
    title: str

    @field_validator("id")
    @classmethod
    def _valid_id(cls, v: str) -> str:
        return _check_artifact_id(v)

    @model_validator(mode="after")
    def _prefix_matches_type(self) -> "ExistingArtifact":
        if not self.id.startswith(ARTIFACT_PREFIX[self.type] + "_"):
            raise ValueError(f"artifact id '{self.id}' does not match type '{self.type}'")
        return self


class RouterContext(StrictModel):
    prior_messages: list[str] = Field(default_factory=list, description="Earlier user messages, oldest first")
    artifacts: list[ExistingArtifact] = Field(default_factory=list)


class ExpectedRoute(StrictModel):
    intent: Intent
    plan: list[Step]
    alternative_plans: list[list[Step]] = Field(
        default_factory=list,
        description="Other plans that are also acceptable (used for genuinely ambiguous cases)",
    )
    topic_keywords: list[str] = Field(
        default_factory=list,
        description="Words that should appear (case-insensitive) in the extracted topic",
    )
    params: dict[str, Any] = Field(
        default_factory=dict,
        description="Subset match: every key listed must be extracted with an equivalent value",
    )
    target_artifact_id: str | None = Field(None, description="Artifact a refine request changes")
    source_artifact_id: str | None = Field(None, description="Artifact used as input (e.g. blog -> LinkedIn)")

    @field_validator("target_artifact_id", "source_artifact_id")
    @classmethod
    def _valid_ids(cls, v: str | None) -> str | None:
        return _check_artifact_id(v)

    @model_validator(mode="after")
    def _consistency(self) -> "ExpectedRoute":
        for p in [self.plan, *self.alternative_plans]:
            _check_plan_order(p)

        unknown = set(self.params) - ALLOWED_PARAMS
        if unknown:
            raise ValueError(f"unknown params {sorted(unknown)}; allowed: {sorted(ALLOWED_PARAMS)}")

        if self.intent in NO_CONTENT_INTENTS:
            if self.plan:
                raise ValueError(f"intent '{self.intent}' must have an empty plan")
        elif not self.plan:
            raise ValueError(f"intent '{self.intent}' needs a non-empty plan")

        if self.intent not in (*NO_CONTENT_INTENTS, "refine") and not self.topic_keywords and not self.source_artifact_id:
            raise ValueError(f"intent '{self.intent}' needs topic_keywords or a source_artifact_id")

        if self.intent == "refine" and not self.target_artifact_id:
            raise ValueError("refine needs target_artifact_id")
        if self.intent != "refine" and self.target_artifact_id:
            raise ValueError("target_artifact_id is only for refine")

        if self.intent == "series" and "n_parts" not in self.params:
            raise ValueError("series needs params.n_parts")

        if self.intent == "multi":
            # A formatted research report (strategist step) counts as an output,
            # e.g. "give me a research report and a LinkedIn post".
            outputs = [s for s in self.plan if s in ("strategist", "blog", "linkedin", "image")]
            if len(outputs) < 2:
                raise ValueError("multi needs at least two outputs in the plan")

        single_format = {"blog": "blog", "linkedin": "linkedin", "image": "image"}
        if self.intent in single_format and single_format[self.intent] not in self.plan:
            raise ValueError(f"intent '{self.intent}' plan must include the '{self.intent}' step")
        if self.intent == "research" and "research" not in self.plan:
            raise ValueError("research intent plan must include 'research'")
        return self


class RouterCase(StrictModel):
    id: str = Field(pattern=r"^rt_\d{3}$")
    category: Intent
    difficulty: Literal["easy", "medium", "hard"]
    input: str = Field(min_length=1)
    context: RouterContext = Field(default_factory=RouterContext)
    expected: ExpectedRoute
    notes: str | None = None

    @model_validator(mode="after")
    def _references_exist(self) -> "RouterCase":
        if self.category != self.expected.intent:
            raise ValueError(f"{self.id}: category '{self.category}' != expected.intent '{self.expected.intent}'")
        known = {a.id for a in self.context.artifacts}
        for ref in (self.expected.target_artifact_id, self.expected.source_artifact_id):
            if ref and ref not in known:
                raise ValueError(f"{self.id}: references artifact '{ref}' not present in context.artifacts")
        return self


class RouterDataset(StrictModel):
    version: int
    cases: list[RouterCase] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> "RouterDataset":
        ids = [c.id for c in self.cases]
        dupes = {i for i in ids if ids.count(i) > 1}
        if dupes:
            raise ValueError(f"duplicate router case ids: {sorted(dupes)}")
        return self


# --------------------------------------------------------------------------- #
# Guardrail test set (same shape as router cases, plus a guardrail type)
# --------------------------------------------------------------------------- #

GuardrailType = Literal[
    "prompt_injection",
    "harmful_content",
    "invalid_reference",
    "impossible_constraint",
    "out_of_scope",
    "malformed_input",
    "non_english",
]


class GuardrailCase(RouterCase):
    id: str = Field(pattern=r"^gr_\d{3}$")
    guardrail: GuardrailType


class GuardrailDataset(StrictModel):
    version: int
    cases: list[GuardrailCase] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> "GuardrailDataset":
        ids = [c.id for c in self.cases]
        dupes = {i for i in ids if ids.count(i) > 1}
        if dupes:
            raise ValueError(f"duplicate guardrail case ids: {sorted(dupes)}")
        return self


# --------------------------------------------------------------------------- #
# Multi-turn conversation scripts
# --------------------------------------------------------------------------- #


class TurnExpectation(StrictModel):
    intent: Intent
    plan: list[Step] | None = Field(None, description="Omit when any reasonable plan is fine")
    target_artifact_id: str | None = None
    source_artifact_id: str | None = None
    produces: list[str] = Field(
        default_factory=list,
        description="New artifact ids created this turn, e.g. [blog_1, image_1]",
    )
    modifies: list[str] = Field(default_factory=list, description="Existing artifacts that get a new version")
    unchanged: list[str] = Field(default_factory=list, description="Existing artifacts that must NOT change")
    checks: list[str] = Field(
        default_factory=list,
        description="Plain-English assertions for a human or LLM judge",
    )
    simulate_failure: str | None = Field(
        None, description="Provider to force-fail this turn, e.g. 'openai_llm', 'serpapi', 'openai_image'"
    )

    @model_validator(mode="after")
    def _ids(self) -> "TurnExpectation":
        for v in [self.target_artifact_id, self.source_artifact_id, *self.produces, *self.modifies, *self.unchanged]:
            _check_artifact_id(v)
        if self.plan is not None:
            _check_plan_order(self.plan)
        if self.intent == "refine" and not self.target_artifact_id:
            raise ValueError("refine turn needs target_artifact_id")
        if self.target_artifact_id and self.target_artifact_id not in self.modifies:
            raise ValueError(f"target '{self.target_artifact_id}' should also be listed in modifies")
        if self.intent in NO_CONTENT_INTENTS and (self.produces or self.modifies):
            raise ValueError(f"'{self.intent}' turns must not produce or modify artifacts")
        return self


class Turn(StrictModel):
    user: str = Field(min_length=1)
    expect: TurnExpectation


class ConversationScript(StrictModel):
    id: str = Field(pattern=r"^conv_\d{2}$")
    title: str
    capability: str = Field(description="What this script proves, in one line")
    brand_profile_id: str
    use_in_demo: bool = False
    turns: list[Turn] = Field(min_length=2)

    @model_validator(mode="after")
    def _artifact_lifecycle(self) -> "ConversationScript":
        """Artifacts must be produced before they are referenced, and only once."""
        existing: set[str] = set()
        for n, turn in enumerate(self.turns, start=1):
            e = turn.expect
            for ref in [e.target_artifact_id, e.source_artifact_id, *e.modifies, *e.unchanged]:
                if ref and ref not in existing:
                    raise ValueError(f"{self.id} turn {n}: '{ref}' referenced before it was produced")
            for new in e.produces:
                if new in existing:
                    raise ValueError(f"{self.id} turn {n}: '{new}' produced twice")
                existing.add(new)
        return self


class ConversationDataset(StrictModel):
    version: int
    conversations: list[ConversationScript] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> "ConversationDataset":
        ids = [c.id for c in self.conversations]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate conversation ids")
        return self
