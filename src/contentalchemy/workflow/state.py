"""Shared LangGraph state and the artifact model.

Two kinds of fields:

* Session fields (messages, artifacts, usage) live for the whole conversation.
* Turn fields (route, pending, research, brief, changed) are reset by the
  router node at the start of every user message.

Fields written by several nodes, possibly in parallel, have a reducer that
says how updates combine (e.g. artifacts are merged by id).
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pydantic import BaseModel, Field

from contentalchemy.core.brand import BrandProfile, ToneSliders, VisualIdentity
from contentalchemy.core.models import ARTIFACT_PREFIX, ArtifactRef, ArtifactType, RouteParams, RoutePlan, Step


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ArtifactVersion(BaseModel):
    version: int
    content: str
    change_request: str | None = None  # what the user asked to change (None for v1)
    # Writer-specific extras (plain JSON values only, so the checkpointer can store them),
    # e.g. a blog's SEO metadata, measurements and cited sources.
    metadata: dict[str, Any] = Field(default_factory=dict)


class Artifact(BaseModel):
    """A piece of content. Refining it adds a version; nothing is overwritten."""

    id: str
    type: ArtifactType
    title: str
    versions: list[ArtifactVersion] = Field(min_length=1)

    @property
    def latest(self) -> ArtifactVersion:
        return self.versions[-1]

    def as_ref(self) -> ArtifactRef:
        """What the router sees: id, type and title, not the content."""
        return ArtifactRef(id=self.id, type=self.type, title=self.title)

    def with_new_version(self, content: str, change_request: str | None,
                         metadata: dict[str, Any] | None = None) -> Artifact:
        version = ArtifactVersion(version=self.latest.version + 1, content=content,
                                  change_request=change_request, metadata=metadata or {})
        return self.model_copy(update={"versions": [*self.versions, version]})


class Source(BaseModel):
    title: str
    url: str
    snippet: str = ""
    published: str | None = None
    read_page: bool = False  # True if research read the page text, False if only the search snippet


class KeyPoint(BaseModel):
    text: str
    sources: list[int] = Field(description="Numbers of the sources that support this point, e.g. [1, 3]")


class Statistic(BaseModel):
    text: str = Field(description="One figure with its context, numbers copied exactly from the source")
    sources: list[int] = Field(description="Numbers of the sources that contain this figure")


class ResearchReport(BaseModel):
    """Output of the research step. Citations are 1-based numbers into `sources`."""

    topic: str
    summary: str  # Markdown with [n] citations
    key_points: list[KeyPoint] = Field(default_factory=list)
    stats: list[Statistic] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    queries: list[str] = Field(default_factory=list)  # the web searches that were run
    notes: list[str] = Field(default_factory=list)    # failed searches, claims removed by the fact check

    def to_markdown(self) -> str:
        lines = [f"# Research: {self.topic}", "", "## Summary", self.summary]
        if self.key_points:
            lines += ["", "## Key points", *(f"- {p.text} {cite(p.sources)}" for p in self.key_points)]
        if self.stats:
            lines += ["", "## Statistics", *(f"- {s.text} {cite(s.sources)}" for s in self.stats)]
        if self.sources:
            lines += ["", "## Sources"]
            for n, s in enumerate(self.sources, 1):
                extras = [x for x in (s.published, None if s.read_page else "snippet only") if x]
                lines.append(f"{n}. [{s.title}]({s.url})" + (f" ({', '.join(extras)})" if extras else ""))
        if self.notes:
            lines += ["", "## Research notes", *(f"- {note}" for note in self.notes)]
        return "\n".join(lines)


def cite(numbers: list[int]) -> str:
    return "[" + ", ".join(map(str, numbers)) + "]" if numbers else ""


class SeriesPart(BaseModel):
    """One part of a content series, planned so parts don't repeat each other."""

    number: int
    title: str
    angle: str
    outline: list[str] = Field(default_factory=list)
    bridge: str = ""  # how this part leads into the next one (empty for the last part)


class ContentBrief(BaseModel):
    """Output of the strategist step: the shared plan every writer follows.

    Key messages carry the research's [n] citations, so writers can cite the same sources."""

    topic: str
    angle: str
    audience: str = ""
    tone: str = ""
    key_messages: list[str] = Field(default_factory=list)
    outline: list[str] = Field(default_factory=list)
    primary_keyword: str = ""
    secondary_keywords: list[str] = Field(default_factory=list)
    cta: str = ""
    parts: list[SeriesPart] = Field(default_factory=list)       # series only
    content_ideas: list[str] = Field(default_factory=list)      # research requests: what to make from it

    def to_markdown(self) -> str:
        lines = [f"# Brief: {self.topic}", "", f"**Angle:** {self.angle}"]
        for label, value in (("Audience", self.audience), ("Tone", self.tone), ("CTA", self.cta)):
            if value:
                lines.append(f"**{label}:** {value}")
        if self.primary_keyword:
            secondary = f" (also: {', '.join(self.secondary_keywords)})" if self.secondary_keywords else ""
            lines.append(f"**Keywords:** {self.primary_keyword}{secondary}")
        if self.key_messages:
            lines += ["", "## Key messages", *(f"- {m}" for m in self.key_messages)]
        if self.outline:
            lines += ["", "## Outline", *(f"{n}. {h}" for n, h in enumerate(self.outline, 1))]
        for part in self.parts:
            lines += ["", f"## Part {part.number}: {part.title}", f"*{part.angle}*",
                      *(f"- {h}" for h in part.outline)]
            if part.bridge:
                lines.append(f"→ Next: {part.bridge}")
        if self.content_ideas:
            lines += ["", "## Content ideas", *(f"- {idea}" for idea in self.content_ideas)]
        return "\n".join(lines)


class UsageEntry(BaseModel):
    """One node's LLM spend, for the cost counter and the service comparison doc."""

    node: str
    cost_usd: float | None = None
    latency_ms: float = 0.0


# --------------------------------------------------------------------------- #
# Reducers
# --------------------------------------------------------------------------- #


def merge_artifacts(left: dict[str, Artifact], right: dict[str, Artifact]) -> dict[str, Artifact]:
    """Parallel writers each return only the artifacts they touched."""
    return {**left, **right}


def extend_or_reset(left: list[str], right: list[str] | None) -> list[str]:
    """Append ids; the router sends None to start a fresh list for the new turn."""
    return [] if right is None else [*left, *right]


class ContentState(TypedDict, total=False):
    # session
    messages: Annotated[list[ChatMessage], operator.add]
    artifacts: Annotated[dict[str, Artifact], merge_artifacts]
    usage: Annotated[list[UsageEntry], operator.add]
    brand: BrandProfile | None  # who we write as; None = neutral voice. Set by the session, kept across turns.
    # turn
    route: RoutePlan
    pending: list[Step]  # plan steps not run yet; the dispatcher routes to pending[0]
    research: ResearchReport | None
    brief: ContentBrief | None
    changed: Annotated[list[str], extend_or_reset]  # artifact ids created or updated this turn
    notices: Annotated[list[str], extend_or_reset]  # problems to tell the user this turn ("image failed: ...")


# --------------------------------------------------------------------------- #
# Artifact helpers
# --------------------------------------------------------------------------- #


def next_artifact_id(artifacts: dict[str, Artifact], artifact_type: ArtifactType) -> str:
    """blog_1, blog_2, ... numbering continues from the highest existing id."""
    prefix = ARTIFACT_PREFIX[artifact_type]
    taken = [int(i.rsplit("_", 1)[1]) for i in artifacts if i.startswith(prefix + "_")]
    return f"{prefix}_{max(taken, default=0) + 1}"


def new_artifact(artifacts: dict[str, Artifact], artifact_type: ArtifactType, title: str, content: str,
                 metadata: dict[str, Any] | None = None) -> Artifact:
    return Artifact(
        id=next_artifact_id(artifacts, artifact_type),
        type=artifact_type,
        title=title,
        versions=[ArtifactVersion(version=1, content=content, metadata=metadata or {})],
    )


# --------------------------------------------------------------------------- #
# Checkpoint serialization
# --------------------------------------------------------------------------- #

# Every model stored in ContentState, nested ones included. The checkpointer
# only rebuilds types on this list; LangGraph warns about unlisted types today
# and will refuse them in a future version. Add new state models here.
CHECKPOINT_TYPES: list[type[BaseModel]] = [
    ChatMessage, Artifact, ArtifactVersion, ResearchReport, Source, KeyPoint, Statistic, ContentBrief, SeriesPart,
    UsageEntry, RoutePlan, RouteParams, BrandProfile, ToneSliders, VisualIdentity,
]


def checkpoint_serializer() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_TYPES)
