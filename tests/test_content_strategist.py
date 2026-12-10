"""Content Strategist with a scripted LLM — no network calls."""

import pytest

from contentalchemy.agents.content_strategist import BriefDraft, ContentStrategist, PartDraft, build_prompt
from contentalchemy.agents.query_handler import QueryHandler
from contentalchemy.core.models import RouteParams, RoutePlan
from contentalchemy.integrations.base import LLMClient, StructuredResponse
from contentalchemy.workflow.session import ChatSession
from contentalchemy.workflow.state import (
    Artifact,
    ArtifactVersion,
    ChatMessage,
    KeyPoint,
    ResearchReport,
    Source,
)
from fakes import RoutingLLM


class BriefLLM(LLMClient):
    provider = "fake"

    def __init__(self, draft: BriefDraft):
        self.draft = draft
        self.prompts: list[str] = []

    def complete(self, prompt, system=None, temperature=None):
        raise NotImplementedError

    def complete_structured(self, prompt, schema, system=None, temperature=None):
        assert schema is BriefDraft
        self.prompts.append(prompt)
        return StructuredResponse[schema](text="", parsed=self.draft, provider="fake", model="fake",
                                          input_tokens=500, output_tokens=200, latency_ms=5.0, cost_usd=0.003)


def part(n):
    # Models often repeat the number in the title ("Part 2: ..."); the strategist strips it.
    return PartDraft(title=f"Part {n}: Part title {n}", angle=f"angle {n}", outline=["A", "B"], bridge=f"leads to {n + 1}")


DRAFT = BriefDraft(
    angle="Small teams win with focused AI use",
    audience="marketers",
    tone="practical",
    key_messages=["AI adoption is growing [1]", "Drafts are faster [2, 7]", "Quality needs review [9]",
                  "62% of teams use AI daily [1]"],  # 62 is not in the research: dropped
    outline=["Why now", "Where AI helps", "Risks", "Next steps"],
    primary_keyword="ai content marketing",
    secondary_keywords=["AI marketing tools", "ai content marketing", "b2b ai"],
    cta="Audit one workflow this week",
    parts=[part(1), part(2), part(3), part(4)],
    content_ideas=["Blog: 5 AI workflows", "LinkedIn: poll on AI use", "Checklist: AI review steps"],
)

RESEARCH = ResearchReport(
    topic="AI in marketing",
    summary="AI adoption is growing. [1] Teams save 3 hours a week. [2]",
    key_points=[KeyPoint(text="Adoption is growing.", sources=[1])],
    sources=[Source(title="S1", url="https://s1.test"), Source(title="S2", url="https://s2.test")],
    notes=["a note"],
)


def state(route, research=RESEARCH, artifacts=None, message="Research AI in marketing"):
    return {"route": route, "research": research, "artifacts": artifacts or {},
            "messages": [ChatMessage(role="user", content=message)]}


def run(route, draft=DRAFT, **kwargs):
    llm = BriefLLM(draft)
    return ContentStrategist(llm)(state(route, **kwargs)), llm


BLOG = RoutePlan(intent="blog", plan=["research", "strategist", "blog"], topic="AI in marketing")


def test_brief_from_the_draft_with_invalid_citations_removed():
    update, _ = run(BLOG)
    brief = update["brief"]

    assert brief.angle == "Small teams win with focused AI use"
    assert brief.key_messages == ["AI adoption is growing [1]", "Drafts are faster [2]", "Quality needs review"]
    assert brief.secondary_keywords == ["AI marketing tools", "b2b ai"]  # duplicate of primary dropped
    assert brief.parts == [] and brief.content_ideas == []  # not a series, not a research request
    assert "artifacts" not in update
    assert update["usage"][0].node == "strategist" and update["usage"][0].cost_usd == 0.003


def test_what_the_user_stated_wins():
    route = BLOG.model_copy(update={"params": RouteParams(
        audience="startup founders", tone="casual", keywords=["ai copywriting", "AI marketing tools"])})
    update, llm = run(route)
    brief = update["brief"]

    assert brief.audience == "startup founders" and brief.tone == "casual"
    assert brief.primary_keyword == "ai copywriting"
    assert brief.secondary_keywords == ["AI marketing tools", "ai content marketing", "b2b ai"]
    assert "Stated by the user (follow exactly): tone: casual; audience: startup founders" in llm.prompts[0]


@pytest.mark.parametrize("n_parts, planned, titles", [
    (3, 4, ["Part title 1", "Part title 2", "Part title 3"]),           # extra part dropped
    (3, 2, ["Part title 1", "Part title 2", "AI in marketing (part 3)"]),  # missing part added
])
def test_series_gets_exactly_n_parts_and_last_has_no_bridge(n_parts, planned, titles):
    route = RoutePlan(intent="series", plan=["research", "strategist", "blog"], topic="AI in marketing",
                      params=RouteParams(n_parts=n_parts))
    update, llm = run(route, DRAFT.model_copy(update={"parts": [part(i) for i in range(1, planned + 1)]}))
    parts = update["brief"].parts

    assert [p.title for p in parts] == titles
    assert [p.number for p in parts] == [1, 2, 3]
    assert parts[0].bridge == "leads to 2" and parts[-1].bridge == ""
    assert "plan a 3-part series of: SEO blog post" in llm.prompts[0]


def test_research_request_writes_report_with_content_ideas_before_sources():
    route = RoutePlan(intent="research", plan=["research", "strategist"], topic="AI in marketing")
    update, _ = run(route)
    artifact = update["artifacts"]["research_1"]
    body = artifact.latest.content

    assert update["changed"] == ["research_1"] and artifact.title == "Research: AI in marketing"
    assert body.index("## Content ideas") < body.index("## Sources") < body.index("## Research notes")
    assert [s["url"] for s in artifact.latest.metadata["sources"]] == [s.url for s in RESEARCH.sources]
    assert "- LinkedIn: poll on AI use" in body
    assert update["brief"].content_ideas == DRAFT.content_ideas


def test_prompt_without_research_forbids_facts_and_includes_source_artifact():
    blog = Artifact(id="blog_1", type="blog", title="Cold brew guide",
                    versions=[ArtifactVersion(version=1, content="Cold brew steeps for 12 hours.")])
    route = RoutePlan(intent="multi", plan=["strategist", "linkedin", "image"], source_artifact_id="blog_1")
    prompt = build_prompt("Cold brew guide", "turn it into a post and image", route, None, blog)

    assert "No research was run" in prompt
    assert "Existing blog to build on (blog_1: Cold brew guide)" in prompt and "12 hours" in prompt
    assert "brief for: LinkedIn post, image" in prompt


def test_series_through_the_graph_names_artifacts_after_the_parts():
    router = RoutingLLM({"3-part": RoutePlan(
        intent="series", plan=["research", "strategist", "blog"], topic="micro-SaaS",
        params=RouteParams(n_parts=3))})
    session = ChatSession.in_memory(QueryHandler(router), agents={"strategist": ContentStrategist(BriefLLM(DRAFT))})
    turn = session.send("Create a 3-part blog series on micro-SaaS")

    assert turn.steps == ["router", "research", "strategist", "blog", "respond"]
    assert [session.artifacts[f"blog_{i}"].title for i in (1, 2, 3)] == ["Part title 1", "Part title 2", "Part title 3"]
    assert session.state["brief"].angle == DRAFT.angle
    assert turn.cost_usd == pytest.approx(0.001 + 0.003)


def test_key_message_with_a_figure_from_the_research_is_kept():
    draft = DRAFT.model_copy(update={"key_messages": ["Teams save 3 hours a week [2]", "Teams save 30 hours [2]"]})
    update, _ = run(BLOG, draft)
    assert update["brief"].key_messages == ["Teams save 3 hours a week [2]"]
