"""Blog writer with a scripted LLM — no network calls."""

import pytest

from contentalchemy.agents.blog_writer import BlogDraft, BlogWriter, FaqItem, build_prompt, plan_jobs, research_facts
from contentalchemy.agents.query_handler import QueryHandler
from contentalchemy.core.models import RouteParams, RoutePlan
from contentalchemy.integrations.base import LLMClient, StructuredResponse
from contentalchemy.workflow.session import ChatSession
from contentalchemy.workflow.state import (
    Artifact,
    ArtifactVersion,
    ChatMessage,
    ContentBrief,
    KeyPoint,
    ResearchReport,
    SeriesPart,
    Source,
    Statistic,
)
from fakes import RoutingLLM


class DraftLLM(LLMClient):
    """Returns a draft titled after the prompt's working title (if any); records prompts."""

    provider = "fake"

    def __init__(self, draft):
        self.draft = draft
        self.prompts: list[str] = []

    def complete(self, prompt, system=None, temperature=None):
        raise NotImplementedError

    def complete_structured(self, prompt, schema, system=None, temperature=None):
        self.prompts.append(prompt)
        draft = self.draft
        if "Working title: " in prompt:
            draft = draft.model_copy(update={"title": prompt.split("Working title: ")[1].splitlines()[0]})
        return StructuredResponse[schema](text="", parsed=draft, provider="fake", model="fake",
                                          input_tokens=1500, output_tokens=1200, latency_ms=8.0, cost_usd=0.001)


BODY = """# A stray H1 the model shouldn't write

Cold brew coffee is booming [1]. Sales grew 17% last year [2] and 45% of drinkers prefer it [9].

## Why cold brew coffee is growing
Younger buyers want smoother drinks [1, 2]. The market may reach $8.36 billion.

## What it means for cafés
Offer it year-round.

## Next steps
Start with one recipe.

## Sources
1. something the model made up
"""

DRAFT = BlogDraft(
    title="Cold Brew Coffee Is Booming",
    meta_title="Cold brew coffee is booming: what cafés should know about the trend now",  # 71 chars
    meta_description="Cold brew coffee sales are growing fast.",
    body=BODY,
    faq=[FaqItem(question="Is cold brew stronger?", answer="Often, yes."), FaqItem(question=" ", answer="x")],
    internal_links=["cold brew recipe -> our recipe page", " "],
)

RESEARCH = ResearchReport(
    topic="cold brew", summary="Cold brew is growing. [1]",
    key_points=[KeyPoint(text="Young buyers prefer it.", sources=[1])],
    stats=[Statistic(text="Sales grew 17% in 2025", sources=[2])],
    sources=[Source(title="Market report", url="https://m.test"), Source(title="Survey", url="https://s.test"),
             Source(title="Unused", url="https://u.test")],
)
BRIEF = ContentBrief(topic="cold brew", angle="Cafés should sell cold brew all year", audience="café owners",
                     tone="practical", key_messages=["Cold brew is growing [1]"], outline=["Why", "What", "Next"],
                     primary_keyword="cold brew coffee", secondary_keywords=["cold brew sales"], cta="Add one recipe")
BLOG_ROUTE = RoutePlan(intent="blog", plan=["research", "strategist", "blog"], topic="cold brew",
                       params=RouteParams(length="short"))


def state(route=BLOG_ROUTE, research=RESEARCH, brief=BRIEF, artifacts=None, message="Write a blog on cold brew"):
    return {"route": route, "research": research, "brief": brief, "artifacts": artifacts or {},
            "messages": [ChatMessage(role="user", content=message)]}


def write(st, draft=DRAFT):
    llm = DraftLLM(draft)
    return BlogWriter(llm)(st), llm


def test_new_post_is_assembled_and_checked_in_code():
    update, llm = write(state())
    blog = update["artifacts"]["blog_1"]
    content, meta = blog.latest.content, blog.latest.metadata

    assert update["changed"] == ["blog_1"] and blog.title == "Cold Brew Coffee Is Booming"
    assert content.startswith("# Cold Brew Coffee Is Booming\n\nCold brew coffee is booming [1].")
    assert "stray H1" not in content and "made up" not in content
    assert "prefer it." in content and "[9]" not in content            # invalid citation removed
    assert "## FAQ\n\n### Is cold brew stronger?\nOften, yes." in content
    assert content.rstrip().endswith("## Sources\n- [1] [Market report](https://m.test)\n"
                                     "- [2] [Survey](https://s.test)")  # only cited sources, numbers kept
    assert len(meta["meta_title"]) <= 60 and meta["slug"] == "cold-brew-coffee-is-booming"
    assert meta["primary_keyword"] == "cold brew coffee" and meta["cited"] == [1, 2]
    assert meta["internal_links"] == ["cold brew recipe -> our recipe page"]
    assert meta["seo"]["target_words"] == 600
    problems = "\n".join(meta["seo"]["problems"])
    assert "figure not found in the research: 45%" in problems
    assert "$8.36 billion" in problems and "17%" not in problems
    assert update["usage"][0].node == "blog" and update["usage"][0].cost_usd == 0.001

    prompt = llm.prompts[0]
    for expected in ("Angle: Cafés should sell cold brew all year", "Audience: café owners",
                     "Primary keyword: cold brew coffee", "[3] Unused (https://u.test)",
                     "Length: about 600 words", "Outline (one ## section each):\n- Why"):
        assert expected in prompt, expected


def test_series_writes_one_post_per_part_with_series_context():
    brief = BRIEF.model_copy(update={"parts": [
        SeriesPart(number=1, title="Validate the idea", angle="a1", outline=["x"], bridge="then build"),
        SeriesPart(number=2, title="Build the MVP", angle="a2", outline=["y"])]})
    route = RoutePlan(intent="series", plan=["research", "strategist", "blog"], topic="micro-SaaS",
                      params=RouteParams(n_parts=2))
    update, llm = write(state(route=route, brief=brief))

    assert [a.title for a in update["artifacts"].values()] == ["Validate the idea", "Build the MVP"]
    assert update["changed"] == ["blog_1", "blog_2"]
    assert update["usage"][0].cost_usd == pytest.approx(0.002)
    part1 = next(p for p in llm.prompts if "Working title: Validate the idea" in p)
    assert "part 1 of a 2-part series" in part1 and "part 2: Build the MVP" in part1
    assert "leads into the next part: then build" in part1


def existing_blog():
    meta = {"sources": [{"title": "Old", "url": "https://old.test"}], "primary_keyword": "cold brew coffee",
            "secondary_keywords": []}
    content = "# Old title\n\nCold brew is good [1].\n\n## Sources\n- [1] [Old](https://old.test)\n"
    return Artifact(id="blog_1", type="blog", title="Old title",
                    versions=[ArtifactVersion(version=1, content=content, metadata=meta)])


def test_refine_adds_a_version_and_numbers_new_sources_after_old_ones():
    route = RoutePlan(intent="refine", plan=["research", "blog"], target_artifact_id="blog_1",
                      params=RouteParams(change_request="add the latest sales figures"))
    update, llm = write(state(route=route, brief=None, artifacts={"blog_1": existing_blog()}))
    blog = update["artifacts"]["blog_1"]

    assert [v.version for v in blog.versions] == [1, 2]
    assert blog.latest.change_request == "add the latest sales figures"
    assert blog.versions[0].content.startswith("# Old title")  # v1 untouched
    prompt = llm.prompts[0]
    assert "Task: revise the post below. Change requested: add the latest sales figures" in prompt
    assert "[1] Old (https://old.test)\n[2] Market report" in prompt  # new research numbered after
    assert "Sales grew 17% in 2025 [3]" in prompt
    assert "Current post:" in prompt and "## Sources" not in prompt.split("Current post:")[1]
    assert blog.latest.metadata["seo"]["target_words"] is None


def test_refine_of_a_non_blog_target_does_nothing():
    post = Artifact(id="linkedin_1", type="linkedin_post", title="t",
                    versions=[ArtifactVersion(version=1, content="c")])
    route = RoutePlan(intent="refine", plan=["blog"], target_artifact_id="linkedin_1")
    assert plan_jobs(state(route=route, artifacts={"linkedin_1": post})) == []


def test_without_research_the_prompt_forbids_figures():
    route = RoutePlan(intent="multi", plan=["blog", "image"], topic="team rituals")
    jobs = plan_jobs(state(route=route, research=None, brief=None))
    prompt = build_prompt(jobs[0])
    assert "No research was run: give no statistics" in prompt and "Sources (cite" not in prompt
    assert jobs[0].target_words == 900


def test_research_facts_shift_citations_once():
    text = research_facts(RESEARCH, offset=2)
    assert "Cold brew is growing. [3]" in text and "Young buyers prefer it. [3]" in text
    assert "Sales grew 17% in 2025 [4]" in text


def test_blog_through_the_graph():
    router = RoutingLLM({"blog on cold brew": BLOG_ROUTE})
    session = ChatSession.in_memory(QueryHandler(router), agents={"blog": BlogWriter(DraftLLM(DRAFT))})
    turn = session.send("Write a blog on cold brew")

    assert turn.steps == ["router", "research", "strategist", "blog", "respond"]
    assert session.artifacts["blog_1"].latest.metadata["slug"] == "cold-brew-coffee-is-booming"
    assert "Created blog_1 (blog): Cold Brew Coffee Is Booming" in turn.reply


def test_refine_without_new_research_accepts_figures_already_in_the_post():
    blog = existing_blog()
    blog = blog.model_copy(update={"versions": [blog.latest.model_copy(update={
        "content": "# Old title\n\nSales grew 45% [1].\n\n## Sources\n- [1] [Old](https://old.test)\n"})]})
    route = RoutePlan(intent="refine", plan=["blog"], target_artifact_id="blog_1",
                      params=RouteParams(change_request="more casual"))
    draft = DRAFT.model_copy(update={"body": "Sales grew a whopping 45% [1]! Maybe 60% next year."})
    update, _ = write(state(route=route, research=None, brief=None, artifacts={"blog_1": blog}), draft)
    problems = update["artifacts"]["blog_1"].latest.metadata["seo"]["problems"]
    assert "figure not found in the research: 60%" in problems
    assert not any("45%" in p for p in problems)
