"""LangGraph workflow with stub agents and a fake router LLM — no network calls."""

import threading

import pytest
from fakes import RoutingLLM

from contentalchemy.agents.query_handler import QueryHandler
from contentalchemy.agents.stubs import default_agents
from contentalchemy.core.models import RouteParams, RoutePlan
from contentalchemy.workflow.graph import build_graph
from contentalchemy.workflow.state import (
    Artifact,
    ArtifactVersion,
    ChatMessage,
    merge_artifacts,
    next_artifact_id,
)

ROUTES = {
    "blog on cold brew": RoutePlan(intent="blog", plan=["research", "strategist", "blog"], topic="cold brew"),
    "post about remote work": RoutePlan(intent="linkedin", plan=["linkedin"], topic="remote work"),
    "Hello": RoutePlan(intent="chat", plan=[], reply="Hi! I can research topics and write content."),
    "Research decaf": RoutePlan(intent="research", plan=["research", "strategist"], topic="decaf"),
    "everything on oat milk": RoutePlan(
        intent="multi", plan=["research", "strategist", "blog", "linkedin", "image"], topic="oat milk"),
    "3-part series": RoutePlan(
        intent="series", plan=["research", "strategist", "blog"], topic="micro-SaaS", params=RouteParams(n_parts=3)),
    "3 options": RoutePlan(intent="linkedin", plan=["linkedin"], topic="side projects",
                           params=RouteParams(num_variants=3)),
    "Make it shorter": RoutePlan(intent="refine", plan=["blog"], target_artifact_id="blog_1",
                                 params=RouteParams(change_request="shorter")),
    "Turn this into a LinkedIn post": RoutePlan(intent="linkedin", plan=["linkedin"], source_artifact_id="blog_1"),
}

COLD_BREW_BLOG = Artifact(id="blog_1", type="blog", title="cold brew",
                          versions=[ArtifactVersion(version=1, content="[stub] blog: cold brew")])


def run(message, artifacts=None, earlier=()):
    """One turn through the graph; returns (final state, nodes visited in order)."""
    llm = RoutingLLM(ROUTES)
    graph = build_graph(QueryHandler(llm))
    messages = [ChatMessage(role="user", content=m) for m in (*earlier, message)]
    state = {"messages": messages, "artifacts": artifacts or {}}
    visited = [node for chunk in graph.stream(state, stream_mode="updates") for node in chunk]
    return graph.invoke(state), visited, llm


def reply(state) -> str:
    return state["messages"][-1].content


# --- routing drives which nodes run ----------------------------------------- #

def test_blog_runs_research_strategist_blog_in_order():
    state, visited, _ = run("Write a blog on cold brew")

    assert visited == ["router", "research", "strategist", "blog", "respond"]
    assert state["research"].topic == "cold brew"
    assert state["brief"] is not None
    assert list(state["artifacts"]) == ["blog_1"]
    assert "Created blog_1 (blog): cold brew" in reply(state)


def test_chat_runs_no_agents_and_replies_with_the_router_text():
    state, visited, _ = run("Hello")

    assert visited == ["router", "respond"]
    assert state["artifacts"] == {}
    assert reply(state) == "Hi! I can research topics and write content."


def test_simple_linkedin_post_skips_research():
    state, visited, _ = run("A post about remote work")
    assert visited == ["router", "linkedin", "respond"]
    assert list(state["artifacts"]) == ["linkedin_1"]


def test_research_request_ends_with_a_report_artifact():
    state, visited, _ = run("Research decaf trends")
    assert visited == ["router", "research", "strategist", "respond"]
    assert state["artifacts"]["research_1"].type == "research_report"


def test_multi_format_creates_one_artifact_per_format():
    state, visited, _ = run("Do everything on oat milk")
    assert visited[:3] == ["router", "research", "strategist"]
    assert set(visited[3:6]) == {"blog", "linkedin", "image"}  # parallel: any finishing order
    assert visited[6:] == ["respond"]
    assert set(state["artifacts"]) == {"blog_1", "linkedin_1", "image_1"}
    # reply lists them in a fixed order whatever order the writers finished in
    assert [line.split()[2] for line in reply(state).splitlines()] == ["blog_1", "linkedin_1", "image_1"]
    assert state["pending"] == []


def test_writers_run_in_parallel():
    """Each writer waits until all three have started. Run one after another,
    the first would wait forever (the barrier times out and the test fails)."""
    barrier = threading.Barrier(3, timeout=5)

    def waiting_writer(step):
        stub = default_agents()[step]

        def write(state):
            barrier.wait()
            return stub(state)
        return write

    agents = {step: waiting_writer(step) for step in ("blog", "linkedin", "image")}
    graph = build_graph(QueryHandler(RoutingLLM(ROUTES)), agents=agents)
    state = graph.invoke({"messages": [ChatMessage(role="user", content="Do everything on oat milk")]})
    assert set(state["artifacts"]) == {"blog_1", "linkedin_1", "image_1"}


def test_writers_after_research_see_the_brief():
    seen = {}

    def spy_blog(state):
        seen["brief"] = state.get("brief")
        return default_agents()["blog"](state)

    graph = build_graph(QueryHandler(RoutingLLM(ROUTES)), agents={"blog": spy_blog})
    graph.invoke({"messages": [ChatMessage(role="user", content="Write a blog on cold brew")]})
    assert seen["brief"] is not None and seen["brief"].topic == "cold brew"


def test_series_writes_n_parts_and_variants_write_n_posts():
    series, _, _ = run("A 3-part series on micro-SaaS")
    options, _, _ = run("Give me 3 options for a post")
    assert list(series["artifacts"]) == ["blog_1", "blog_2", "blog_3"]
    assert list(options["artifacts"]) == ["linkedin_1", "linkedin_2", "linkedin_3"]


# --- existing artifacts ----------------------------------------------------- #

def test_refine_adds_a_version_and_keeps_the_original():
    state, visited, _ = run("Make it shorter", artifacts={"blog_1": COLD_BREW_BLOG})

    blog = state["artifacts"]["blog_1"]
    assert visited == ["router", "blog", "respond"]
    assert [v.version for v in blog.versions] == [1, 2]
    assert blog.versions[0].content == "[stub] blog: cold brew"  # v1 untouched
    assert blog.latest.change_request == "shorter"
    assert "Updated to v2: blog_1" in reply(state)


def test_repurpose_creates_a_new_artifact_from_the_source():
    state, _, _ = run("Turn this into a LinkedIn post", artifacts={"blog_1": COLD_BREW_BLOG})

    assert state["artifacts"]["blog_1"] == COLD_BREW_BLOG  # source unchanged
    post = state["artifacts"]["linkedin_1"]
    assert post.title == "cold brew"  # topic falls back to the source's title
    assert "(from blog_1)" in post.latest.content


def test_router_sees_existing_artifacts_and_earlier_messages():
    _, _, llm = run("Make it shorter", artifacts={"blog_1": COLD_BREW_BLOG}, earlier=["Write a blog on cold brew"])
    assert 'blog_1 (blog): "cold brew"' in llm.prompts[0]
    assert "- Write a blog on cold brew" in llm.prompts[0]


def test_router_cost_is_recorded():
    state, _, _ = run("Write a blog on cold brew")
    assert [(u.node, u.cost_usd) for u in state["usage"]] == [("router", pytest.approx(0.001))]


# --- state helpers ---------------------------------------------------------- #

def test_artifact_ids_continue_from_the_highest_number():
    existing = {"blog_1": COLD_BREW_BLOG, "blog_4": COLD_BREW_BLOG.model_copy(update={"id": "blog_4"})}
    assert next_artifact_id(existing, "blog") == "blog_5"
    assert next_artifact_id(existing, "image") == "image_1"
    assert next_artifact_id({}, "research_report") == "research_1"


def test_parallel_artifact_updates_merge_by_id():
    other = COLD_BREW_BLOG.model_copy(update={"id": "linkedin_1", "type": "linkedin_post"})
    assert set(merge_artifacts({"blog_1": COLD_BREW_BLOG}, {"linkedin_1": other})) == {"blog_1", "linkedin_1"}
