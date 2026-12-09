"""ChatSession: multi-turn memory through the checkpointer — no network calls."""

import pytest
from fakes import RoutingLLM

from contentalchemy.agents.query_handler import QueryHandler
from contentalchemy.core.models import RouteParams, RoutePlan
from contentalchemy.workflow.session import ChatSession

ROUTES = {
    "blog on cold brew": RoutePlan(intent="blog", plan=["research", "strategist", "blog"], topic="cold brew"),
    "Make it shorter": RoutePlan(intent="refine", plan=["blog"], target_artifact_id="blog_1",
                                 params=RouteParams(change_request="shorter")),
    "Hello": RoutePlan(intent="chat", plan=[], reply="Hi there!"),
}


def new_session():
    llm = RoutingLLM(ROUTES)
    return ChatSession.in_memory(QueryHandler(llm)), llm


def test_one_turn_reports_steps_reply_and_cost():
    session, _ = new_session()
    seen = []
    turn = session.send("Write a blog on cold brew", on_step=seen.append)

    assert turn.steps == ["router", "research", "strategist", "blog", "respond"]
    assert seen == turn.steps  # callback fires per node, in order
    assert turn.route.intent == "blog"
    assert turn.changed == ["blog_1"]
    assert turn.reply == "- Created blog_1 (blog): cold brew"
    assert turn.cost_usd == pytest.approx(0.001)


@pytest.mark.filterwarnings("error")  # checkpoint must not warn about unregistered types
def test_second_turn_remembers_artifacts_and_messages():
    session, llm = new_session()
    session.send("Write a blog on cold brew")
    turn = session.send("Make it shorter")

    assert turn.steps == ["router", "blog", "respond"]
    assert [v.version for v in session.artifacts["blog_1"].versions] == [1, 2]
    assert 'blog_1 (blog): "cold brew"' in llm.prompts[-1]           # router saw the artifact
    assert "- Write a blog on cold brew" in llm.prompts[-1]          # and the earlier message
    assert [m.role for m in session.state["messages"]] == ["user", "assistant", "user", "assistant"]


def test_turn_fields_are_reset_but_cost_is_per_turn():
    session, _ = new_session()
    session.send("Write a blog on cold brew")
    turn = session.send("Hello")

    assert turn.changed == []                     # nothing touched this turn
    assert session.state["research"] is None      # last turn's research is cleared
    assert turn.cost_usd == pytest.approx(0.001)  # this turn only, not the session total
    assert len(session.state["usage"]) == 2


def test_threads_do_not_share_memory():
    first, _ = new_session()
    first.send("Write a blog on cold brew")
    other = type(first)(first.graph)  # same graph and checkpointer, new thread id

    assert other.thread_id != first.thread_id
    assert other.artifacts == {}
    assert "blog_1" in first.artifacts
