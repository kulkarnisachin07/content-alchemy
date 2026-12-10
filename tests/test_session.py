"""ChatSession: multi-turn memory through the checkpointer — no network calls."""

import pytest
from fakes import RoutingLLM

from contentalchemy.agents.query_handler import QueryHandler
from contentalchemy.core.models import RouteParams, RoutePlan
from contentalchemy.workflow.session import ChatSession, list_sessions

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


# --- saved sessions (SQLite) ------------------------------------------------- #

def persistent(db, thread_id=None):
    llm = RoutingLLM(ROUTES)
    return ChatSession.persistent(QueryHandler(llm), db, thread_id=thread_id), llm


@pytest.mark.filterwarnings("error")  # saved models must load back without serializer warnings
def test_session_resumes_after_restart(tmp_path):
    db = tmp_path / "sessions.sqlite"
    first, _ = persistent(db)
    first.send("Write a blog on cold brew")
    thread_id = first.thread_id
    first.close()  # "quit the CLI"

    resumed, llm = persistent(db, thread_id)  # new graph, new connection, same file
    assert not resumed.is_new
    assert list(resumed.artifacts) == ["blog_1"]
    assert [m.content for m in resumed.state["messages"]][0] == "Write a blog on cold brew"

    turn = resumed.send("Make it shorter")  # "it" must resolve from the saved session
    assert turn.route.target_artifact_id == "blog_1"
    assert 'blog_1 (blog): "cold brew"' in llm.prompts[-1]
    assert [v.version for v in resumed.artifacts["blog_1"].versions] == [1, 2]
    resumed.close()


def test_unknown_thread_starts_empty_and_other_threads_are_untouched(tmp_path):
    db = tmp_path / "sessions.sqlite"
    first, _ = persistent(db, "cold-brew")
    first.send("Write a blog on cold brew")
    first.close()

    fresh, _ = persistent(db, "something-else")
    assert fresh.is_new and fresh.artifacts == {}
    fresh.send("Hello")
    fresh.close()

    again, _ = persistent(db, "cold-brew")
    assert list(again.artifacts) == ["blog_1"]
    again.close()


def test_saved_sessions_are_listed_newest_first(tmp_path):
    db = tmp_path / "sessions.sqlite"
    assert list_sessions(db) == []  # no file yet

    older, _ = persistent(db, "older")
    older.send("Write a blog on cold brew")
    older.send("Make it shorter")
    newer, _ = persistent(db, "newer")
    newer.send("Hello")
    older.close(), newer.close()

    sessions = list_sessions(db)
    assert [s.thread_id for s in sessions] == ["newer", "older"]
    assert (sessions[1].turns, sessions[1].artifacts, sessions[1].last_message) == (2, 1, "Make it shorter")
    assert (sessions[0].turns, sessions[0].artifacts) == (1, 0)


def test_save_edit_adds_a_version_and_keeps_memory():
    session, _ = new_session()
    session.send("Write a blog on cold brew")
    before = session.artifacts["blog_1"]

    edited = session.save_edit("blog_1", "# My own words\n\nShort.")

    assert [v.version for v in edited.versions] == [1, 2]
    stored = session.artifacts["blog_1"]
    assert stored.latest.content == "# My own words\n\nShort."
    assert stored.latest.change_request == "edited by hand"
    assert stored.versions[0].content == before.latest.content
    # the next turn still works and still sees the artifact
    turn = session.send("Make it shorter")
    assert turn.route.target_artifact_id == "blog_1"
    assert session.artifacts["blog_1"].latest.version == 3


def test_save_edit_drops_reports_of_the_old_text_and_ignores_no_change():
    session, _ = new_session()
    session.send("Write a blog on cold brew")
    artifact = session.artifacts["blog_1"]
    meta = {"quality": {"score": 8}, "seo": {}, "report": {}, "sources": [{"title": "t", "url": "u"}]}
    session.graph.update_state(session._config, {"artifacts": {"blog_1": artifact.with_new_version("x", None, meta)}},
                               as_node="respond")

    assert session.save_edit("blog_1", "x").latest.version == 2  # unchanged text: no new version
    edited = session.save_edit("blog_1", "y")
    assert edited.latest.metadata == {"sources": [{"title": "t", "url": "u"}]}


def test_save_edit_unknown_artifact():
    session, _ = new_session()
    with pytest.raises(KeyError):
        session.save_edit("blog_9", "x")
