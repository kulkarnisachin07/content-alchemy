"""The Streamlit app renders and runs a turn end to end — stub agents, fake LLM, temp DB, no network."""

from pathlib import Path

import pytest
from fakes import RoutingLLM

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from contentalchemy.agents.query_handler import QueryHandler  # noqa: E402
from contentalchemy.core.config import get_settings  # noqa: E402
from contentalchemy.core.models import RouteParams, RoutePlan  # noqa: E402
from contentalchemy.workflow import factory  # noqa: E402

APP = str(Path(__file__).parents[1] / "src/contentalchemy/web_app/streamlit_app.py")
ROUTES = {
    "blog on cold brew": RoutePlan(intent="blog", plan=["research", "strategist", "blog"], topic="cold brew"),
    "Make blog_1 shorter": RoutePlan(intent="refine", plan=["blog"], target_artifact_id="blog_1",
                                     params=RouteParams(change_request="shorter")),
}


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("SESSIONS_DB", str(tmp_path / "sessions.sqlite"))
    monkeypatch.setenv("DEFAULT_BRAND", "")
    get_settings.cache_clear()
    monkeypatch.setattr(factory, "build_components",
                        lambda search, quality: factory.Components(QueryHandler(RoutingLLM(ROUTES)), {}, None))
    at = AppTest.from_file(APP, default_timeout=30)
    yield at
    get_settings.cache_clear()


def test_empty_session_renders(app):
    app.run()
    assert not app.exception
    assert [t.label for t in app.tabs][:3] == ["💬 Chat", "📚 Content (0)", "🔎 Research"]
    assert len(app.button) >= 3  # new session + starter suggestions


def test_turn_creates_artifact_and_dashboard_shows_it(app):
    app.run()
    app.chat_input[0].set_value("Write a blog on cold brew").run()
    assert not app.exception
    assert app.tabs[1].label == "📚 Content (1)"
    assert any("cold brew" in m.value for m in app.markdown)
    assert any(b.label.startswith("Make blog_1 shorter") for b in app.button)  # follow-up chips

    # edit: save a hand edit as v2
    area = next(t for t in app.text_area if t.key.startswith("edit_blog_1"))
    area.set_value("# Mine\n\nShort.").run()
    next(b for b in app.button if b.key and b.key.startswith("save_edit_blog_1")).click().run()
    assert not app.exception
    assert app.session_state.chat.artifacts["blog_1"].latest.version == 2


def test_no_in_app_warnings_on_a_fresh_page(app):
    app.run()
    assert [w.value for w in app.warning] == []  # e.g. Streamlit deprecation notices


def test_follow_up_button_sends_the_message(app):
    app.run()
    app.chat_input[0].set_value("Write a blog on cold brew").run()
    next(b for b in app.button if b.label.startswith("Make blog_1 shorter")).click().run()
    assert not app.exception
    assert app.session_state.chat.artifacts["blog_1"].latest.version == 2
    assert app.session_state.last_turn.startswith("refine")


def test_page_renders_with_a_brand_and_brand_can_change(app, monkeypatch):
    monkeypatch.setenv("DEFAULT_BRAND", "brewly")
    get_settings.cache_clear()
    app.run()
    assert not app.exception
    assert app.session_state.chat.brand.id == "brewly"
    assert any(c.value.startswith("Audience:") for c in app.caption)

    brand_box = next(s for s in app.selectbox if s.label == "Brand voice")
    brand_box.set_value("tallyforge").run()
    assert not app.exception
    assert app.session_state.chat.brand.id == "tallyforge"


def _shows_cost(at) -> bool:
    texts = [c.value for c in at.caption] + [m.label for m in at.metric]
    return any("$" in t or "cost" in t.lower() for t in texts)


def test_costs_hidden_by_default(app, monkeypatch):
    monkeypatch.delenv("SHOW_COSTS", raising=False)
    app.run()
    app.chat_input[0].set_value("Write a blog on cold brew").run()
    assert not app.exception
    assert not _shows_cost(app)
    assert any("blog" in c.value for c in app.caption)  # the turn caption is still there, without cost


def test_costs_shown_with_setting(app, monkeypatch):
    monkeypatch.setenv("SHOW_COSTS", "true")
    get_settings.cache_clear()
    app.run()
    app.chat_input[0].set_value("Write a blog on cold brew").run()
    assert not app.exception
    assert _shows_cost(app)
