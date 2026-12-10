"""Brand profiles: loading, prompt text, session persistence and use by each agent — no network calls."""

import pytest

from contentalchemy.agents import blog_writer, content_strategist, image_generator, linkedin_writer
from contentalchemy.agents.query_handler import QueryHandler
from contentalchemy.core.brand import get_brand, load_brands, visual_guide, writer_guide
from contentalchemy.core.models import RouteParams, RoutePlan
from contentalchemy.workflow.session import ChatSession
from contentalchemy.workflow.state import ChatMessage, ContentBrief
from fakes import RoutingLLM

BRANDS = "evals/datasets/brand_profiles.yaml"


@pytest.fixture
def brewly():
    return get_brand("brewly", BRANDS)


def test_eval_profiles_load(brewly):
    assert set(load_brands(BRANDS)) == {"brewly", "tallyforge", "ship_it_sundays"}
    assert brewly.default_hashtags[0] == "#Brewly"
    assert get_brand("none", BRANDS) is None and get_brand(None, BRANDS) is None
    with pytest.raises(KeyError, match="unknown brand 'acme'"):
        get_brand("acme", BRANDS)


def test_writer_and_visual_guides(brewly):
    guide = writer_guide(brewly)
    for expected in ("Brand: Brewly", "very casual, energetic", "Never use: 'artisanal'",
                     "Sample of the brand voice", "never invent products, prices, offers"):
        assert expected in guide, expected
    assert "Warm, natural-light lifestyle photography" in visual_guide(brewly)
    assert writer_guide(None) == "" and visual_guide(None) == ""


def test_brand_is_saved_with_the_session_and_can_be_switched(brewly, tmp_path):
    router = RoutingLLM({"Hi": RoutePlan(intent="chat", plan=[], reply="Hello!"),
                         "Again": RoutePlan(intent="chat", plan=[], reply="Hello again!")})
    db = tmp_path / "s.sqlite"
    session = ChatSession.persistent(QueryHandler(router), db, thread_id="t1")
    session.set_brand(brewly)
    assert session.brand.id == "brewly"       # visible before the first message
    session.send("Hi")
    session.close()

    resumed = ChatSession.persistent(QueryHandler(router), db, thread_id="t1")
    assert resumed.brand.id == "brewly"        # kept across restarts
    resumed.set_brand(None)
    resumed.send("Again")
    assert resumed.brand is None and resumed.state["brand"] is None
    resumed.close()


def state(route, brewly, brief=None, message="Write about cold brew"):
    return {"route": route, "brand": brewly, "brief": brief, "research": None, "artifacts": {},
            "messages": [ChatMessage(role="user", content=message)]}


def test_strategist_uses_brand_audience_and_voice_unless_the_user_stated_them(brewly):
    draft = content_strategist.BriefDraft(angle="a", audience="model audience", tone="model tone", key_messages=[],
                                          outline=[], primary_keyword="k", secondary_keywords=[], cta="c",
                                          parts=[], content_ideas=[])
    route = RoutePlan(intent="blog", plan=["research", "strategist", "blog"], topic="cold brew")
    brief = content_strategist.finalise(draft, "cold brew", route, None, brewly)
    assert brief.audience == brewly.target_audience and brief.tone == "warm, playful, curious, unpretentious"

    stated = route.model_copy(update={"params": RouteParams(audience="baristas", tone="formal")})
    brief = content_strategist.finalise(draft, "cold brew", stated, None, brewly)
    assert (brief.audience, brief.tone) == ("baristas", "formal")
    assert "Brand: Brewly" in content_strategist.build_prompt("t", "r", route, None, None, brewly)


def test_blog_prompt_has_the_brand_and_its_banned_phrases_are_flagged(brewly):
    route = RoutePlan(intent="blog", plan=["research", "strategist", "blog"], topic="cold brew")
    job = blog_writer.plan_jobs(state(route, brewly, ContentBrief(topic="cold brew", angle="a")))[0]
    assert "Write in this brand's voice:" in blog_writer.build_prompt(job)
    assert blog_writer.brand_phrase_problems("An Artisanal brew to elevate your experience.", brewly) == [
        'brand avoids "artisanal"', 'brand avoids "elevate your experience"']


def test_linkedin_always_carries_the_brand_hashtag_first(brewly):
    assert linkedin_writer.with_brand_hashtag(["#Coffee", "#A", "#B", "#C", "#D"], brewly) == \
        ["#Brewly", "#Coffee", "#A", "#B", "#C"]
    assert linkedin_writer.with_brand_hashtag(["#brewly", "#Coffee"], brewly) == ["#Brewly", "#Coffee"]
    route = RoutePlan(intent="linkedin", plan=["linkedin"], topic="cold brew")
    job = linkedin_writer.plan_jobs(state(route, brewly))[0]
    assert "Include the brand hashtag #Brewly." in linkedin_writer.build_prompt(job)


def test_image_uses_brand_visual_style_unless_the_user_named_one(brewly):
    route = RoutePlan(intent="image", plan=["image"], topic="cold brew")
    job = image_generator.plan_jobs(state(route, brewly))[0]
    assert "Brand visual style (Brewly)" in image_generator.build_prompt(job)

    styled = route.model_copy(update={"params": RouteParams(style="flat illustration")})
    prompt = image_generator.build_prompt(image_generator.plan_jobs(state(styled, brewly))[0])
    assert "Style (follow exactly): flat illustration" in prompt and "Brand palette: #6F4E37" in prompt

    final = image_generator.finalise_prompt("A mug.", "", brewly)
    assert "Avoid: stock-photo smiles, plastic cups." in final and final.endswith(image_generator.NO_TEXT)
