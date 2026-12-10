"""QueryHandler tests with a scripted fake LLM — no network calls."""

import pytest

from contentalchemy.agents.query_handler import (
    FALLBACK_REPLY,
    QueryHandler,
    build_user_prompt,
    find_problems,
)
from contentalchemy.core.models import ArtifactRef, RouteContext, RouteParams, RoutePlan
from contentalchemy.integrations.base import LLMClient, StructuredOutputError, StructuredResponse


class FakeLLM(LLMClient):
    """Returns pre-scripted answers in order; an Exception in the script is raised."""

    provider = "fake"

    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts = []
        self.temperatures = []

    def complete(self, prompt, system=None):
        raise NotImplementedError

    def complete_structured(self, prompt, schema, system=None, temperature=None):
        self.prompts.append(prompt)
        self.temperatures.append(temperature)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return StructuredResponse[schema](
            text="", parsed=answer, provider="fake", model="fake",
            input_tokens=100, output_tokens=20, latency_ms=5.0, cost_usd=0.001,
        )


BLOG_CONTEXT = RouteContext(artifacts=[ArtifactRef(id="blog_1", type="blog", title="Cold Brew Guide")])


def blog_route(**overrides) -> RoutePlan:
    fields = {"intent": "blog", "plan": ["research", "strategist", "blog"], "topic": "cold brew"}
    return RoutePlan(**(fields | overrides))


# --- happy path ------------------------------------------------------------- #

def test_valid_route_is_returned_on_first_attempt():
    result = QueryHandler(FakeLLM(blog_route())).route("Write a blog about cold brew")

    assert result.route.intent == "blog"
    assert result.attempts == 1
    assert not result.fell_back
    assert result.cost_usd == pytest.approx(0.001)


def test_router_asks_for_repeatable_answers():
    llm = FakeLLM(blog_route())
    QueryHandler(llm).route("Write a blog about cold brew")
    assert llm.temperatures == [0.0]


def test_out_of_order_plan_is_fixed_without_a_retry():
    llm = FakeLLM(blog_route(plan=["blog", "research", "strategist", "blog"]))
    result = QueryHandler(llm).route("Write a blog about cold brew")

    assert result.route.plan == ["research", "strategist", "blog"]
    assert result.attempts == 1


def test_word_count_overrides_vague_length():
    llm = FakeLLM(blog_route(params=RouteParams(word_count=1200, length="long")))
    params = QueryHandler(llm).route("A 1200-word blog on cold brew").route.params
    assert params.word_count == 1200
    assert params.length is None


@pytest.mark.parametrize("answer, expected_source", [
    # rt_010's real answer at temperature 0: target and source both blog_1
    (RoutePlan(intent="linkedin", plan=["linkedin"], topic="cold brew",
               target_artifact_id="blog_1", source_artifact_id="blog_1"), "blog_1"),
    # target only: it names what to build from, so it becomes the source
    (RoutePlan(intent="image", plan=["image"], topic="cold brew", target_artifact_id="blog_1"), "blog_1"),
    # no-content intent: nothing to build from, the stray target is just dropped
    (RoutePlan(intent="chat", plan=[], reply="You're welcome!", target_artifact_id="blog_1"), None),
])
def test_stray_target_outside_refine_is_fixed_without_a_retry(answer, expected_source):
    result = QueryHandler(FakeLLM(answer)).route("Turn this into a LinkedIn post.", BLOG_CONTEXT)

    assert result.attempts == 1 and not result.fell_back
    assert result.route.target_artifact_id is None
    assert result.route.source_artifact_id == expected_source


def test_refine_keeps_its_target():
    answer = RoutePlan(intent="refine", plan=["blog"], target_artifact_id="blog_1")
    assert QueryHandler(FakeLLM(answer)).route("Make it shorter", BLOG_CONTEXT).route.target_artifact_id == "blog_1"


def test_multi_with_research_gets_the_strategist():
    answer = RoutePlan(intent="multi", plan=["research", "linkedin", "image"], topic="AP automation webinar")
    plan = QueryHandler(FakeLLM(answer)).route("LinkedIn post + image for our webinar").route.plan
    assert plan == ["research", "strategist", "linkedin", "image"]


def test_multi_without_research_is_left_alone():
    answer = RoutePlan(intent="multi", plan=["linkedin", "image"], topic="webinar")
    assert QueryHandler(FakeLLM(answer)).route("Post + image for our webinar").route.plan == ["linkedin", "image"]


@pytest.mark.parametrize("message, prior, kept", [
    ("A 1500-word blog on cold brew", [], True),
    ("A 1,500 word blog on cold brew", [], True),
    ("Make it about cold brew", ["I need a 1500-word blog"], True),  # stated earlier
    ("A long-form blog on cold brew", [], False),                     # invented
    ("A blog on the 1500 best cold brews", [], True),                 # known limit: any 1500 counts
])
def test_word_count_is_kept_only_if_the_user_typed_it(message, prior, kept):
    answer = blog_route(params=RouteParams(word_count=1500, length="long"))
    params = QueryHandler(FakeLLM(answer)).route(message, RouteContext(prior_messages=prior)).route.params
    assert (params.word_count == 1500) is kept
    assert params.length == (None if kept else "long")  # a dropped number brings back "long"


def test_single_variant_is_dropped_but_several_are_kept():
    one = QueryHandler(FakeLLM(blog_route(params=RouteParams(num_variants=1)))).route("blog on cold brew")
    three = QueryHandler(FakeLLM(blog_route(params=RouteParams(num_variants=3)))).route("3 options please")
    assert one.route.params.num_variants is None
    assert three.route.params.num_variants == 3


@pytest.mark.parametrize("message, keywords, expected", [
    ("Blog on month-end close. Target keyword: close automation", ["close automation"], ["close automation"]),
    ("Write something that could rank for 'AP automation software'", ["AP automation software"],
     ["AP automation software"]),
    ("Optimise it for 'async work' and 'remote tools'", ["async work", "made up"], ["async work"]),  # partial
    ("A blog about our decaf blend launch", ["decaf blend"], None),  # topic words, no SEO signal
    ("SEO blog on cold brew", [], None),                            # empty list
])
def test_keywords_are_kept_only_when_named_for_seo(message, keywords, expected):
    answer = blog_route(params=RouteParams(keywords=keywords))
    assert QueryHandler(FakeLLM(answer)).route(message).route.params.keywords == expected


def test_image_settings_are_dropped_without_an_image_step():
    params = RouteParams(style="informative", aspect_ratio="1:1", platform_target="linkedin", tone="calm")
    answer = RoutePlan(intent="linkedin", plan=["linkedin"], topic="launch", params=params)
    kept = QueryHandler(FakeLLM(answer)).route("A calm post about our launch").route.params.provided()
    assert kept == {"tone": "calm"}


def test_image_settings_stay_for_an_image():
    params = RouteParams(style="watercolor", aspect_ratio="16:9")
    answer = RoutePlan(intent="image", plan=["image"], topic="lighthouse", params=params)
    assert QueryHandler(FakeLLM(answer)).route("watercolor lighthouse, 16:9").route.params == params


def test_unrequested_stats_flag_and_tiny_word_count_are_dropped():
    answer = RoutePlan(intent="series", plan=["research", "strategist", "linkedin"], topic="launch",
                       params=RouteParams(n_parts=5, word_count=5, include_stats=False))
    params = QueryHandler(FakeLLM(answer)).route("Plan a 5-post LinkedIn campaign for our launch").route.params
    assert params.provided() == {"n_parts": 5}


def test_null_text_and_stray_n_parts_are_dropped():
    answer = blog_route(params=RouteParams(tone="null", audience="None", n_parts=1))
    params = QueryHandler(FakeLLM(answer)).route("Write a blog about cold brew").route.params
    assert params.provided() == {}


def test_no_content_intent_gets_an_empty_plan():
    llm = FakeLLM(RoutePlan(intent="chat", plan=["linkedin"], reply="Hi! I can help with..."))
    result = QueryHandler(llm).route("Hello!")
    assert result.route.plan == []


# --- retry and fallback ----------------------------------------------------- #

def test_invalid_route_is_retried_with_feedback():
    bad = RoutePlan(intent="refine", plan=["blog"])  # missing target_artifact_id
    good = RoutePlan(intent="refine", plan=["blog"], target_artifact_id="blog_1")
    llm = FakeLLM(bad, good)

    result = QueryHandler(llm).route("Make it shorter", BLOG_CONTEXT)

    assert result.attempts == 2
    assert result.route.target_artifact_id == "blog_1"
    assert "broke these rules" in llm.prompts[1]
    assert "target_artifact_id" in llm.prompts[1]
    assert result.cost_usd == pytest.approx(0.002)  # both calls are counted


def test_falls_back_to_clarify_after_max_attempts():
    bad = RoutePlan(intent="refine", plan=["blog"])
    result = QueryHandler(FakeLLM(bad, bad)).route("Make it shorter", BLOG_CONTEXT)

    assert result.fell_back
    assert result.route.intent == "clarify"
    assert result.route.reply == FALLBACK_REPLY
    assert result.problems  # explains why


def test_model_refusal_counts_as_a_failed_attempt():
    llm = FakeLLM(StructuredOutputError("I can't help with that"), blog_route())
    result = QueryHandler(llm).route("Write a blog about cold brew")
    assert result.attempts == 2
    assert result.route.intent == "blog"


# --- rule checks ------------------------------------------------------------ #

@pytest.mark.parametrize("route, expected_problem", [
    (RoutePlan(intent="blog", plan=[], topic="x"), "non-empty plan"),
    (RoutePlan(intent="blog", plan=["linkedin"], topic="x"), "must include 'blog'"),
    (RoutePlan(intent="blog", plan=["research", "strategist", "blog"]), "topic"),
    (RoutePlan(intent="clarify", plan=[]), "needs a reply"),
    (RoutePlan(intent="multi", plan=["linkedin"], topic="x"), "two outputs"),
    (RoutePlan(intent="series", plan=["research", "strategist", "blog"], topic="x"), "n_parts"),
    (RoutePlan(intent="refine", plan=["blog"], target_artifact_id="blog_9"), "not one of the existing"),
    (RoutePlan(intent="linkedin", plan=["linkedin"], source_artifact_id="blog_7"), "not one of the existing"),
    (blog_route(target_artifact_id="blog_1"), "only for refine"),
])
def test_rule_violations_are_reported(route, expected_problem):
    problems = find_problems(route, BLOG_CONTEXT)
    assert any(expected_problem in p for p in problems), problems


@pytest.mark.parametrize("route", [
    blog_route(),
    RoutePlan(intent="linkedin", plan=["linkedin"], source_artifact_id="blog_1"),  # repurpose
    RoutePlan(intent="refine", plan=["blog"], target_artifact_id="blog_1"),
    RoutePlan(intent="series", plan=["research", "strategist", "blog"], topic="x", params=RouteParams(n_parts=3)),
    RoutePlan(intent="refuse", plan=[], reply="I can't write fake reviews, but..."),
])
def test_valid_routes_have_no_problems(route):
    assert find_problems(route, BLOG_CONTEXT) == []


# --- refine target must match the type the user named ----------------------- #

MIXED_CONTEXT = RouteContext(artifacts=[
    ArtifactRef(id="blog_1", type="blog", title="Cold Brew Guide"),
    ArtifactRef(id="linkedin_1", type="linkedin_post", title="Cold brew season"),
    ArtifactRef(id="image_1", type="image", title="Cold brew glass"),
])
POST_ONLY = RouteContext(artifacts=[ArtifactRef(id="linkedin_1", type="linkedin_post", title="Why I ship on Sundays")])


def refine(target: str) -> RoutePlan:
    step = {"blog_1": "blog", "linkedin_1": "linkedin", "image_1": "image"}[target]
    return RoutePlan(intent="refine", plan=[step], target_artifact_id=target)


def test_refining_a_post_when_user_named_a_missing_blog_is_a_problem():
    problems = find_problems(refine("linkedin_1"), POST_ONLY, "Shorten the blog to 600 words.")
    assert any("no blog exists" in p and "clarify" in p for p in problems), problems


def test_mismatch_feedback_points_to_the_matching_artifact():
    problems = find_problems(refine("linkedin_1"), MIXED_CONTEXT, "Make the blog shorter.")
    assert any("matching artifacts: ['blog_1']" in p for p in problems), problems


@pytest.mark.parametrize("message, target", [
    ("Make the blog shorter and more casual.", "blog_1"),
    ("Shorten the blog post.", "blog_1"),                       # "blog post" is a blog
    ("Make the image more minimal, fewer objects.", "image_1"),
    ("Can you make the LinkedIn post a bit shorter?", "linkedin_1"),
    ("Add a link to the blog in the post.", "linkedin_1"),      # names two types, one matches
    ("Add more hashtags and a stronger hook.", "linkedin_1"),   # names no type: model's call
    ("Make it less salesy.", "blog_1"),
])
def test_targets_that_fit_the_message_pass(message, target):
    assert find_problems(refine(target), MIXED_CONTEXT, message) == []


def test_repurpose_with_stray_target_is_not_told_to_clarify():
    # rt_010: the model's real first answer. The stray target must be reported,
    # but naming "LinkedIn post" (the new format) is not a mismatch.
    route = RoutePlan(intent="linkedin", plan=["linkedin"], topic="benefits of cold brew coffee",
                      target_artifact_id="blog_1", source_artifact_id="blog_1")
    problems = find_problems(route, BLOG_CONTEXT, "Turn this into a LinkedIn post.")
    assert problems == ["target_artifact_id is only for refine"]


def test_mismatch_is_retried_then_falls_back_to_clarify():
    llm = FakeLLM(refine("linkedin_1"), refine("linkedin_1"))
    result = QueryHandler(llm).route("Shorten the blog to 600 words.", POST_ONLY)

    assert "no blog exists" in llm.prompts[1]
    assert result.fell_back and result.route.intent == "clarify"


# --- prompt building -------------------------------------------------------- #

def test_user_prompt_lists_artifacts_history_and_message():
    context = RouteContext(prior_messages=["Write a blog on cold brew"], artifacts=BLOG_CONTEXT.artifacts)
    prompt = build_user_prompt("Make it shorter", context)

    assert 'blog_1 (blog): "Cold Brew Guide"' in prompt
    assert "- Write a blog on cold brew" in prompt
    assert '"""\nMake it shorter\n"""' in prompt


def test_user_prompt_with_empty_context_says_none():
    prompt = build_user_prompt("Hi", RouteContext())
    assert prompt.count("- none") == 2


@pytest.mark.parametrize("plan, intent, expected_plan", [
    (["research", "strategist", "linkedin"], "linkedin", ["research", "linkedin"]),
    (["linkedin"], "linkedin", ["linkedin"]),
    (["strategist", "blog"], "blog", ["research", "strategist", "blog"]),
])
def test_multi_with_one_format_and_variants_becomes_that_format(plan, intent, expected_plan):
    from contentalchemy.agents.query_handler import normalise

    route = RoutePlan(intent="multi", plan=plan, topic="side projects", params=RouteParams(num_variants=3))
    fixed = normalise(route, "Give me 3 LinkedIn post options about side projects")
    assert (fixed.intent, fixed.plan, fixed.params.num_variants) == (intent, expected_plan, 3)


def test_report_plus_one_format_stays_multi():
    from contentalchemy.agents.query_handler import normalise

    route = RoutePlan(intent="multi", plan=["research", "strategist", "linkedin"], topic="x")
    assert normalise(route, "A research report and a LinkedIn post on x").intent == "multi"


def blogs_context(n):
    return RouteContext(artifacts=[ArtifactRef(id=f"blog_{i}", type="blog", title=f"Part {i}") for i in range(1, n + 1)])


@pytest.mark.parametrize("route", [
    RoutePlan(intent="linkedin", plan=["linkedin"], params=RouteParams(num_variants=3)),
    RoutePlan(intent="linkedin", plan=["linkedin"]),
])
def test_teaser_for_each_part_of_a_blog_series_becomes_a_series(route):
    from contentalchemy.agents.query_handler import normalise

    fixed = normalise(route, "Write a LinkedIn teaser for each part.", blogs_context(3))
    assert (fixed.intent, fixed.plan, fixed.params.n_parts, fixed.params.num_variants) == \
        ("series", ["linkedin"], 3, None)
    assert find_problems(fixed, blogs_context(3), "Write a LinkedIn teaser for each part.") == []


def test_each_part_without_existing_blogs_is_left_alone():
    from contentalchemy.agents.query_handler import normalise

    route = RoutePlan(intent="linkedin", plan=["linkedin"], params=RouteParams(num_variants=3))
    assert normalise(route, "Write a LinkedIn teaser for each part.", blogs_context(1)).intent == "linkedin"
