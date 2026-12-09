"""Router eval scoring — pure functions, no network calls."""

import pytest
from schema import ExpectedRoute
from scoring import accuracy, score_route, values_match

from contentalchemy.core.models import RouteParams, RoutePlan


def blog_expected(**overrides):
    fields = dict(intent="blog", plan=["research", "strategist", "blog"], topic_keywords=["cold brew"])
    return ExpectedRoute(**{**fields, **overrides})


def blog_predicted(**overrides):
    fields = dict(intent="blog", plan=["research", "strategist", "blog"], topic="Cold Brew at home")
    return RoutePlan(**{**fields, **overrides})


def test_matching_route_passes_every_check():
    score = score_route("rt_001", blog_expected(), blog_predicted())
    assert score.passed
    assert score.problems == []


def test_wrong_intent_and_plan_fail_with_readable_problems():
    score = score_route("rt_001", blog_expected(), blog_predicted(intent="linkedin", plan=["linkedin"]))
    assert not score.checks["intent"] and not score.checks["plan"]
    assert score.checks["topic"]
    assert "intent: expected blog, got linkedin" in score.problems


def test_alternative_plan_counts_as_correct():
    expected = ExpectedRoute(
        intent="linkedin", plan=["linkedin"], alternative_plans=[["research", "linkedin"]], topic_keywords=["decaf"]
    )
    predicted = RoutePlan(intent="linkedin", plan=["research", "linkedin"], topic="decaf myths")
    assert score_route("rt_006", expected, predicted).checks["plan"]


def test_topic_keywords_are_case_insensitive_and_all_required():
    expected = blog_expected(topic_keywords=["AI", "finance"])
    assert score_route("x", expected, blog_predicted(topic="ai in Finance teams")).checks["topic"]
    missing = score_route("x", expected, blog_predicted(topic="AI in healthcare"))
    assert not missing.checks["topic"]
    assert "finance" in missing.problems[0]


def test_missing_topic_fails_when_keywords_expected():
    assert not score_route("x", blog_expected(), blog_predicted(topic=None)).checks["topic"]


def test_params_are_a_subset_match_and_extras_are_reported():
    expected = blog_expected(params={"word_count": 1500, "audience": "mid-market companies"})
    predicted = blog_predicted(
        params=RouteParams(word_count=1500, audience="Mid-market companies in the US", tone="informative")
    )
    score = score_route("rt_002", expected, predicted)
    assert score.checks["params"]
    assert score.extra_params == {"tone": "informative"}


def test_wrong_or_missing_param_fails():
    expected = blog_expected(params={"word_count": 1500, "tone": "casual"})
    score = score_route("x", expected, blog_predicted(params=RouteParams(word_count=1200)))
    assert not score.checks["params"]
    assert len(score.problems) == 2


def test_change_request_is_never_an_extra_param():
    expected = ExpectedRoute(intent="refine", plan=["blog"], target_artifact_id="blog_1")
    predicted = RoutePlan(
        intent="refine", plan=["blog"], target_artifact_id="blog_1", params=RouteParams(change_request="shorter")
    )
    score = score_route("rt_028", expected, predicted)
    assert score.passed
    assert score.extra_params == {}


def test_wrong_artifact_reference_fails():
    expected = ExpectedRoute(intent="refine", plan=["blog"], target_artifact_id="blog_2")
    predicted = RoutePlan(intent="refine", plan=["blog"], target_artifact_id="blog_1")
    score = score_route("rt_032", expected, predicted)
    assert not score.checks["artifacts"]
    assert "target_artifact_id: expected blog_2, got blog_1" in score.problems


@pytest.mark.parametrize(
    "expected, got, ok",
    [
        ("casual", "Casual", True),
        ("indie developers", "indie  developers and makers", True),
        ("casual", "formal", False),
        (["AP automation software"], ["ap automation software", "invoices"], True),
        (["a", "b"], ["a"], False),
        (3, 3, True),
        (3, 4, False),
        (True, True, True),
        (True, 1, False),
        ("16:9", None, False),
    ],
)
def test_values_match(expected, got, ok):
    assert values_match(expected, got) is ok


def test_accuracy_per_check_and_overall():
    good = score_route("a", blog_expected(), blog_predicted())
    bad_topic = score_route("b", blog_expected(), blog_predicted(topic="espresso"))
    acc = accuracy([good, bad_topic])
    assert acc["intent"] == 1.0
    assert acc["topic"] == 0.5
    assert acc["overall"] == 0.5


def test_accuracy_of_no_scores_is_empty():
    assert accuracy([]) == {}
