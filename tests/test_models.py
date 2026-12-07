from typing import get_args

import pytest

from contentalchemy.core.models import (
    ARTIFACT_PREFIX,
    NO_CONTENT_INTENTS,
    STEP_ORDER,
    ArtifactType,
    Intent,
    RoutePlan,
    Step,
    check_artifact_id,
    check_plan_order,
)


# --- the vocabulary stays internally consistent ---------------------------- #

def test_step_order_covers_every_step():
    assert set(STEP_ORDER) == set(get_args(Step))


def test_every_artifact_type_has_an_id_prefix():
    assert set(ARTIFACT_PREFIX) == set(get_args(ArtifactType))


def test_no_content_intents_are_real_intents():
    assert set(NO_CONTENT_INTENTS) <= set(get_args(Intent))


# --- plan order ------------------------------------------------------------- #

@pytest.mark.parametrize("plan", [
    [],
    ["linkedin"],
    ["research", "strategist", "blog"],
    ["research", "linkedin", "image"],  # gaps are fine, order is what matters
])
def test_valid_plans_pass(plan):
    check_plan_order(plan)


def test_out_of_order_plan_fails():
    with pytest.raises(ValueError, match="canonical order"):
        check_plan_order(["blog", "research"])


def test_duplicate_step_fails():
    with pytest.raises(ValueError, match="duplicate"):
        check_plan_order(["blog", "blog"])


# --- artifact ids ----------------------------------------------------------- #

@pytest.mark.parametrize("artifact_id", ["blog_1", "linkedin_12", "image_3", "research_1", None])
def test_valid_artifact_ids_pass(artifact_id):
    assert check_artifact_id(artifact_id) == artifact_id


@pytest.mark.parametrize("artifact_id", ["blog", "blog-1", "post_1", "Blog_1", "blog_"])
def test_invalid_artifact_ids_fail(artifact_id):
    with pytest.raises(ValueError):
        check_artifact_id(artifact_id)


# --- RoutePlan works with OpenAI structured outputs -------------------------- #

def test_route_plan_converts_to_a_strict_json_schema():
    # Strict mode rejects free-form dicts etc.; this catches such a field early.
    from openai.lib._pydantic import to_strict_json_schema  # private helper, used only in tests

    schema = to_strict_json_schema(RoutePlan)
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(RoutePlan.model_fields)
