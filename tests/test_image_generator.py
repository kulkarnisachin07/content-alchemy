"""Image agent and image providers with fakes, generated test images and a temp folder — no network calls."""

import base64
import io

import httpx
import pytest
from PIL import Image

from contentalchemy.agents.image_generator import (
    NO_TEXT,
    ImageGenerator,
    ImagePromptDraft,
    build_prompt,
    finalise_prompt,
    normalise_ratio,
    plan_jobs,
)
from contentalchemy.agents.query_handler import QueryHandler
from contentalchemy.core.config import Settings
from contentalchemy.core.models import RouteParams, RoutePlan
from contentalchemy.integrations.base import LLMClient, StructuredResponse
from contentalchemy.integrations.images import (
    CloudflareImageClient,
    FallbackImages,
    GeneratedImage,
    ImageError,
    ImageProvider,
    ImageStore,
    fit_aspect,
)
from contentalchemy.workflow.session import ChatSession
from contentalchemy.workflow.state import Artifact, ArtifactVersion, ChatMessage, ContentBrief, SeriesPart
from fakes import RoutingLLM


def jpeg(width=1024, height=1024) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (width, height), (200, 150, 100)).save(out, format="JPEG")
    return out.getvalue()


class PromptLLM(LLMClient):
    provider = "fake"

    def __init__(self, prompt="A glass of iced cold brew on a wooden table, warm morning light."):
        self.draft = ImagePromptDraft(prompt=prompt, alt_text="Iced cold brew on a table", title="Iced cold brew")
        self.prompts: list[str] = []

    def complete(self, prompt, system=None, temperature=None):
        raise NotImplementedError

    def complete_structured(self, prompt, schema, system=None, temperature=None):
        self.prompts.append(prompt)
        return StructuredResponse[schema](text="", parsed=self.draft, provider="fake", model="fake",
                                          input_tokens=300, output_tokens=120, latency_ms=4.0, cost_usd=0.0002)


class FakeImages(ImageProvider):
    def __init__(self, name="cloudflare", outcomes=None, cost=0.0):
        self.name, self.model, self.cost = name, f"{name}-model", cost
        self.outcomes = outcomes or [jpeg()]
        self.calls: list[tuple[str, str]] = []

    def generate(self, prompt, aspect_ratio):
        outcome = self.outcomes[min(len(self.calls), len(self.outcomes) - 1)]
        self.calls.append((prompt, aspect_ratio))
        if isinstance(outcome, ImageError):
            raise outcome
        return GeneratedImage(data=outcome, mime="image/jpeg", provider=self.name, model=self.model,
                              latency_ms=10.0, cost_usd=self.cost)


def state(route, brief=None, artifacts=None, message="Generate an image of iced cold brew"):
    return {"route": route, "brief": brief, "artifacts": artifacts or {}, "research": None,
            "messages": [ChatMessage(role="user", content=message)]}


IMAGE = RoutePlan(intent="image", plan=["image"], topic="iced cold brew")


def agent(tmp_path, images=None, llm=None):
    images = images or FakeImages()
    llm = llm or PromptLLM()
    return ImageGenerator(llm, images, ImageStore(tmp_path)), images, llm


# --- providers and helpers ------------------------------------------------------ #

@pytest.mark.parametrize("ratio, size", [("16:9", (1024, 576)), ("1:1", (1024, 1024)), ("4:5", (819, 1024)),
                                         ("1.91:1", (1024, 536))])
def test_fit_aspect_centre_crops_to_the_ratio(ratio, size):
    _, width, height = fit_aspect(jpeg(), ratio)
    assert (width, height) == size


def test_normalise_ratio():
    assert normalise_ratio("16x9") == "16:9" and normalise_ratio(" 16 : 9 ") == "16:9"
    assert normalise_ratio("Square") == "1:1" and normalise_ratio("landscape") == "16:9"
    assert normalise_ratio("7:3") is None and normalise_ratio(None) is None


def test_prompt_always_forbids_text_and_keeps_the_users_style():
    assert finalise_prompt("A desk.", "hand-drawn") == f"A desk. Style: hand-drawn. {NO_TEXT}"
    assert finalise_prompt("A hand-drawn desk, no text anywhere.", "hand-drawn") == "A hand-drawn desk, no text anywhere."


def test_fallback_retries_then_uses_the_next_provider():
    temporary = ImageError("cloudflare", "HTTP 503", retryable=True)
    first = FakeImages("cloudflare", [temporary])
    second = FakeImages("openai", [jpeg()], cost=0.005)
    image = FallbackImages([first, second], sleep=lambda s: None).generate("p", "1:1")
    assert len(first.calls) == 2 and image.provider == "openai" and "HTTP 503" in image.fallback_reason

    quota = ImageError("cloudflare", "HTTP 403: quota", retryable=False)
    first = FakeImages("cloudflare", [quota])
    FallbackImages([first, FakeImages("openai")], sleep=lambda s: None).generate("p", "1:1")
    assert len(first.calls) == 1  # permanent error: no retry

    with pytest.raises(ImageError):
        FallbackImages([FakeImages("a", [quota]), FakeImages("b", [quota])]).generate("p", "1:1")


def test_cloudflare_client_parses_the_image_and_maps_errors():
    settings = Settings(_env_file=None, cloudflare_api_token="t", cloudflare_account_id="acct")
    ok = httpx.MockTransport(lambda r: httpx.Response(
        200, json={"result": {"image": base64.b64encode(jpeg()).decode()}, "success": True}))
    image = CloudflareImageClient(settings, http=httpx.Client(transport=ok)).generate("p", "1:1")
    assert image.mime == "image/jpeg" and image.cost_usd == 0.0 and image.data[:2] == b"\xff\xd8"

    limited = httpx.MockTransport(lambda r: httpx.Response(429, json={"errors": [{"message": "rate limited"}]}))
    with pytest.raises(ImageError) as e:
        CloudflareImageClient(settings, http=httpx.Client(transport=limited)).generate("p", "1:1")
    assert e.value.retryable and "rate limited" in str(e.value)


# --- agent ---------------------------------------------------------------------- #

def test_image_request_makes_a_cropped_saved_image_artifact(tmp_path):
    route = IMAGE.model_copy(update={"params": RouteParams(style="photorealistic", platform_target="blog_header")})
    gen, _, _ = agent(tmp_path)
    update = gen(state(route))
    image = update["artifacts"]["image_1"]
    meta = image.latest.metadata

    assert image.title == "Iced cold brew" and update["changed"] == ["image_1"]
    assert (meta["aspect_ratio"], meta["width"], meta["height"]) == ("16:9", 1024, 576)
    assert meta["prompt"].endswith(NO_TEXT) and "Style: photorealistic." in meta["prompt"]
    assert (tmp_path / meta["path"].split("/")[-1]).exists()
    assert image.latest.content.startswith("![Iced cold brew on a table](")
    assert update["usage"][0].cost_usd == pytest.approx(0.0002)  # LLM only: Cloudflare is free


def test_same_prompt_is_served_from_disk(tmp_path):
    gen, images, _ = agent(tmp_path)
    gen(state(IMAGE))
    second = gen(state(IMAGE))["artifacts"]["image_1"].latest.metadata
    assert len(images.calls) == 1 and second["cached"] is True


@pytest.mark.parametrize("route, ratio", [
    (RoutePlan(intent="multi", plan=["research", "strategist", "blog", "image"], topic="t"), "16:9"),
    (RoutePlan(intent="multi", plan=["linkedin", "image"], topic="t"), "1.91:1"),
    (RoutePlan(intent="image", plan=["image"], topic="t"), "1:1"),
    (RoutePlan(intent="image", plan=["image"], topic="t", params=RouteParams(aspect_ratio="1:1",
                                                                              platform_target="blog_header")), "1:1"),
])
def test_aspect_ratio_stated_then_platform_then_plan(route, ratio):
    assert plan_jobs(state(route))[0].aspect_ratio == ratio


def test_refine_rewrites_the_previous_prompt_and_keeps_the_ratio(tmp_path):
    old = Artifact(id="image_1", type="image", title="Cold brew", versions=[ArtifactVersion(
        version=1, content="![x](a.jpg)", metadata={"prompt": "A mug on a marble counter.", "aspect_ratio": "16:9",
                                                     "style": "photo", "platform": "blog_header"})])
    route = RoutePlan(intent="refine", plan=["image"], target_artifact_id="image_1",
                      params=RouteParams(change_request="iced glass on a wooden table"))
    gen, images, llm = agent(tmp_path)
    update = gen(state(route, artifacts={"image_1": old}, message="Swap the image for an iced glass on a wooden table"))
    new = update["artifacts"]["image_1"]

    assert [v.version for v in new.versions] == [1, 2] and new.latest.metadata["aspect_ratio"] == "16:9"
    assert images.calls[0][1] == "16:9"
    assert "Current prompt: A mug on a marble counter." in llm.prompts[0]
    assert "Change requested: iced glass on a wooden table" in llm.prompts[0]


def test_header_image_for_an_existing_blog_uses_its_content(tmp_path):
    blog = Artifact(id="blog_1", type="blog", title="Cold brew for cafés",
                    versions=[ArtifactVersion(version=1, content="# Cold brew for cafés\n\nWhy cafés win.")])
    route = RoutePlan(intent="image", plan=["image"], source_artifact_id="blog_1",
                      params=RouteParams(platform_target="blog_header"))
    job = plan_jobs(state(route, artifacts={"blog_1": blog}))[0]
    assert job.topic == "Cold brew for cafés" and job.aspect_ratio == "16:9"
    assert "Why cafés win." in build_prompt(job)


def test_series_gets_one_image_per_part(tmp_path):
    brief = ContentBrief(topic="t", angle="a", parts=[SeriesPart(number=1, title="One", angle="a"),
                                                      SeriesPart(number=2, title="Two", angle="b")])
    route = RoutePlan(intent="series", plan=["research", "strategist", "blog", "image"], topic="t",
                      params=RouteParams(n_parts=2))
    gen, _, llm = agent(tmp_path, llm=PromptLLM())
    llm_prompts = []

    class Distinct(PromptLLM):
        def complete_structured(self, prompt, schema, system=None, temperature=None):
            llm_prompts.append(prompt)
            r = super().complete_structured(prompt, schema, system, temperature)
            part = prompt.split("series part: ")[1].splitlines()[0]
            return r.model_copy(update={"parsed": r.parsed.model_copy(update={"prompt": f"Scene for {part}."})})

    gen.llm = Distinct()
    update = gen(state(route, brief=brief))
    assert update["changed"] == ["image_1", "image_2"]
    assert any("series part: Two" in p for p in llm_prompts)


def test_image_through_the_graph(tmp_path):
    router = RoutingLLM({"image of": IMAGE})
    gen, _, _ = agent(tmp_path)
    session = ChatSession.in_memory(QueryHandler(router), agents={"image": gen})
    turn = session.send("Generate an image of iced cold brew")
    assert turn.steps == ["router", "image", "respond"]
    assert "Created image_1 (image): Iced cold brew" in turn.reply


def test_when_every_provider_fails_the_turn_finishes_with_a_notice(tmp_path):
    from contentalchemy.agents.stubs import make_writer

    down = FakeImages("cloudflare", [ImageError("cloudflare", "HTTP 503", retryable=False)])
    gen, _, _ = agent(tmp_path, images=down)
    router = RoutingLLM({"post and an image": RoutePlan(intent="multi", plan=["linkedin", "image"], topic="brew")})
    session = ChatSession.in_memory(QueryHandler(router), agents={"image": gen, "linkedin": make_writer("linkedin")})
    turn = session.send("A LinkedIn post and an image about brew")

    assert turn.changed == ["linkedin_1"]  # the post survives
    assert '⚠️ The image for "brew" could not be generated (cloudflare: HTTP 503)' in turn.reply

    router.answers["Thanks"] = RoutePlan(intent="chat", plan=[], reply="You're welcome!")
    assert session.send("Thanks").reply == "You're welcome!"  # notices reset each turn
