"""Quality gate with a scripted judge and a fake writer — no network calls."""

import pytest

from contentalchemy.agents.quality_gate import JudgeScores, QualityGate, feedback, judge_prompt
from contentalchemy.agents.query_handler import QueryHandler
from contentalchemy.agents.stubs import make_writer
from contentalchemy.core.brand import get_brand
from contentalchemy.core.models import RoutePlan
from contentalchemy.integrations.base import LLMClient, StructuredResponse
from contentalchemy.workflow.session import ChatSession
from contentalchemy.workflow.state import Artifact, ArtifactVersion, ChatMessage
from fakes import RoutingLLM


def scores(level: int, suggestions=("Open with a concrete example",)):
    return JudgeScores(relevance=level, clarity=level, engagement=level, brand_voice=level, factual_grounding=level,
                       strengths=["Clear structure"], suggestions=list(suggestions))


class ScriptedJudge(LLMClient):
    """Returns the scripted scores in order (the last one repeats); records prompts."""

    provider = "fake"

    def __init__(self, *levels):
        self.levels = list(levels)
        self.prompts: list[str] = []

    def complete(self, prompt, system=None, temperature=None):
        raise NotImplementedError

    def complete_structured(self, prompt, schema, system=None, temperature=None):
        assert schema is JudgeScores and temperature == 0
        level = self.levels[min(len(self.prompts), len(self.levels) - 1)]
        self.prompts.append(prompt)
        return StructuredResponse[schema](text="", parsed=scores(level), provider="fake", model="fake",
                                          input_tokens=2000, output_tokens=200, latency_ms=3.0, cost_usd=0.0004)


class FakeWriter:
    """Each revision returns 'draft N' with the next scripted problems list."""

    def __init__(self, problems_per_revision=None):
        self.problems = list(problems_per_revision or [])
        self.feedback: list[str] = []

    def revise(self, state, artifact, feedback_text):
        self.feedback.append(feedback_text)
        problems = self.problems[len(self.feedback) - 1] if len(self.feedback) <= len(self.problems) else []
        return f"draft {len(self.feedback)}", {"seo": {"problems": problems}}, 0.001


def blog(problems=()):
    return Artifact(id="blog_1", type="blog", title="Cold brew", versions=[ArtifactVersion(
        version=1, content="draft 0", metadata={"seo": {"problems": list(problems)}})])


def state(artifact, brand=None):
    return {"artifacts": {artifact.id: artifact}, "changed": [artifact.id], "brand": brand, "brief": None,
            "research": None, "messages": [ChatMessage(role="user", content="Write a blog on cold brew")]}


def gate(judge, writer, **kwargs):
    return QualityGate(judge, {"blog": writer, "linkedin": writer}, **kwargs)


def test_good_draft_passes_without_revision():
    writer = FakeWriter()
    update = gate(ScriptedJudge(8), writer)(state(blog()))
    quality = update["artifacts"]["blog_1"].latest.metadata["quality"]

    assert quality["passed"] and quality["score"] == 8.0 and quality["revisions"] == 0
    assert writer.feedback == []
    assert update["usage"][0].cost_usd == pytest.approx(0.0004)


def test_weak_draft_is_revised_until_it_passes():
    writer = FakeWriter()
    update = gate(ScriptedJudge(5, 8), writer)(state(blog()))
    art = update["artifacts"]["blog_1"]
    quality = art.latest.metadata["quality"]

    assert art.latest.content == "draft 1" and len(art.versions) == 1  # replaced, no extra version
    assert [h["score"] for h in quality["history"]] == [5.0, 8.0] and quality["kept_attempt"] == 1
    assert "- Open with a concrete example" in writer.feedback[0] and "Keep: Clear structure" in writer.feedback[0]
    assert update["usage"][0].cost_usd == pytest.approx(0.0004 * 2 + 0.001)


def test_blocking_problem_fails_even_with_a_high_score():
    writer = FakeWriter(problems_per_revision=[[]])
    update = gate(ScriptedJudge(9), writer)(state(blog(["figure not found in the research: 45%"])))
    quality = update["artifacts"]["blog_1"].latest.metadata["quality"]

    assert "- Fix: figure not found in the research: 45%" in writer.feedback[0]
    assert quality["passed"] and quality["kept_attempt"] == 1
    assert quality["history"][0]["blocking"] == ["figure not found in the research: 45%"]


def test_minor_problems_do_not_block():
    update = gate(ScriptedJudge(8), FakeWriter())(state(blog(["keyword density 3.1% (want 0.5-2.5%)"])))
    assert update["artifacts"]["blog_1"].latest.metadata["quality"]["passed"]


def test_stops_after_max_revisions_and_keeps_the_best_attempt():
    writer = FakeWriter()
    update = gate(ScriptedJudge(6, 5, 4), writer, max_revisions=2)(state(blog()))
    art = update["artifacts"]["blog_1"]
    quality = art.latest.metadata["quality"]

    assert len(writer.feedback) == 2 and [h["score"] for h in quality["history"]] == [6.0, 5.0, 4.0]
    assert art.latest.content == "draft 0" and quality["kept_attempt"] == 0 and not quality["passed"]


def test_a_failed_revision_keeps_the_draft():
    class Broken:
        def revise(self, *args):
            raise RuntimeError("LLM down")

    update = gate(ScriptedJudge(5), Broken())(state(blog()))
    art = update["artifacts"]["blog_1"]
    assert art.latest.content == "draft 0" and art.latest.metadata["quality"]["revisions"] == 0


def test_weighted_score_and_judge_prompt():
    judge = ScriptedJudge(7)
    g = gate(judge, FakeWriter())
    evaluation = g.judge(state(blog(["cliché: \"delve\""]), get_brand("brewly", "evals/datasets/brand_profiles.yaml")),
                         blog(["cliché: \"delve\""]))
    assert evaluation.score == 7.0 and evaluation.blocking == ['cliché: "delve"'] and not evaluation.passed
    prompt = judge.prompts[0]
    for expected in ("Content type: blog", "Brand: Brewly", "never uses: artisanal", "No research was run",
                     'Automatic checks found: cliché: "delve"', "draft 0"):
        assert expected in prompt, expected
    assert "- Fix: cliché" in feedback(evaluation)


def test_only_judged_types_with_a_writer_are_checked():
    image = Artifact(id="image_1", type="image", title="i", versions=[ArtifactVersion(version=1, content="x")])
    assert gate(ScriptedJudge(8), FakeWriter())(state(image)) == {}


def test_gate_in_the_graph_and_reply_shows_the_score():
    class StubBlogWithRevise:
        def __init__(self):
            self.stub = make_writer("blog")

        def __call__(self, st):
            return self.stub(st)

        def revise(self, st, artifact, text):
            return "better draft", {}, 0.001

    blog_writer = StubBlogWithRevise()
    router = RoutingLLM({"blog on": RoutePlan(intent="blog", plan=["blog"], topic="cold brew")})
    session = ChatSession.in_memory(QueryHandler(router), agents={"blog": blog_writer},
                                    quality=gate(ScriptedJudge(5, 8), blog_writer))
    turn = session.send("Write a blog on cold brew")

    assert turn.steps == ["router", "blog", "quality", "respond"]
    assert "Created blog_1 (blog): cold brew — quality 8.0/10, revised once" in turn.reply
    assert session.artifacts["blog_1"].latest.content == "better draft"


def test_reply_flags_a_draft_below_the_bar():
    router = RoutingLLM({"blog on": RoutePlan(intent="blog", plan=["blog"], topic="cold brew")})

    class Writer:
        stub = staticmethod(make_writer("blog"))

        def __call__(self, st):
            return self.stub(st)

        def revise(self, st, artifact, text):
            return artifact.latest.content, {}, 0.0

    w = Writer()
    session = ChatSession.in_memory(QueryHandler(router), agents={"blog": w},
                                    quality=gate(ScriptedJudge(4), w, max_revisions=1))
    assert "quality 4.0/10, revised once ⚠ below the quality bar" in session.send("Write a blog on cold brew").reply
