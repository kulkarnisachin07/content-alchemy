"""LinkedIn writer and LinkedIn rules with a scripted LLM — no network calls."""

import pytest

from contentalchemy.agents.linkedin_writer import LinkedInDraft, LinkedInWriter, PostDraft, build_prompt, plan_jobs
from contentalchemy.agents.query_handler import QueryHandler
from contentalchemy.core.models import RouteParams, RoutePlan
from contentalchemy.integrations.base import LLMClient, StructuredResponse
from contentalchemy.utils.linkedin import analyse_post, normalise_hashtags
from contentalchemy.workflow.session import ChatSession
from contentalchemy.workflow.state import (
    Artifact,
    ArtifactVersion,
    ChatMessage,
    ContentBrief,
    ResearchReport,
    SeriesPart,
    Source,
    Statistic,
)
from fakes import RoutingLLM


class PostsLLM(LLMClient):
    """Returns as many copies of `post` as the prompt asks for (hook numbered); records prompts."""

    provider = "fake"

    def __init__(self, post: PostDraft, extra: int = 0):
        self.post, self.extra = post, extra
        self.prompts: list[str] = []

    def complete(self, prompt, system=None, temperature=None):
        raise NotImplementedError

    def complete_structured(self, prompt, schema, system=None, temperature=None):
        self.prompts.append(prompt)
        n = int(prompt.split("Task: write ")[1].split()[0]) if "distinct options" in prompt else 1
        posts = [self.post.model_copy(update={"hook": f"{self.post.hook} ({i})"}) for i in range(1, n + 1 + self.extra)]
        return StructuredResponse[schema](text="", parsed=LinkedInDraft(posts=posts), provider="fake", model="fake",
                                          input_tokens=800, output_tokens=400, latency_ms=6.0, cost_usd=0.0005)


POST = PostDraft(
    hook="Cold brew sales grew 17% last year [2].",
    body="Here's why that matters for **your** café.\n\nYounger buyers want smoother drinks [1].\n\n"
         "#Coffee #ColdBrew\n\nWould you add it to your menu?",
    hashtags=["#coffee", "Cold Brew", "#coldbrew", "café trends", "#Retail", "#SmallBusiness", "#Extra"],
    sources_used=[2, 9],
    carousel=["Slide 1", "Slide 2"],
)
RESEARCH = ResearchReport(
    topic="cold brew", summary="Cold brew is growing. [1]",
    stats=[Statistic(text="Sales grew 17% in 2025", sources=[2])],
    sources=[Source(title="Report", url="https://r.test"), Source(title="Survey", url="https://s.test")],
)
BRIEF = ContentBrief(topic="cold brew", angle="Sell cold brew all year", audience="café owners",
                     tone="friendly", key_messages=["Sales are growing [2]"], cta="Try one recipe")
ROUTE = RoutePlan(intent="multi", plan=["research", "strategist", "blog", "linkedin"], topic="cold brew")


def state(route=ROUTE, research=RESEARCH, brief=BRIEF, artifacts=None, message="Blog and LinkedIn post on cold brew"):
    return {"route": route, "research": research, "brief": brief, "artifacts": artifacts or {},
            "messages": [ChatMessage(role="user", content=message)]}


def write(st, post=POST, extra=0):
    llm = PostsLLM(post, extra)
    return LinkedInWriter(llm)(st), llm


# --- rules ---------------------------------------------------------------------- #

def test_hashtags_are_cleaned_deduplicated_and_capped():
    assert normalise_hashtags(POST.hashtags) == ["#coffee", "#ColdBrew", "#CaféTrends", "#Retail", "#SmallBusiness"]


def test_rules_report_problems_and_placeholders():
    report = analyse_post("x" * 220, "A very long paragraph. " * 20 + "\n\nSee https://a.test", ["#One"], 2000)
    problems = "\n".join(report.problems)
    for expected in ("hook is 220 chars", "1 hashtags", "longer than 350", "contains a link", "target about 2000"):
        assert expected in problems, expected

    report = analyse_post("My first side project failed.", "It was [what went wrong] [1].\n\nWhat was yours?",
                          ["#A", "#B", "#C"], None)
    assert report.placeholders == ["[what went wrong]"]
    assert report.problems == []


# --- writer --------------------------------------------------------------------- #

def test_post_is_assembled_and_checked_in_code():
    update, llm = write(state())
    post = update["artifacts"]["linkedin_1"]
    content, meta = post.latest.content, post.latest.metadata

    assert content == ("Cold brew sales grew 17% last year. (1)\n\nHere's why that matters for your café.\n\n"
                       "Younger buyers want smoother drinks.\n\nWould you add it to your menu?\n\n"
                       "#coffee #ColdBrew #CaféTrends #Retail #SmallBusiness")
    assert meta["first_comment"] == "Sources:\n- Survey: https://s.test"  # [9] doesn't exist
    assert meta["carousel"] == []          # not asked for
    assert meta["report"]["problems"] == []
    assert post.title.startswith("Cold brew sales grew 17%")
    assert update["usage"][0].node == "linkedin"
    assert "Angle: Sell cold brew all year" in llm.prompts[0] and "Task: write one post." in llm.prompts[0]


def test_variants_are_separate_artifacts_from_one_call():
    route = RoutePlan(intent="linkedin", plan=["linkedin"], topic="side project mistakes",
                      params=RouteParams(num_variants=3))
    update, llm = write(state(route=route, research=None, brief=None), extra=1)  # model returns one too many

    assert update["changed"] == ["linkedin_1", "linkedin_2", "linkedin_3"]
    assert [a.latest.metadata["variant"] for a in update["artifacts"].values()] == [1, 2, 3]
    assert len(llm.prompts) == 1
    assert "write 3 distinct options" in llm.prompts[0] and "No research was run" in llm.prompts[0]


def test_figures_not_in_the_research_are_flagged():
    post = POST.model_copy(update={"hook": "Cold brew sales grew 40% last year."})
    update, _ = write(state(), post)
    assert "figure not found in the research: 40%" in update["artifacts"]["linkedin_1"].latest.metadata["report"]["problems"]


def blog(n, title):
    return Artifact(id=f"blog_{n}", type="blog", title=title,
                    versions=[ArtifactVersion(version=1, content=f"# {title}\n\nBody of part {n}.")])


def test_teaser_for_each_blog_of_a_series():
    artifacts = {"blog_1": blog(1, "Validate"), "blog_2": blog(2, "Build"), "blog_3": blog(3, "Sell")}
    route = RoutePlan(intent="series", plan=["linkedin"], params=RouteParams(n_parts=3))
    update, llm = write(state(route=route, research=None, brief=None, artifacts=artifacts,
                              message="Write a LinkedIn teaser for each part."))

    assert [a.title for a in update["artifacts"].values()] == ["Teaser: Validate", "Teaser: Build", "Teaser: Sell"]
    assert [a.latest.metadata["built_from"] for a in update["artifacts"].values()] == ["blog_1", "blog_2", "blog_3"]
    part2 = next(p for p in llm.prompts if "Teaser: Build" in p)
    assert "Body of part 2." in part2 and "a teaser for part 2" in part2
    assert update["usage"][0].cost_usd == pytest.approx(0.0015)


def test_series_from_the_strategist_plan():
    brief = BRIEF.model_copy(update={"parts": [SeriesPart(number=1, title="One", angle="a1", bridge="next"),
                                               SeriesPart(number=2, title="Two", angle="a2")]})
    route = RoutePlan(intent="series", plan=["research", "strategist", "linkedin"], topic="launch",
                      params=RouteParams(n_parts=2))
    update, llm = write(state(route=route, brief=brief))
    assert [a.title for a in update["artifacts"].values()] == ["One", "Two"]
    assert any("Post 1 of a 2-post series" in p and "Tease what comes next: next" in p for p in llm.prompts)


def test_refine_keeps_hashtags_and_adds_a_version():
    meta = {"hashtags": ["#Coffee", "#ColdBrew", "#Cafe"], "sources": [{"title": "Report", "url": "https://r.test"}]}
    old = Artifact(id="linkedin_1", type="linkedin_post", title="Cold brew post", versions=[ArtifactVersion(
        version=1, content="Hook line.\n\nBody with 17% growth.\n\n#Coffee #ColdBrew #Cafe", metadata=meta)])
    route = RoutePlan(intent="refine", plan=["linkedin"], target_artifact_id="linkedin_1",
                      params=RouteParams(change_request="shorter", length="short"))
    post = POST.model_copy(update={"hook": "Shorter hook, 17% growth.", "hashtags": []})
    update, llm = write(state(route=route, research=None, brief=None, artifacts={"linkedin_1": old}), post)
    new = update["artifacts"]["linkedin_1"]

    assert [v.version for v in new.versions] == [1, 2] and new.title == "Cold brew post"
    assert new.latest.content.endswith("#Coffee #ColdBrew #Cafe")      # kept: the model returned none
    assert not any("17%" in p for p in new.latest.metadata["report"]["problems"])  # already in v1
    prompt = llm.prompts[0]
    assert "Change requested: shorter" in prompt and "Current hashtags: #Coffee #ColdBrew #Cafe" in prompt
    assert "#Coffee" not in prompt.split("Current post:")[1]           # hashtag line not repeated
    assert "about 600 characters" in prompt


def test_carousel_only_when_asked():
    jobs = plan_jobs(state(message="Write a LinkedIn carousel on cold brew"))
    assert jobs[0].carousel and "outline a carousel" in build_prompt(jobs[0])
    update, _ = write(state(message="Write a LinkedIn carousel on cold brew"))
    assert update["artifacts"]["linkedin_1"].latest.metadata["carousel"] == ["Slide 1", "Slide 2"]


def test_linkedin_through_the_graph():
    router = RoutingLLM({"3 LinkedIn": RoutePlan(intent="linkedin", plan=["linkedin"], topic="side projects",
                                                 params=RouteParams(num_variants=3))})
    session = ChatSession.in_memory(QueryHandler(router), agents={"linkedin": LinkedInWriter(PostsLLM(POST))})
    turn = session.send("Give me 3 LinkedIn post options about side projects")
    assert turn.steps == ["router", "linkedin", "respond"]
    assert sorted(session.artifacts) == ["linkedin_1", "linkedin_2", "linkedin_3"]


@pytest.mark.parametrize("message, personal", [
    ("Give me 3 LinkedIn post options about the biggest mistake I made on my first side project.", True),
    ("Write a LinkedIn post about our product launch story", True),
    ("Write a LinkedIn post about cold brew trends", False),
])
def test_personal_requests_get_the_placeholder_rule(message, personal):
    job = plan_jobs(state(message=message))[0]
    assert job.personal is personal
    assert ("[square-bracket placeholders]" in build_prompt(job)) is personal


def test_personal_post_without_placeholders_is_flagged():
    update, _ = write(state(message="A LinkedIn post about the biggest mistake I made"))
    problems = update["artifacts"]["linkedin_1"].latest.metadata["report"]["problems"]
    assert any("details may be invented" in p for p in problems)

    post = POST.model_copy(update={"hook": "My biggest mistake: [what you did]."})
    update, _ = write(state(message="A LinkedIn post about the biggest mistake I made"), post)
    assert update["artifacts"]["linkedin_1"].latest.metadata["report"]["problems"] == []
