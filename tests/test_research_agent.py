"""Research agent with a scripted LLM, a fake search provider and a fake fetcher — no network calls."""

from dataclasses import replace

import pytest

from contentalchemy.agents.research_agent import (
    MODES, Findings, ResearchAgent, SearchPlan, SummarySentence, _url_key, build_write_prompt, default_queries,
)
from contentalchemy.core.models import RouteParams, RoutePlan
from contentalchemy.integrations.base import LLMClient, StructuredResponse
from contentalchemy.integrations.search import SearchError, SearchProvider, SearchResponse, SearchResult
from contentalchemy.workflow.session import ChatSession
from contentalchemy.workflow.state import ChatMessage, KeyPoint, Statistic
from fakes import RoutingLLM


class ScriptedLLM(LLMClient):
    """Returns the scripted answer for the requested schema and records every prompt."""

    provider = "fake"

    def __init__(self, queries: list[str], findings: Findings):
        self.answers = {SearchPlan: SearchPlan(queries=queries), Findings: findings}
        self.prompts: dict[type, str] = {}

    def complete(self, prompt, system=None, temperature=None):
        raise NotImplementedError

    def complete_structured(self, prompt, schema, system=None, temperature=None):
        self.prompts[schema] = prompt
        return StructuredResponse[schema](
            text="", parsed=self.answers[schema], provider="fake", model="fake",
            input_tokens=100, output_tokens=50, latency_ms=5.0, cost_usd=0.002,
        )


class FakeSearch(SearchProvider):
    name = "fake"

    def __init__(self, by_query: dict[str, list[SearchResult] | SearchError]):
        super().__init__(http=object())  # never used
        self.by_query = by_query
        self.queries: list[str] = []

    def search(self, query, max_results=5):
        self.queries.append(query)
        outcome = self.by_query.get(query, [])
        if isinstance(outcome, SearchError):
            raise outcome
        return SearchResponse(query=query, provider=self.name, results=outcome[:max_results], latency_ms=1.0)

    def fetch(self, query, max_results):
        raise NotImplementedError

    def parse(self, raw):
        raise NotImplementedError


class FakeFetcher:
    """Adds page text to the URLs it knows; others keep only their snippet."""

    def __init__(self, pages: dict[str, str]):
        self.pages = pages

    def fill_content(self, results):
        return [r if r.content or r.url not in self.pages else r.model_copy(update={"content": self.pages[r.url]})
                for r in results]


def result(n: int, content: str | None = None) -> SearchResult:
    return SearchResult(title=f"Page {n}", url=f"https://site{n}.com/article", snippet=f"snippet {n}", content=content)


SEARCHES = {
    "ai marketing overview": [result(1), result(2)],
    "ai marketing statistics 2026": [result(3, "Survey: 62% of B2B marketers use AI; spend hit $1,200 per seat."),
                                     result(1)],  # duplicate of the first query's top result
    "ai marketing challenges": [result(4)],
}
PAGES = {"https://site1.com/article": "AI adoption in marketing is growing fast.",
         "https://site2.com/article": "Teams use AI mostly for first drafts."}

FINDINGS = Findings(
    summary=[
        SummarySentence(text="AI adoption is growing.", sources=[1]),
        SummarySentence(text="Most teams use it for drafts [2].", sources=[2, 9]),  # stray [2] in text too
        SummarySentence(text="A made-up claim.", sources=[7]),
    ],
    key_points=[
        KeyPoint(text="Adoption is growing [1].", sources=[1]),
        KeyPoint(text="Invented point", sources=[12]),
    ],
    # Sources are numbered in pick order: site1, site3, site4, site2 — the survey page (site3) is [2].
    stats=[
        Statistic(text="62% of B2B marketers use AI", sources=[2]),
        Statistic(text="Spend reached $1200 per seat", sources=[2]),
        Statistic(text="80% of CMOs plan to increase AI budgets", sources=[2]),  # 80 isn't in source 2
        Statistic(text="45% saw higher engagement", sources=[4]),  # 45 isn't in source 4
    ],
)


def make_agent(searches=SEARCHES, findings=FINDINGS, queries=None, **limits):
    """Full mode (LLM plans the queries) unless overridden, so tests control the queries."""
    llm = ScriptedLLM(queries or list(searches), findings)
    search = FakeSearch(searches)
    return ResearchAgent(llm, search, FakeFetcher(PAGES), replace(MODES["full"], **limits)), llm, search


def test_full_pipeline_returns_cited_report_and_cost():
    agent, llm, search = make_agent()
    report, cost, _ = agent.research("AI in marketing", "Research AI in marketing")

    assert search.queries and set(search.queries) == set(SEARCHES)
    assert report.queries == list(SEARCHES)
    # taken from each query in turn, duplicate site1 dropped
    assert [s.url for s in report.sources] == [
        "https://site1.com/article", "https://site3.com/article", "https://site4.com/article",
        "https://site2.com/article",
    ]
    assert [s.read_page for s in report.sources] == [True, True, False, True]
    assert cost == pytest.approx(0.004)  # plan + write
    assert "[1]" in llm.prompts[Findings] and "search snippet only" in llm.prompts[Findings]


def test_fact_check_removes_bad_citations_and_unsupported_claims():
    agent, _, _ = make_agent()
    report, _, _ = agent.research("AI in marketing")

    assert report.summary == "AI adoption is growing. [1] Most teams use it for drafts. [2] A made-up claim."
    assert [p.text for p in report.key_points] == ["Adoption is growing."]
    assert [s.text for s in report.stats] == ["62% of B2B marketers use AI", "Spend reached $1200 per seat"]
    notes = "\n".join(report.notes)
    assert "[9]" in notes and "[7]" in notes and "Invented point" in notes
    assert "1 of 3 summary sentences cite no source" in notes
    assert "80" in notes and "45" in notes


def test_one_failed_search_is_noted_and_the_rest_used():
    searches = {**SEARCHES, "ai marketing challenges": SearchError("fake", "HTTP 429", retryable=True)}
    agent, _, _ = make_agent(searches)
    report, _, _ = agent.research("AI in marketing")

    assert len(report.sources) == 3
    assert any("Search failed" in n and "429" in n for n in report.notes)


def test_no_results_means_no_report_and_no_writing_call():
    agent, llm, _ = make_agent({"q1": [], "q2": SearchError("fake", "down", retryable=True)})
    report, cost, _ = agent.research("obscure topic")

    assert Findings not in llm.prompts
    assert report.sources == [] and report.key_points == []
    assert "No usable web sources" in report.summary
    assert cost == pytest.approx(0.002)


def test_queries_are_deduplicated_and_capped():
    agent, _, search = make_agent(queries=["A", "a ", "B", "C", "D"], num_queries=3)
    agent.research("x")
    assert sorted(search.queries) == ["A", "B", "C"]


def test_max_sources_cap():
    agent, _, _ = make_agent(max_sources=2)
    report, _, _ = agent.research("x")
    assert len(report.sources) == 2


def test_url_key_ignores_scheme_www_and_trailing_slash_but_not_query():
    assert _url_key("https://www.a.com/x/") == _url_key("http://a.com/x")
    assert _url_key("https://a.com/x?id=1") != _url_key("https://a.com/x?id=2")


def test_markdown_lists_points_stats_and_numbered_sources():
    agent, _, _ = make_agent()
    report, _, _ = agent.research("AI in marketing")
    md = report.to_markdown()

    assert md.startswith("# Research: AI in marketing")
    assert "- Adoption is growing. [1]" in md
    assert "3. [Page 4](https://site4.com/article) (snippet only)" in md
    assert "## Research notes" in md


def test_research_request_through_the_graph_produces_the_report_artifact():
    router = RoutingLLM({"Research AI": RoutePlan(
        intent="research", plan=["research", "strategist"], topic="AI in marketing",
        params=RouteParams(include_stats=True))})
    from contentalchemy.agents.query_handler import QueryHandler

    agent, llm, _ = make_agent()
    session = ChatSession.in_memory(QueryHandler(router), agents={"research": agent})
    turn = session.send("Research AI in marketing with stats")

    assert turn.steps == ["router", "research", "strategist", "respond"]
    content = session.artifacts["research_1"].latest.content
    assert "## Sources" in content and "62% of B2B marketers use AI [2]" in content
    assert "include every relevant figure" in llm.prompts[Findings]
    assert turn.cost_usd == pytest.approx(0.001 + 0.004)  # router + research
    assert isinstance(session.state["messages"][0], ChatMessage)


def test_lite_mode_makes_one_llm_call_with_code_built_queries():
    llm = ScriptedLLM([], FINDINGS)
    search = FakeSearch({"AI in marketing": [result(1), result(2)]})
    agent = ResearchAgent(llm, search, FakeFetcher(PAGES), MODES["lite"])
    report, cost, _ = agent.research("AI in marketing", want_stats=True)

    assert SearchPlan not in llm.prompts  # no planning call
    assert cost == pytest.approx(0.002)   # only the writing call
    assert report.queries == default_queries("AI in marketing", want_stats=True)[:2]
    assert "statistics" in report.queries[1]
    assert "at most 4 statistics" in llm.prompts[Findings]
    assert "Today's date:" in llm.prompts[Findings]


def test_lite_prompt_clips_source_text_harder_than_full():
    page = [result(1, "§" * 5_000)]
    lite = build_write_prompt("t", "r", None, False, page, MODES["lite"])
    full = build_write_prompt("t", "r", None, False, page, MODES["full"])
    assert lite.count("§") == 1_500 and full.count("§") == 3_000


def test_statistic_may_name_the_year_from_the_publish_date():
    dated = result(1, "Only 6% of executives have adopted AI.").model_copy(update={"published": "Jun 9, 2022"})
    findings = Findings(summary=[], key_points=[], stats=[Statistic(text="6% had adopted AI as of 2022", sources=[1])])
    agent, _, _ = make_agent({"q": [dated]}, findings)
    report, _, _ = agent.research("x")
    assert [s.text for s in report.stats] == ["6% had adopted AI as of 2022"]


# --- top-up when too few pages could be read --------------------------------- #

def topup_agent(primary_results, topup_outcome, min_read=3, max_sources=5):
    llm = ScriptedLLM(["q"], FINDINGS)
    topup = FakeSearch({"q": topup_outcome})
    topup.name = "tavily"
    limits = replace(MODES["full"], min_read_sources=min_read, max_sources=max_sources)
    agent = ResearchAgent(llm, FakeSearch({"q": primary_results}), FakeFetcher({}), limits, topup=topup)
    return agent, topup


def test_thin_results_are_topped_up_and_readable_sources_come_first():
    thin = [result(1), result(2), result(3, "page text 3")]  # 1 of 3 readable
    extra = [result(3, "dupe"), result(7, "page text 7"), result(8, "page text 8"), result(9, "page text 9")]
    agent, topup = topup_agent(thin, extra, max_sources=5)
    report, _, _ = agent.research("x")

    assert topup.queries == ["q"]
    assert [s.url for s in report.sources] == [
        "https://site3.com/article", "https://site7.com/article", "https://site8.com/article",
        "https://site9.com/article", "https://site1.com/article",
    ]
    assert any("Only 1 of 3 pages could be read, so 3 results were added from tavily" in n for n in report.notes)


def test_no_top_up_when_enough_pages_were_read():
    readable = [result(n, f"text {n}") for n in (1, 2, 3)]
    agent, topup = topup_agent(readable, [result(7, "text 7")])
    agent.research("x")
    assert topup.queries == []


def test_failed_top_up_keeps_the_original_results():
    agent, _ = topup_agent([result(1)], SearchError("tavily", "HTTP 432", retryable=False))
    report, _, _ = agent.research("x")
    assert [s.url for s in report.sources] == ["https://site1.com/article"]
    assert any("top-up search failed" in n for n in report.notes)


def test_fallback_provider_is_noted_in_the_report():
    class Answered(FakeSearch):
        def search(self, query, max_results=5):
            response = super().search(query, max_results)
            return response.model_copy(update={"provider": "tavily", "fallback_reason": "serpapi: HTTP 503"})

    llm = ScriptedLLM(["q"], FINDINGS)
    agent = ResearchAgent(llm, Answered({"q": [result(1, "t")]}), None, MODES["full"])
    report, _, _ = agent.research("x")
    assert '"q" was searched with tavily (serpapi: HTTP 503)' in report.notes
