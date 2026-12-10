"""FallbackSearch with scripted providers, a fake clock and no real sleeping — no network calls."""

import pytest

from contentalchemy.integrations.search import SearchError, SearchProvider, SearchResponse, SearchResult
from contentalchemy.integrations.search_fallback import FallbackSearch

RESULT = SearchResult(title="T", url="https://a.test/x", snippet="s")


class Scripted(SearchProvider):
    """Plays its outcomes in order (the last one repeats): a list of results or a SearchError."""

    def __init__(self, name, *outcomes):
        super().__init__(http=object())
        self.name = name
        self.outcomes = list(outcomes)
        self.calls = 0

    def search(self, query, max_results=5):
        outcome = self.outcomes[min(self.calls, len(self.outcomes) - 1)]
        self.calls += 1
        if isinstance(outcome, SearchError):
            raise outcome
        return SearchResponse(query=query, provider=self.name, results=outcome, latency_ms=1.0)

    def fetch(self, query, max_results):
        raise NotImplementedError

    def parse(self, raw):
        raise NotImplementedError


def temporary(name="serpapi"):
    return SearchError(name, "HTTP 503", retryable=True)


def permanent(name="serpapi"):
    return SearchError(name, "HTTP 401: invalid key", retryable=False)


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def chain(*providers, clock=None, **kwargs):
    sleeps = []
    search = FallbackSearch(list(providers), clock=clock or Clock(), sleep=sleeps.append, **kwargs)
    return search, sleeps


def test_first_provider_answers_without_fallback():
    serp, tavily = Scripted("serpapi", [RESULT]), Scripted("tavily", [RESULT])
    response = chain(serp, tavily)[0].search("q")
    assert response.provider == "serpapi" and response.fallback_reason is None
    assert tavily.calls == 0


def test_temporary_error_is_retried_once_before_falling_back():
    serp, tavily = Scripted("serpapi", temporary(), [RESULT]), Scripted("tavily", [RESULT])
    search, sleeps = chain(serp, tavily)
    assert search.search("q").provider == "serpapi"
    assert serp.calls == 2 and sleeps == [0.5] and tavily.calls == 0

    serp2 = Scripted("serpapi", temporary())
    response = chain(serp2, Scripted("tavily", [RESULT]))[0].search("q")
    assert serp2.calls == 2 and response.provider == "tavily"
    assert "HTTP 503" in response.fallback_reason


def test_permanent_error_falls_back_without_retry():
    serp = Scripted("serpapi", permanent())
    response = chain(serp, Scripted("tavily", [RESULT]))[0].search("q")
    assert serp.calls == 1 and response.provider == "tavily"
    assert "invalid key" in response.fallback_reason


def test_no_results_falls_back_and_all_empty_returns_empty():
    response = chain(Scripted("serpapi", []), Scripted("tavily", [RESULT]))[0].search("q")
    assert response.provider == "tavily" and "serpapi found nothing" in response.fallback_reason

    response = chain(Scripted("serpapi", []), Scripted("tavily", []))[0].search("q")
    assert response.results == [] and "tavily found nothing" in response.fallback_reason


def test_all_failing_raises_with_every_reason():
    search, _ = chain(Scripted("serpapi", permanent()), Scripted("tavily", permanent("tavily")))
    with pytest.raises(SearchError) as e:
        search.search("q")
    assert "serpapi" in str(e.value) and "tavily" in str(e.value) and not e.value.retryable


def test_circuit_opens_after_repeated_failures_and_closes_after_cooldown():
    clock = Clock()
    serp, tavily = Scripted("serpapi", permanent()), Scripted("tavily", [RESULT])
    search, _ = chain(serp, tavily, clock=clock, failure_threshold=3, cooldown_s=300)

    for _ in range(3):
        search.search("q")
    assert serp.calls == 3
    response = search.search("q")  # circuit open: serpapi not called
    assert serp.calls == 3 and "circuit open" in response.fallback_reason

    clock.now += 301
    search.search("q")
    assert serp.calls == 4


def test_a_success_resets_the_failure_count():
    serp = Scripted("serpapi", permanent(), permanent(), [RESULT], permanent(), permanent())
    search, _ = chain(serp, Scripted("tavily", [RESULT]), failure_threshold=3)
    for _ in range(5):
        search.search("q")
    assert serp.calls == 5  # never three failures in a row, so never skipped
