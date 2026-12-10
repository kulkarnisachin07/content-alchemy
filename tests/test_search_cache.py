"""Search and page cache with a fake clock, a fake provider and a mock HTTP transport — no network calls."""

import httpx
import pytest

from contentalchemy.integrations.page_fetcher import PageFetcher
from contentalchemy.integrations.search import SearchError, SearchProvider, SearchResponse, SearchResult
from contentalchemy.integrations.search_cache import CachedSearch, SearchCache

HOUR = 3600


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


class CountingSearch(SearchProvider):
    name = "fake"
    cost_per_search_usd = 0.015

    def __init__(self, results=None, error=None):
        super().__init__(http=object())
        self.results = [SearchResult(title="T", url="https://a.test/x", snippet="s")] if results is None else results
        self.error = error
        self.calls = 0

    def search(self, query, max_results=5):
        self.calls += 1
        if self.error:
            raise self.error
        return SearchResponse(query=query, provider=self.name, results=self.results, latency_ms=900.0,
                              cost_usd=self.cost_per_search_usd)

    def fetch(self, query, max_results):
        raise NotImplementedError

    def parse(self, raw):
        raise NotImplementedError


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def cache(tmp_path, clock):
    c = SearchCache(tmp_path / "cache.sqlite", ttl_s=24 * HOUR, clock=clock)
    yield c
    c.close()


# --- searches ----------------------------------------------------------------- #

def test_repeat_search_comes_from_cache_free_and_flagged(cache):
    inner = CountingSearch()
    search = CachedSearch(inner, cache)

    first = search.search("Cold Brew trends")
    second = search.search("  cold brew   TRENDS ")  # case and spacing ignored

    assert inner.calls == 1
    assert not first.cached and first.cost_usd == 0.015
    assert second.cached and second.cost_usd == 0.0
    assert second.results == first.results


def test_different_result_count_or_provider_is_a_different_entry(cache):
    inner = CountingSearch()
    search = CachedSearch(inner, cache)
    search.search("q", max_results=5)
    search.search("q", max_results=3)
    assert inner.calls == 2

    other = CountingSearch()
    other.name = "other"
    CachedSearch(other, cache).search("q", max_results=5)
    assert other.calls == 1


def test_search_expires_after_ttl(cache, clock):
    inner = CountingSearch()
    search = CachedSearch(inner, cache)
    search.search("q")
    clock.now += 23 * HOUR
    search.search("q")
    assert inner.calls == 1
    clock.now += 2 * HOUR
    search.search("q")
    assert inner.calls == 2


def test_empty_results_and_errors_are_not_cached(cache):
    empty = CountingSearch(results=[])
    CachedSearch(empty, cache).search("q")
    CachedSearch(empty, cache).search("q")
    assert empty.calls == 2

    failing = CountingSearch(error=SearchError("fake", "HTTP 503", retryable=True))
    search = CachedSearch(failing, cache)
    for _ in range(2):
        with pytest.raises(SearchError):
            search.search("q")
    assert failing.calls == 2


def test_cache_survives_reopening(tmp_path, clock):
    db = tmp_path / "cache.sqlite"
    first = SearchCache(db, clock=clock)
    CachedSearch(CountingSearch(), first).search("q")
    first.close()

    inner = CountingSearch()
    second = SearchCache(db, clock=clock)
    assert CachedSearch(inner, second).search("q").cached
    assert inner.calls == 0
    second.close()


def test_stats_and_clear(cache):
    CachedSearch(CountingSearch(), cache).search("q")
    cache.put_page("https://a.test/x", "text", None)
    assert cache.stats() == {"searches": 1, "pages": 1}
    cache.clear()
    assert cache.stats() == {"searches": 0, "pages": 0}


# --- pages -------------------------------------------------------------------- #

ARTICLE = "<html><body><article><h1>Cold brew</h1>" + "<p>Cold brew is steeped for hours in cold water.</p>" * 20 + \
          "</article></body></html>"


def counting_fetcher(cache, status=200):
    calls = []

    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(status, text=ARTICLE, headers={"content-type": "text/html"})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    return PageFetcher(http=http, cache=cache), calls


def test_page_text_is_cached(cache):
    fetcher, calls = counting_fetcher(cache)
    first = fetcher.fetch("https://a.test/brew")
    second = fetcher.fetch("https://a.test/brew")

    assert len(calls) == 1
    assert first.text and second.text == first.text and second.error is None


def test_failed_page_is_cached_for_an_hour_only(cache, clock):
    fetcher, calls = counting_fetcher(cache, status=403)
    assert fetcher.fetch("https://a.test/blocked").error == "HTTP 403"
    assert fetcher.fetch("https://a.test/blocked").error == "HTTP 403"
    assert len(calls) == 1

    clock.now += HOUR + 1
    fetcher.fetch("https://a.test/blocked")
    assert len(calls) == 2


def test_fill_content_uses_the_cache(cache):
    fetcher, calls = counting_fetcher(cache)
    results = [SearchResult(title="T", url="https://a.test/brew", snippet="s")]
    fetcher.fill_content(results)
    filled = fetcher.fill_content(results)
    assert len(calls) == 1 and filled[0].content
