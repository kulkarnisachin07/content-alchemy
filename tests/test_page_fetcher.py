"""PageFetcher with a mock HTTP transport — no network calls."""

import logging
import threading
from pathlib import Path

import httpx
import pytest

from contentalchemy.integrations.page_fetcher import PageFetcher
from contentalchemy.integrations.search import SearchResult

PAGES = Path(__file__).parent / "fixtures" / "pages"
ARTICLE = (PAGES / "article.html").read_text()
JS_ONLY = (PAGES / "javascript_only.html").read_text()
HTML = {"content-type": "text/html; charset=utf-8"}


def fetcher_for(handler, **kwargs) -> PageFetcher:
    http = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)
    return PageFetcher(http=http, **kwargs)


def serve(body=ARTICLE, status=200, headers=HTML):
    return lambda request: httpx.Response(status, text=body, headers=headers)


def result(url="https://example.test/cold-brew", content=None) -> SearchResult:
    return SearchResult(title="Cold brew", url=url, snippet="short snippet", content=content)


# --- extraction --------------------------------------------------------------- #

def test_article_text_is_kept_and_page_clutter_dropped():
    page = fetcher_for(serve()).fetch("https://example.test/cold-brew")

    assert page.error is None
    assert "steeping coarse coffee grounds in cold water" in page.text
    assert "roughly a fifth of their summer drink sales" in page.text
    assert "## What the numbers show" in page.text  # headings kept, as Markdown
    for clutter in ("Accept all cookies", "Log in", "BrewMaster 3000", "Privacy · Terms", "dataLayer"):
        assert clutter not in page.text, clutter


def test_javascript_only_page_counts_as_no_text():
    page = fetcher_for(serve(JS_ONLY)).fetch("https://app.example.test")
    assert page.text is None and "no readable text" in page.error


def test_text_is_capped():
    page = fetcher_for(serve(), max_chars=400).fetch("https://example.test/cold-brew")
    assert len(page.text) == 400


# --- pages we skip -------------------------------------------------------------- #

@pytest.mark.parametrize("status", [403, 404, 500])
def test_http_errors_are_skipped(status):
    page = fetcher_for(serve(status=status)).fetch("https://example.test/x")
    assert page.text is None and page.error == f"HTTP {status}"


def test_non_html_is_skipped_without_downloading():
    page = fetcher_for(serve(body="%PDF-1.7", headers={"content-type": "application/pdf"})).fetch("https://x.test/a.pdf")
    assert page.error == "not HTML (application/pdf)"


def test_oversized_pages_are_skipped():
    declared = fetcher_for(serve(headers={**HTML, "content-length": "9999999"})).fetch("https://x.test/big")
    streamed = fetcher_for(serve(body=ARTICLE * 50), max_bytes=10_000).fetch("https://x.test/big")
    assert "too large" in declared.error
    assert "too large" in streamed.error


def test_timeouts_and_network_errors_are_skipped():
    def timeout(request):
        raise httpx.ReadTimeout("slow", request=request)

    def refused(request):
        raise httpx.ConnectError("refused", request=request)

    assert fetcher_for(timeout).fetch("https://slow.test").error == "timed out"
    assert fetcher_for(refused).fetch("https://down.test").error == "network error: ConnectError"


def test_non_web_urls_are_never_requested():
    requested = []
    fetcher = fetcher_for(lambda r: requested.append(r) or httpx.Response(200, text=ARTICLE, headers=HTML))
    for url in ("file:///etc/passwd", "ftp://x.test/file", "javascript:alert(1)"):
        assert fetcher.fetch(url).error == "not a web URL"
    assert requested == []


def test_redirects_are_followed():
    def handler(request):
        if request.url.path == "/old":
            return httpx.Response(301, headers={"location": "https://example.test/new"})
        return httpx.Response(200, text=ARTICLE, headers=HTML)

    assert fetcher_for(handler).fetch("https://example.test/old").text is not None


# --- filling search results --------------------------------------------------- #

def test_fill_content_adds_text_only_where_missing_and_keeps_order():
    requested = []

    def handler(request):
        requested.append(str(request.url))
        if "broken" in request.url.path:
            return httpx.Response(404)
        return httpx.Response(200, text=ARTICLE, headers=HTML)

    results = [
        result("https://a.test/one"),
        result("https://b.test/already", content="text Tavily already gave us"),
        result("https://c.test/broken"),
    ]
    filled = fetcher_for(handler).fill_content(results)

    assert [r.url for r in filled] == [r.url for r in results]
    assert "cold water" in filled[0].content
    assert filled[1].content == "text Tavily already gave us"  # not fetched again
    assert filled[2].content is None and filled[2].snippet == "short snippet"  # failure keeps the snippet
    assert sorted(requested) == ["https://a.test/one", "https://c.test/broken"]
    assert results[0].content is None  # originals untouched


def test_fill_content_fetches_pages_in_parallel():
    barrier = threading.Barrier(3, timeout=5)

    def handler(request):
        barrier.wait()  # each fetch waits for the other two; sequential fetching would time out
        return httpx.Response(200, text=ARTICLE, headers=HTML)

    filled = fetcher_for(handler).fill_content([result(f"https://{n}.test") for n in "abc"])
    assert all(r.content for r in filled)


def test_every_fetch_is_logged(caplog):
    with caplog.at_level(logging.INFO, logger="contentalchemy.fetch"):
        fetcher_for(serve(status=404)).fetch("https://example.test/missing")
    assert "url=https://example.test/missing" in caplog.text and "error=HTTP 404" in caplog.text
