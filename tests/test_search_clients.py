"""SerpAPI and Tavily clients against recorded responses — no network calls.

Fixtures in tests/fixtures/search/ are real API responses, trimmed; re-record
with scripts/record_search_fixtures.py.
"""

import json
import logging
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from contentalchemy.core.config import Settings
from contentalchemy.integrations.base import ProviderNotConfiguredError
from contentalchemy.integrations.search import SearchError
from contentalchemy.integrations.serp_client import SerpAPIClient
from contentalchemy.integrations.tavily_client import TavilyClient

FIXTURES = Path(__file__).parent / "fixtures" / "search"
SETTINGS = Settings(_env_file=None, serpapi_api_key=SecretStr("serp-test-key"), tavily_api_key=SecretStr("tvly-test-key"))
CLIENTS = {"serpapi": SerpAPIClient, "tavily": TavilyClient}


def fixture(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text())


def make_client(provider: str, handler):
    """Client whose HTTP calls go to `handler(request) -> httpx.Response`; records requests."""
    sent = []

    def record(request):
        sent.append(request)
        return handler(request)

    http = httpx.Client(transport=httpx.MockTransport(record))
    return CLIENTS[provider](settings=SETTINGS, http=http), sent


def replying(payload, status=200):
    return lambda request: httpx.Response(status, json=payload)


# --- parsing real responses -------------------------------------------------- #

@pytest.mark.parametrize("provider", ["serpapi", "tavily"])
def test_recorded_response_parses_into_results(provider):
    client, _ = make_client(provider, replying(fixture(provider)))
    response = client.search("cold brew coffee market trends", max_results=5)

    assert response.provider == provider
    assert response.query == "cold brew coffee market trends"
    assert len(response.results) == 5
    for r in response.results:
        assert r.title and r.url.startswith("http") and r.snippet
    assert response.cost_usd == client.cost_per_search_usd


def test_serpapi_gives_snippets_but_no_page_text():
    client, _ = make_client("serpapi", replying(fixture("serpapi")))
    assert all(r.content is None for r in client.search("q").results)


def test_tavily_gives_page_text():
    client, _ = make_client("tavily", replying(fixture("tavily")))
    results = client.search("q").results
    assert sum(1 for r in results if r.content) >= 3
    assert all(r.content is None or len(r.content) > len(r.snippet) / 2 for r in results)


def test_max_results_is_respected():
    client, _ = make_client("tavily", replying(fixture("tavily")))
    assert len(client.search("q", max_results=2).results) == 2


def test_results_without_url_or_title_are_skipped():
    payload = {"organic_results": [{"title": "No link"}, {"link": "https://x.test"},
                                   {"title": "Ok", "link": "https://ok.test", "snippet": "s"}]}
    client, _ = make_client("serpapi", replying(payload))
    assert [r.url for r in client.search("q").results] == ["https://ok.test"]


def test_tavily_page_text_is_capped():
    payload = {"results": [{"title": "Long", "url": "https://long.test", "content": "s", "raw_content": "x" * 50_000}]}
    client, _ = make_client("tavily", replying(payload))
    assert len(client.search("q").results[0].content) == 20_000


# --- what is sent ------------------------------------------------------------ #

def test_serpapi_request_carries_query_count_and_key():
    client, sent = make_client("serpapi", replying(fixture("serpapi")))
    client.search("cold brew", max_results=3)

    params = sent[0].url.params
    assert sent[0].method == "GET" and sent[0].url.host == "serpapi.com"
    assert (params["q"], params["num"], params["engine"], params["api_key"]) == ("cold brew", "3", "google",
                                                                                "serp-test-key")


def test_tavily_request_carries_query_and_bearer_key():
    client, sent = make_client("tavily", replying(fixture("tavily")))
    client.search("cold brew", max_results=3)

    body = json.loads(sent[0].content)
    assert sent[0].method == "POST" and sent[0].url.host == "api.tavily.com"
    assert sent[0].headers["Authorization"] == "Bearer tvly-test-key"
    assert (body["query"], body["max_results"], body["include_raw_content"]) == ("cold brew", 3, True)


# --- failures ------------------------------------------------------------------ #

@pytest.mark.parametrize("provider", ["serpapi", "tavily"])
@pytest.mark.parametrize("status, retryable", [(401, False), (403, False), (429, True), (500, True), (503, True)])
def test_http_errors_say_whether_a_retry_could_help(provider, status, retryable):
    client, _ = make_client(provider, replying({"error": "nope"}, status=status))
    with pytest.raises(SearchError) as caught:
        client.search("q")
    assert caught.value.retryable is retryable
    assert caught.value.provider == provider
    assert f"HTTP {status}" in str(caught.value)


@pytest.mark.parametrize("provider", ["serpapi", "tavily"])
def test_timeouts_and_network_errors_are_retryable(provider):
    def timeout(request):
        raise httpx.ReadTimeout("slow", request=request)

    def refused(request):
        raise httpx.ConnectError("refused", request=request)

    for handler, words in ((timeout, "timed out"), (refused, "network error")):
        client, _ = make_client(provider, handler)
        with pytest.raises(SearchError, match=words) as caught:
            client.search("q")
        assert caught.value.retryable


def test_tavily_error_detail_is_reported():
    client, _ = make_client("tavily", replying({"detail": {"error": "Unauthorized: missing or invalid API key."}}, 401))
    with pytest.raises(SearchError, match="invalid API key"):
        client.search("q")


def test_serpapi_no_results_is_an_empty_list_not_an_error():
    payload = {"error": "Google hasn't returned any results for this query."}
    client, _ = make_client("serpapi", replying(payload))
    assert client.search("zzqx nonsense").results == []


def test_serpapi_error_with_http_200_still_raises():
    client, _ = make_client("serpapi", replying({"error": "Your account has run out of searches."}))
    with pytest.raises(SearchError, match="run out of searches") as caught:
        client.search("q")
    assert not caught.value.retryable


@pytest.mark.parametrize("provider", ["serpapi", "tavily"])
def test_missing_key_raises_not_configured(provider):
    with pytest.raises(ProviderNotConfiguredError):
        CLIENTS[provider](settings=Settings(_env_file=None))


def test_every_search_is_logged(caplog):
    client, _ = make_client("tavily", replying(fixture("tavily")))
    with caplog.at_level(logging.INFO, logger="contentalchemy.search"):
        client.search("q")
    assert "provider=tavily" in caplog.text and "results=5" in caplog.text


def test_serpapi_unwraps_google_redirects_and_drops_opaque_ones():
    from contentalchemy.integrations.serp_client import real_url

    assert real_url("https://example.com/a?x=1") == "https://example.com/a?x=1"
    assert real_url("https://www.google.com/url?q=https://example.com/a&sa=U") == "https://example.com/a"
    assert real_url("https://www.google.com/goto?url=https%3A%2F%2Fexample.com%2Fb") == "https://example.com/b"
    assert real_url("https://www.google.com/goto?url=CAESjgEBxCJF1") is None
