"""Fetch result pages and extract their main text.

SerpAPI returns ~150-character snippets, too little to research from. This
fills `SearchResult.content` by downloading each page and keeping only the
article text (no menus, ads or footers), as Markdown, like Tavily's.

A page that can't be used (timeout, 403/404, PDF, too big, JavaScript-only)
is skipped: the result keeps its snippet and `content` stays None. Fetching
never raises; the research agent decides what to do with thin results.
"""

from __future__ import annotations

import logging
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import httpx

with warnings.catch_warnings():
    # trafilatura's own downloader (unused: we download with httpx) probes urllib3's
    # optional SOCKS support on import and warns that PySocks isn't installed.
    warnings.filterwarnings("ignore", message="SOCKS support in urllib3")
    import trafilatura

from contentalchemy.integrations.search import MAX_CONTENT_CHARS, SearchResult, clip
from contentalchemy.integrations.search_cache import SearchCache

logger = logging.getLogger("contentalchemy.fetch")

# An honest bot identity. Sites that block automated clients (often via Cloudflare)
# answer 403; we respect that and skip the page rather than imitate a browser.
USER_AGENT = "Mozilla/5.0 (compatible; ContentAlchemy/0.1; research assistant)"
HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5",
    "Accept-Language": "en-US,en;q=0.9",
}
TIMEOUT_S = 10.0
MAX_BYTES = 3_000_000     # stop downloading past this; real articles are far smaller
MIN_TEXT_CHARS = 300      # less than this after extraction = paywall, cookie wall or JS-only page
MAX_WORKERS = 5
HTML_TYPES = ("text/html", "application/xhtml+xml")


@dataclass
class FetchedPage:
    url: str
    text: str | None       # extracted main text, or None if the page couldn't be used
    error: str | None      # why not, e.g. "HTTP 403", "not HTML (application/pdf)"
    latency_ms: float


class PageFetcher:
    def __init__(self, http: httpx.Client | None = None, timeout_s: float = TIMEOUT_S,
                 max_bytes: int = MAX_BYTES, max_chars: int = MAX_CONTENT_CHARS, cache: SearchCache | None = None):
        self._http = http or httpx.Client(
            timeout=timeout_s, follow_redirects=True, max_redirects=5, headers=HEADERS,
        )
        self.max_bytes = max_bytes
        self.max_chars = max_chars
        self.cache = cache  # None: always download

    def fetch(self, url: str) -> FetchedPage:
        start = time.perf_counter()
        if self.cache is not None and (hit := self.cache.get_page(url)) is not None:
            text, error = hit
            page = FetchedPage(url=url, text=text, error=error, latency_ms=(time.perf_counter() - start) * 1000)
            logger.info("cache hit url=%s chars=%d error=%s", url, len(text or ""), error or "-")
            return page

        text, error = None, None
        try:
            html = self._download(url)
            text = clip(_extract(html), self.max_chars)
            if text is None or len(text) < MIN_TEXT_CHARS:
                text, error = None, "no readable text (paywall, cookie wall or JavaScript page?)"
        except _Skip as e:
            error = str(e)
        except httpx.TimeoutException:
            error = "timed out"
        except httpx.HTTPError as e:
            error = f"network error: {type(e).__name__}"

        page = FetchedPage(url=url, text=text, error=error, latency_ms=(time.perf_counter() - start) * 1000)
        if self.cache is not None:
            self.cache.put_page(url, text, error)
        logger.info("url=%s latency_ms=%.0f chars=%d error=%s",
                    url, page.latency_ms, len(text or ""), error or "-")
        return page

    def fill_content(self, results: list[SearchResult], max_workers: int = MAX_WORKERS) -> list[SearchResult]:
        """Copies of `results` with page text added where it was missing. Order is kept."""
        missing = [r for r in results if not r.content]
        if not missing:
            return list(results)
        with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(missing)))) as pool:
            pages = dict(zip((r.url for r in missing), pool.map(lambda r: self.fetch(r.url), missing)))
        return [
            r if r.content or not pages[r.url].text else r.model_copy(update={"content": pages[r.url].text})
            for r in results
        ]

    def _download(self, url: str) -> str:
        if not url.startswith(("http://", "https://")):
            raise _Skip("not a web URL")
        with self._http.stream("GET", url) as response:
            if response.status_code >= 400:
                raise _Skip(f"HTTP {response.status_code}")
            content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
            if content_type and content_type not in HTML_TYPES:
                raise _Skip(f"not HTML ({content_type})")
            declared = int(response.headers.get("content-length") or 0)
            if declared > self.max_bytes:
                raise _Skip(f"too large ({declared:,} bytes)")
            body = bytearray()
            for chunk in response.iter_bytes():
                body += chunk
                if len(body) > self.max_bytes:
                    raise _Skip(f"too large (over {self.max_bytes:,} bytes)")
            return body.decode(response.encoding or "utf-8", errors="replace")


class _Skip(Exception):
    """The page can't be used; the message says why."""


def _extract(html: str) -> str | None:
    return trafilatura.extract(
        html, output_format="markdown", include_comments=False, include_tables=True, favor_precision=True,
    )
