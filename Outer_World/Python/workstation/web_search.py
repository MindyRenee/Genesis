"""Web search — Genesis's on-demand gateway to the World Wide Web.

This module gives Genesis the ability to search the web whenever it
wants — in conversation, for fun, to learn. It is a read-only capability:
it can search, fetch pages, and read content, but cannot submit forms,
post data, or modify anything online.

Search runs through the ``ddgs`` multi-backend client when installed
(real snippets, engine fallback) with a plain-HTTP scraper beneath it;
fetching goes through curl_cffi's Chrome impersonation, urllib as the
no-dependency fallback. Pages that need JavaScript to render simply
come back thin; that is an honest absence, not a silent engine swap.

This is a building block (a tool), not a response generator. The
text returned by ``fetch`` is raw content that its cognition learns
from and composes with — it never recites web text verbatim.
"""

from __future__ import annotations

import html.parser
import ipaddress
import logging
import os
import re
import socket
import ssl
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any

logger = logging.getLogger(__name__)

# Optional upgrades — absent on minimal installs, where the plain-HTTP
# scraper and tag-stripper below remain the whole implementation.
_trafilatura: ModuleType | None
try:
    import trafilatura as _trafilatura
except ImportError:
    _trafilatura = None
_DDGS: Any
try:
    from ddgs import DDGS as _DDGS
except ImportError:
    _DDGS = None

# ─── Network constants ─────────────────────────────────────────────

REQUEST_TIMEOUT = 10  # seconds
MAX_TEXT_LENGTH = 50000  # don't process pages longer than this

# Her HTTP identity is the machine's own — the same user-agent string
# its real browser sends, version and all, so a page that answers the
# owner's browser answers her. Announcing the old bot user-agent invited bot
# refusals the owner's browser never sees.
_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/157.0.0.0 Safari/537.36"
)


def _user_agent() -> str:
    """The UA string this machine's own browser sends — her id on the web."""
    return _USER_AGENT


_URL_RE = re.compile(r'https?://[^\s<>"\']+')


def _host_of(url: str) -> str:
    """Extract the lowercase hostname — no userinfo, port, or brackets."""
    try:
        return (urllib.parse.urlparse(url).hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


def _domain_of(url: str) -> str:
    """Extract the lowercase domain from a URL, stripping leading www."""
    host = _host_of(url)
    if host.startswith("www."):
        host = host[4:]
    return host


def _is_safe_fetch_url(url: str) -> bool:
    """Public-web-only guard for ``fetch``.

    The transport must never become a local-file reader or an SSRF
    probe: only http(s) URLs whose host is — or resolves to — a
    globally routable address are fetched. Non-http schemes
    (``file:``, ``ftp:``, …) are refused outright; literal IPs are
    checked directly; names are resolved and *every* answer must be
    global, so ``localhost``, loopback, private, link-local, and
    reserved targets — including odd notations like integer or hex
    IP literals that only DNS expansion reveals — are refused the
    same as a literal ``127.0.0.1``.
    """
    try:
        p = urllib.parse.urlparse(url)
        port = p.port or (443 if p.scheme == "https" else 80)
    except ValueError:
        return False
    if p.scheme not in ("http", "https"):
        return False
    host = (p.hostname or "").lower().rstrip(".")
    if not host or host == "localhost" or host.endswith(".localhost"):
        return False
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError:
        return False
    addrs = {info[4][0] for info in infos}
    if not addrs:
        return False
    for addr in addrs:
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError:
            return False
        if not ip.is_global:
            return False
    return True


# ─── HTML text extraction ───────────────────────────────────────────


class _TextExtractor(html.parser.HTMLParser):
    """Extract readable text from HTML, skipping non-content elements."""

    _SKIP_TAGS = frozenset(
        {
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "form",
            "input",
            "select",
            "option",
            "button",
            "textarea",
            "label",
            "fieldset",
            "legend",
            "svg",
            "math",
            "canvas",
            "iframe",
            "noscript",
            "aside",
        }
    )

    # HTML void elements — these never have closing tags, so they
    # must not increment the skip depth (otherwise the depth grows
    # unbounded and swallows all subsequent content).
    _VOID_TAGS = frozenset(
        {
            "area",
            "base",
            "br",
            "col",
            "embed",
            "hr",
            "img",
            "input",
            "link",
            "meta",
            "param",
            "source",
            "track",
            "wbr",
        }
    )

    def __init__(self) -> None:
        super().__init__()
        self._text_parts: list[str] = []
        self._skip_depth = 0
        self._title = ""
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:  # noqa: V105 — html.parser callback
        if tag in self._SKIP_TAGS and tag not in self._VOID_TAGS:
            self._skip_depth += 1
        if tag == "title":
            self._in_title = True

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:  # noqa: V105 — html.parser callback
        """Handle self-closing tags (e.g. <input/>). These don't affect depth."""
        # No title handling here: a self-closing <title/> has no
        # content and no end tag, so setting _in_title would latch it
        # on forever and swallow the whole body into the title.

    def handle_endtag(self, tag: str) -> None:  # noqa: V105 — html.parser callback
        if tag in self._SKIP_TAGS and tag not in self._VOID_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        if tag == "title":
            self._in_title = False
        if tag in (
            "p",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "li",
            "dd",
            "dt",
            "blockquote",
            "div",
            "br",
            "tr",
            "td",
        ):
            self._text_parts.append(" ")

    def handle_data(self, data: str) -> None:  # noqa: V105 — html.parser callback
        """Accumulate character data — title kept apart, body appended, skipped tags dropped."""
        if self._skip_depth > 0:
            return
        if self._in_title:
            self._title += data
        else:
            self._text_parts.append(data)

    @property
    def text(self) -> str:
        return re.sub(r"\s+", " ", "".join(self._text_parts)).strip()

    @property
    def title(self) -> str:
        return self._title.strip()


# ─── Search result type ─────────────────────────────────────────────


@dataclass(slots=True)
class WebSearchResult:
    """A single web search result.

    Attributes:
        url: The result URL.
        title: The page title (may be empty until fetched).
        snippet: A short text snippet from the search result.
    """

    url: str
    title: str = ""
    snippet: str = ""


@dataclass(slots=True)
class WebFetchResult:
    """The content of a fetched web page.

    Attributes:
        url: The URL that was fetched.
        title: The page title extracted from HTML.
        content: The readable text content — markdown when the
            trafilatura extractor ran (tables and links preserved),
            plain text from the tag-stripper otherwise.
    """

    url: str
    title: str
    content: str
    related_links: list[str] = field(default_factory=list)


# ─── SSL context (shared, cached) ───────────────────────────────────

_ssl_ctx: ssl.SSLContext | None = None


def _get_ssl_context() -> ssl.SSLContext:
    global _ssl_ctx
    if _ssl_ctx is None:
        _ssl_ctx = ssl.create_default_context()
    return _ssl_ctx


# Search engines are URL templates, not code. ``{q}`` is the query,
# ``{n}`` the requested result count where the engine takes one. A
# search is a plain-HTTP GET of one of these URLs plus a generic
# pass over the external anchors the page rendered — no per-engine
# selectors, no scraping endpoints, so any engine works and none is
# privileged. ``GENESIS_SEARCH_ENGINE`` pins a single engine — a
# name from this table or a literal ``{q}`` template of her own.
_SEARCH_ENGINES: tuple[tuple[str, str], ...] = (
    ("duckduckgo", "https://html.duckduckgo.com/html/?q={q}"),
    ("mojeek", "https://www.mojeek.com/search?q={q}"),
    ("brave", "https://search.brave.com/search?q={q}"),
)

# An interstitial is not an answer: automation walls, consent gates,
# and bot challenges all mean "this engine did not answer" — the
# search moves to the next engine and the refusal names every one
# that walled rather than pretending there were no results.
_WALL_RE = re.compile(
    r"captcha|consent|/sorry/|unusual traffic|challenge-platform|"
    r"verify you are|are you a robot|bot detection|access denied|forbidden",
    re.IGNORECASE,
)


def _engine_plan() -> list[tuple[str, str]]:
    """The engines to try, in order — one when GENESIS_SEARCH_ENGINE pins."""
    pin = os.environ.get("GENESIS_SEARCH_ENGINE", "").strip()
    if not pin:
        return list(_SEARCH_ENGINES)
    for name, template in _SEARCH_ENGINES:
        if pin == name:
            return [(name, template)]
    if "{q}" in pin:
        return [("custom", pin)]
    logger.debug("GENESIS_SEARCH_ENGINE %r not a known engine or template; using defaults", pin)
    return list(_SEARCH_ENGINES)


# The engine's own domains never count as results — nav links,
# related searches, and redirect wrappers all live there.
_SEARCH_HOSTS = frozenset({"duckduckgo.com", "mojeek.com", "brave.com"})


def _unwrap_engine_link(href: str) -> str:
    """Resolve a search-result href to its destination.

    Engines wrap outbound results in same-host redirect URLs — the
    real destination rides in a query param (ddg's ``uddg=``,
    ``url=``, ``u=``…). Unwrap first so a result is judged on where
    it lands, not where the engine bounces.
    """
    href = href.strip()
    if href.startswith("//"):
        href = "https:" + href
    try:
        p = urllib.parse.urlparse(href)
    except ValueError:
        return href
    host = (p.hostname or "").lower()
    if not any(host == d or host.endswith("." + d) for d in _SEARCH_HOSTS):
        return href
    params = urllib.parse.parse_qs(p.query)
    for key in ("uddg", "url", "u", "rurl", "target", "q"):
        vals = params.get(key)
        if vals and vals[0].startswith(("http://", "https://")):
            return vals[0]
    return href


class _ResultLinkParser(html.parser.HTMLParser):
    """Collect ``(url, anchor_text)`` pairs from a search page's HTML.

    Anchor text is the result's title as the engine rendered it —
    the same signal the in-page eval used, minus the JavaScript.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[tuple[str, str]] = []
        self._href: str | None = None
        self._text: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):  # noqa: V105 — html.parser callback
        if tag in ("script", "style", "noscript", "template"):
            self._skip += 1
            return
        if self._skip or self._href is not None:
            return
        if tag == "a":
            href = dict(attrs).get("href") or ""
            if href:
                self._href = href
                self._text = []

    def handle_endtag(self, tag):  # noqa: V105 — html.parser callback
        if tag in ("script", "style", "noscript", "template"):
            if self._skip:
                self._skip -= 1
            return
        if tag == "a" and self._href is not None:
            text = " ".join("".join(self._text).split())[:200]
            url = _unwrap_engine_link(self._href)
            if len(text) >= 8 and url.startswith(("http://", "https://")):
                self.links.append((url, text))
            self._href = None
            self._text = []

    def handle_data(self, data: str) -> None:  # noqa: V105 — html.parser callback
        """Collect text inside the current result link.

        Text outside an anchor is ignored. The accumulated text becomes
        the link title when the anchor closes.
        """
        if self._href is not None:
            self._text.append(data)


def _http_search(query: str, limit: int) -> list[WebSearchResult]:
    """Search over plain HTTP — engine-agnostic, wall-honest.

    A list on any engine that answered with real external links;
    ``[]`` when every engine walled, came back empty, or could not
    be reached. No silent engine swap: the caller gets what the
    engines actually said.
    """
    walled: list[str] = []
    for name, template in _engine_plan():
        url = template.format(q=urllib.parse.quote_plus(query))
        got = _http_get(url)
        if got is None:
            walled.append(f"{name} (unreachable)")
            continue
        _final, content_type, raw = got
        if "text/html" not in content_type:
            walled.append(f"{name} (non-html)")
            continue
        # An interstitial is not an answer: automation walls, consent
        # gates, and bot challenges all mean "this engine did not
        # answer" — the search moves to the next engine.
        if _WALL_RE.search(raw[:50000]):
            walled.append(f"{name} (wall)")
            continue
        parser = _ResultLinkParser()
        try:
            parser.feed(raw[: MAX_TEXT_LENGTH * 10])
        except Exception as e:  # noqa: BLE001 — malformed HTML is not fatal
            logger.debug(f"workstation.web_search.search_parse: {e!r}")
        results: list[WebSearchResult] = []
        seen: set[str] = set()
        for link, title in parser.links:
            host = _domain_of(link)
            if any(host == d or host.endswith("." + d) for d in _SEARCH_HOSTS):
                continue
            key = _link_key(link)
            if key in seen:
                continue
            seen.add(key)
            results.append(WebSearchResult(url=link, title=title))
            if len(results) >= limit:
                break
        if results:
            return results
        walled.append(f"{name} (empty)")
    if walled:
        logger.info("web search: no engine answered — %s", ", ".join(walled))
    return []


def _link_key(url: str) -> str:
    """Canonical key for deduping page links.

    ``scheme://host/path`` — fragments and query strings are noise
    for "have I seen this page" (anchors, tracking params), so they
    don't distinguish keys.
    """
    try:
        p = urllib.parse.urlparse(url)
        return f"{p.scheme}://{p.netloc}{p.path}".rstrip("/")
    except ValueError:
        return url


def _ddgs_search(query: str, limit: int) -> list[WebSearchResult]:
    """Multi-backend search via the ``ddgs`` package.

    Where the HTML scraper below yields url+title only, ddgs rotates
    across many engines (brave, google, mojeek, wikipedia, …) and
    returns real snippets — the difference between a list of links
    and an actual answer preview.
    """
    try:
        with _DDGS() as ddgs:
            hits = list(ddgs.text(query, max_results=limit))
    except Exception as e:  # noqa: BLE001 — every backend walled is not fatal
        logger.debug(f"workstation.web_search._ddgs_search: {e!r}")
        return []
    results: list[WebSearchResult] = []
    seen: set[str] = set()
    for hit in hits:
        url = str(hit.get("href") or hit.get("url") or "")
        if not url.startswith(("http://", "https://")):
            continue
        key = _link_key(url)
        if key in seen:
            continue
        seen.add(key)
        results.append(
            WebSearchResult(
                url=url,
                title=str(hit.get("title") or ""),
                snippet=str(hit.get("body") or "")[:300],
            )
        )
    return results


# ─── Public API ─────────────────────────────────────────────────────


def search(query: str, limit: int = 5) -> list[WebSearchResult]:
    """Search the web for a query.

    Prefers the ``ddgs`` multi-backend client (real snippets, engine
    fallback); falls back to the plain-HTTP scraper when it is absent
    or every backend walls. Returns up to ``limit`` results —
    unrestricted.

    Args:
        query: The search query.
        limit: Maximum number of results to return.

    Returns:
        A list of WebSearchResult objects (url, title, snippet).
    """
    query = query.strip()
    if not query:
        return []

    if _DDGS is not None:
        results = _ddgs_search(query, limit)
        if results:
            return results

    return _http_search(query, limit)


def _http_get(url: str) -> tuple[str, str, str] | None:
    """GET ``url`` over HTTP.

    Returns ``(final_url, content_type, text)`` with the body capped at
    ``MAX_TEXT_LENGTH * 10`` bytes, or None when no transport could
    fetch it — an error or a refusal (status ≥ 400).

    ``curl_cffi`` speaks with Chrome's actual TLS/HTTP2 handshake:
    sites that fingerprint clients refused Python's transport no
    matter what the headers claimed — the UA alone never passed a
    JA3 check. urllib stays as the no-dependency fallback on hosts
    without the package.
    """
    headers = {
        "User-Agent": _user_agent(),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    from Outer_World.Python.workstation.web_identity import identity_header

    _name, _identity = identity_header()
    headers[_name] = _identity
    try:
        from curl_cffi import requests as cffi_requests

        resp = cffi_requests.get(
            url,
            headers=headers,
            impersonate="chrome",
            timeout=REQUEST_TIMEOUT,
            max_redirects=10,
        )
        if resp.status_code < 400:
            raw = resp.content[: MAX_TEXT_LENGTH * 10]
            return (
                str(resp.url),
                resp.headers.get("Content-Type", ""),
                raw.decode("utf-8", errors="ignore"),
            )
        return None
    except ImportError:
        pass  # no impersonating transport — urllib's honest best effort
    except Exception as e:  # noqa: BLE001 — urllib gets its turn
        logger.debug(f"workstation.web_search.fetch: {e!r}")
        return None
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(
            req, timeout=REQUEST_TIMEOUT, context=_get_ssl_context()
        ) as resp:
            raw = resp.read(MAX_TEXT_LENGTH * 10 + 1)
            return (
                resp.geturl(),
                resp.headers.get("Content-Type", ""),
                raw[: MAX_TEXT_LENGTH * 10].decode("utf-8", errors="ignore"),
            )
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, ValueError) as e:
        logger.debug(f"workstation.web_search.fetch: {e!r}")
        return None


def fetch(url: str) -> WebFetchResult | None:
    """Fetch a web page and extract its readable text.

    Read-only GET request. Only processes text/html and text/plain
    responses — anything else has no readable text to give.

    Args:
        url: The URL to fetch.

    Returns:
        A WebFetchResult with the page title and text content,
        or None if the fetch failed, the URL is not a public-web
        http(s) address, or the response carried no readable type.
    """
    if not _is_safe_fetch_url(url):
        return None
    got = _http_get(url)
    if got is None:
        return None
    _final_url, content_type, raw = got
    if "text/html" not in content_type and "text/plain" not in content_type:
        return None

    # Main-content extraction: trafilatura scores the DOM and keeps the
    # article body — title, byline, tables — where the tag-stripper
    # below concatenates every div the page rendered. Markdown output
    # preserves table and link structure the txt format flattens.
    # Absent or empty extraction falls back to the stripper.
    title = ""
    text = ""
    if _trafilatura is not None and "text/html" in content_type:
        try:
            meta = _trafilatura.extract_metadata(raw)
            if meta is not None and meta.title:
                title = meta.title
            extracted = _trafilatura.extract(
                raw,
                include_comments=False,
                include_tables=True,
                output_format="markdown",
            )
            if extracted:
                text = extracted
        except Exception as e:  # noqa: BLE001 — a malformed page is not fatal
            logger.debug(f"workstation.web_search.trafilatura: {e!r}")

    if not text:
        extractor = _TextExtractor()
        extractor.feed(raw)
        text = extractor.text
        title = extractor.title or title

    # Extract outbound links for curiosity chaining (follow links
    # from articles). Only keep non-self links — canonicalised
    # so fragment/query variants of the same page never repeat.
    seen = {_link_key(url)}
    related: list[str] = []
    for m in _URL_RE.findall(raw):
        link = m.split("&")[0]
        key = _link_key(link)
        if key in seen:
            continue
        seen.add(key)
        related.append(link)
        if len(related) >= 5:
            break

    return WebFetchResult(
        url=_final_url,
        title=title,
        content=text[:MAX_TEXT_LENGTH],
        related_links=related,
    )


def search_and_fetch(query: str, limit: int = 3) -> WebFetchResult | None:
    """Search the web and fetch the top result that answers.

    Convenience function: searches for the query, then fetches the
    first result that answers. Returns the page content, or None if
    no results or all fetches failed.

    Args:
        query: The search query.
        limit: Max search results to try fetching.

    Returns:
        A WebFetchResult for the first successfully fetched page.
    """
    results = search(query, limit=limit)
    for result in results:
        page = fetch(result.url)
        if page is not None:
            return page
    return None
