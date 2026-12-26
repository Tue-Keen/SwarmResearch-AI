"""Readable text and metadata from permitted web pages."""

from __future__ import annotations

import html
import io
import json
import logging
import re
import threading
from urllib.parse import unquote, urlsplit
from urllib.robotparser import RobotFileParser

from bs4 import BeautifulSoup, Comment
from pydantic import BaseModel
from pypdf import PdfReader

from tools.http_client import FetchError, HostPaused, HttpClient
from tools.safety import UnsafeUrlError, sanitise_content

# pypdf logs every oddity in a malformed file.
logging.getLogger("pypdf").setLevel(logging.ERROR)

ROBOTS_AGENT = "tueswarm"
MIN_TEXT = 200
_HIDDEN = re.compile(
    r"display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0(?![.\d])|opacity\s*:\s*0(?![.\d])", re.I
)
_NOISE = [
    "input",
    "select",
    "textarea",
    "script",
    "style",
    "noscript",
    "template",
    "svg",
    "iframe",
    "nav",
    "footer",
    "aside",
    "button",
]


class PageContent(BaseModel):
    url: str
    title: str = ""
    doi: str | None = None
    publisher: str = ""
    author: str | None = None
    published_at: str | None = None
    text: str = ""
    injection_flags: list[str] = []


class WebpageExtractor:
    def __init__(self, http: HttpClient, respect_robots: bool = True, pdf_max_pages: int = 60):
        self.http = http
        self.respect_robots = respect_robots
        self.pdf_max_pages = pdf_max_pages
        self._robots: dict[str, RobotFileParser | None] = {}
        self._lock = threading.Lock()

    def extract(self, url: str) -> PageContent:
        """Fetch and parse a page. Raises FetchError whenever it was not really read."""
        try:
            if self.respect_robots and not self._allowed(url):
                raise FetchError("robots.txt does not permit fetching this page")
            final_url, content_type, body = self.http.fetch_public(url)
            # A redirect may land on a page whose site disallows it.
            if self.respect_robots and final_url != url and not self._allowed(final_url):
                raise FetchError("robots.txt does not permit fetching this page")
        except UnsafeUrlError as error:
            raise FetchError(f"Blocked: {error}") from error
        if "pdf" in content_type or body.startswith(b"%PDF-"):
            return parse_pdf(body, final_url, self.pdf_max_pages)
        if "html" not in content_type and "text/plain" not in content_type:
            raise FetchError(f"Unsupported content type: {content_type.split(';')[0] or 'unknown'}")
        page = parse_html(body, final_url)
        if len(page.text) < MIN_TEXT:
            raise FetchError("The page has no readable text (it may need JavaScript or a login)")
        return page

    def _allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        with self._lock:
            known = origin in self._robots
        if not known:
            parser: RobotFileParser | None = RobotFileParser()
            try:
                _, _, body = self.http.fetch_public(f"{origin}/robots.txt")
                parser.parse(body.decode("utf-8", "replace").splitlines())
            except HostPaused:
                raise  # This says nothing about robots.txt, so it must not be remembered as an answer.
            except FetchError as error:
                # RFC 9309: a missing file (4xx) means no restrictions, a server failure means stop.
                missing = error.status is not None and 400 <= error.status < 500
                parser = None if missing and error.status != 429 else _deny_all()
            with self._lock:
                self._robots[origin] = parser
        parser = self._robots[origin]
        return parser is None or parser.can_fetch(ROBOTS_AGENT, url)


def _deny_all() -> RobotFileParser:
    parser = RobotFileParser()
    parser.parse(["User-agent: *", "Disallow: /"])
    return parser


def parse_html(body: bytes | str, url: str) -> PageContent:
    soup = BeautifulSoup(body, "html.parser")
    meta = _metadata(soup)
    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()
    for tag in soup(_NOISE):
        tag.decompose()
    # Text a human cannot see is the usual hiding place for prompt injection.
    for tag in soup.find_all(True):
        if tag.attrs is None:
            continue
        hidden = "hidden" in tag.attrs or tag.get("aria-hidden") == "true"
        if hidden or _HIDDEN.search(str(tag.get("style") or "")):
            tag.decompose()
    root = soup.find("article") or soup.find("main") or soup.body or soup
    if len(root.get_text(strip=True)) < MIN_TEXT:
        root = soup.body or soup
    lines = []
    blocks = root.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "th", "blockquote", "pre", "dd"])
    for block in blocks:
        if block.find(["p", "li", "td", "blockquote"]):
            continue
        line = re.sub(r"\s+", " ", block.get_text(" ")).strip()
        if line:
            lines.append(line)
    text = "\n".join(lines) if lines else root.get_text("\n", strip=True)
    text, flags = sanitise_content(text)
    clean = {k: sanitise_content(v)[0] if v else v for k, v in meta.items()}
    clean["doi"] = find_doi(meta["doi"] or "") or find_doi(url)
    clean["publisher"] = clean["publisher"] or (urlsplit(url).hostname or "").removeprefix("www.")
    return PageContent(url=url, text=text, injection_flags=flags, **clean)


def parse_pdf(body: bytes, url: str, max_pages: int) -> PageContent:
    """Text of a PDF. Scanned documents have none, which is reported rather than hidden.

    The file's own title and author fields are ignored: they are often leftovers from a template.
    """
    try:
        reader = PdfReader(io.BytesIO(body))
        if reader.is_encrypted and not reader.decrypt(""):
            raise FetchError("The PDF is password protected")
        pages = [reader.pages[i].extract_text() or "" for i in range(min(len(reader.pages), max_pages))]
    except FetchError:
        raise
    except Exception as error:  # pypdf raises many types on damaged or hostile files
        raise FetchError(f"The PDF could not be read ({type(error).__name__})") from error
    text, flags = sanitise_content("\n".join(_reflow(page) for page in pages))
    if len(text) < MIN_TEXT:
        raise FetchError("The PDF has no readable text (it may be a scan)")
    return PageContent(
        url=url,
        publisher=(urlsplit(url).hostname or "").removeprefix("www."),
        text=text,
        injection_flags=flags,
    )


def find_doi(text: str) -> str | None:
    match = re.search(r"\b10\.\d{4,9}/[^\s\"<>?#&]+", unquote(text))
    return match.group().rstrip(".,;)/").lower() if match else None


def _reflow(page: str) -> str:
    """Join a page's short lines into paragraphs of a few sentences."""
    text = re.sub(r"(?<=[a-z])-\s*\n\s*(?=[a-z])", "", page)
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])", re.sub(r"\s+", " ", text).strip())
    return "\n".join(" ".join(sentences[i : i + 4]) for i in range(0, len(sentences), 4))


def _metadata(soup: BeautifulSoup) -> dict:
    def meta(*names: str) -> str:
        for name in names:
            tag = soup.find("meta", attrs={"property": name}) or soup.find("meta", attrs={"name": name})
            if tag and tag.get("content"):
                return str(tag["content"]).strip()
        return ""

    title = meta("og:title", "citation_title") or (soup.title.get_text(strip=True) if soup.title else "")
    author = meta("author", "article:author", "citation_author")
    published = meta(
        "article:published_time", "citation_publication_date", "date", "dc.date", "DC.date.issued", "pubdate"
    )
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.get_text())
        except ValueError:
            continue
        items = data if isinstance(data, list) else [data]
        for item in [i for i in items if isinstance(i, dict)]:
            published = published or str(item.get("datePublished") or "")
            who = item.get("author")
            who = who[0] if isinstance(who, list) and who else who
            author = author or str(who.get("name") or "" if isinstance(who, dict) else who or "")
    if not published and (tag := soup.find("time", attrs={"datetime": True})):
        published = str(tag["datetime"])
    if author.startswith("http"):
        author = ""
    return {
        "doi": meta("citation_doi", "dc.identifier", "DC.Identifier"),
        # Some sites escape their titles twice.
        "title": html.unescape(title)[:300],
        "publisher": meta("og:site_name")[:200],
        "author": author[:200] or None,
        "published_at": published[:40] or None,
    }
