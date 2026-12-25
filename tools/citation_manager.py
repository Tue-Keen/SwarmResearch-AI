"""The source registry: the only place citations can come from.

Sources enter it when a tool retrieves them. Agents can only refer to registry ids such as
[S3], so a citation to something that was never retrieved cannot survive validation.
"""

from __future__ import annotations

import re
import threading
import unicodedata
from collections.abc import Iterable
from urllib.parse import parse_qsl, urlencode, urlsplit

from models.claim import Claim, Evidence
from models.source import ContentStatus, Source
from tools.safety import sanitise_content

CITATION = re.compile(r"\[(S\d+(?:\s*[,;]\s*S\d+)*)\]")
_ID = re.compile(r"S\d+")
_TRACKING = re.compile(r"^(utm_|fbclid|gclid|mc_|ref$|ref_src$|igshid)", re.I)
MIN_QUOTE_CHARS = 15
_RANK = {ContentStatus.NONE: 0, ContentStatus.SNIPPET: 1, ContentStatus.ABSTRACT: 2, ContentStatus.FULL_TEXT: 3}
# Enough of the public suffix list to keep separate organisations apart.
_TWO_PART_SUFFIX = re.compile(r"\.(co|com|org|net|ac|gov|edu|or|ne|go)\.[a-z]{2}$")


def canonical_url(url: str) -> str:
    parts = urlsplit(url.strip())
    host = (parts.hostname or "").removeprefix("www.")
    query = urlencode(sorted((k, v) for k, v in parse_qsl(parts.query) if not _TRACKING.match(k)))
    return f"{host}{parts.path.rstrip('/')}" + (f"?{query}" if query else "")


def site_of(url: str) -> str:
    host = (urlsplit(url).hostname or "").lower()
    labels = host.split(".")
    return ".".join(labels[-3:] if _TWO_PART_SUFFIX.search(host) else labels[-2:])


def _normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[\u2018\u2019\u201b`]", "'", text)
    text = re.sub(r"[\u201c\u201d]", '"', text)
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)
    return re.sub(r"\s+", " ", text).strip()


def quote_in_text(quote: str, text: str) -> bool:
    """Whether the quote really appears in the text. An ellipsis may join passages, in order."""
    haystack = _normalise(text)
    pieces = [p.strip(" \"'.,;:") for p in re.split(r"\.{3,}|\[\.\.\.\]", _normalise(quote))]
    pieces = [p for p in pieces if p]
    if not pieces or sum(map(len, pieces)) < MIN_QUOTE_CHARS or min(map(len, pieces)) < 8:
        return False
    position = 0
    for piece in pieces:
        found = haystack.find(piece, position)
        if found < 0:
            return False
        position = found + len(piece)
    return True


class SourceRegistry:
    """Thread-safe, deduplicated store of the sources of one research run."""

    def __init__(self, limit: int):
        self.limit = limit
        self._sources: dict[str, Source] = {}
        self._keys: dict[str, str] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _keys_for(source: Source) -> list[str]:
        keys = [f"url:{canonical_url(source.url)}"]
        if source.doi:
            keys.append(f"doi:{source.doi}")
        title = re.sub(r"\W+", " ", source.title.lower()).strip()
        if len(title) > 25:
            # The same paper from two databases, or one article on two addresses of a site.
            scope = "paper" if source.source_type == "academic" else site_of(source.url)
            keys.append(f"title:{scope}:{title}")
        return keys

    def is_known(self, url: str) -> bool:
        with self._lock:
            return f"url:{canonical_url(url)}" in self._keys

    def add(self, source: Source, limit: int | None = None) -> tuple[Source | None, bool]:
        """Add a source. Returns (stored source, whether it is new); (None, False) when full."""
        source.content, flags = sanitise_content(source.content)
        source.injection_flags = sorted({*source.injection_flags, *flags})
        source.title = sanitise_content(source.title)[0] or source.url
        source.publisher = sanitise_content(source.publisher)[0]
        source.author = sanitise_content(source.author)[0] if source.author else None
        keys = self._keys_for(source)
        with self._lock:
            existing_id = next((self._keys[k] for k in keys if k in self._keys), None)
            if existing_id:
                stored = self._sources[existing_id]
                self._merge(stored, source)
                self._keys.update(dict.fromkeys(keys, existing_id))
                return stored, False
            if len(self._sources) >= min(limit or self.limit, self.limit):
                return None, False
            source.id = f"S{len(self._sources) + 1}"
            self._sources[source.id] = source
            self._keys.update(dict.fromkeys(keys, source.id))
            return source, True

    @staticmethod
    def _merge(stored: Source, new: Source) -> None:
        if _RANK[new.content_status] > _RANK[stored.content_status]:
            stored.content = new.content
            stored.content_status = new.content_status
            stored.retrieved_at = new.retrieved_at
            stored.retrieval_error = new.retrieval_error
            stored.injection_flags = new.injection_flags
        for field in ("author", "published_at", "doi", "publisher", "citation_count", "full_text_url"):
            if not getattr(stored, field):
                setattr(stored, field, getattr(new, field))
        stored.credibility_notes = list(dict.fromkeys(stored.credibility_notes + new.credibility_notes))

    def get(self, source_id: str) -> Source | None:
        return self._sources.get(source_id.strip("[] "))

    def all(self) -> list[Source]:
        with self._lock:
            return list(self._sources.values())

    def __len__(self) -> int:
        return len(self._sources)

    def check_evidence(self, evidence: Iterable[Evidence]) -> tuple[list[Evidence], int]:
        """Keep evidence whose quote is in the stored source. Returns (kept, number rejected)."""
        kept: list[Evidence] = []
        rejected = 0
        for item in evidence:
            source = self.get(item.source_id)
            if source and quote_in_text(item.quote, source.content):
                kept.append(item.model_copy(update={"source_id": source.id, "located": True}))
            else:
                rejected += 1
        return kept, rejected

    def independent_origins(self, evidence: Iterable[Evidence]) -> set[str]:
        """Distinct origins: a paper counts by its DOI or title, anything else by its site."""
        origins = set()
        for item in evidence:
            if source := self.get(item.source_id):
                if source.source_type == "academic":
                    origins.add(source.doi or source.title.lower())
                else:
                    origins.add(site_of(source.url))
        return origins


def cited_ids(text: str) -> list[str]:
    ids = [i for group in CITATION.findall(text) for i in _ID.findall(group)]
    return list(dict.fromkeys(ids))


def remove_unknown_citations(text: str, known: set[str]) -> tuple[str, list[str]]:
    """Strip citations to ids that are not in the registry, and any URLs the model typed."""
    unknown: list[str] = []

    def fix(match: re.Match) -> str:
        ids = _ID.findall(match.group(1))
        unknown.extend(i for i in ids if i not in known)
        good = [i for i in ids if i in known]
        return f"[{', '.join(good)}]" if good else ""

    text = CITATION.sub(fix, text)
    text = re.sub(r"!?\[([^\]]*)\]\((?:https?:|www\.)[^)]*\)", r"\1", text)
    for url in re.findall(r"https?://[^\s)\]>]+", text):
        unknown.append(url)
        text = text.replace(url, "")
    text = re.sub(r"[ \t]+([.,;:])", r"\1", text)
    return text, list(dict.fromkeys(unknown))


def link_citations(text: str, sources: dict[str, Source]) -> str:
    """Turn [S1, S2] into Markdown links to the actual source URLs."""

    def link(match: re.Match) -> str:
        ids = [i for i in _ID.findall(match.group(1)) if i in sources]
        return " ".join(f"[[{i}]]({_safe_url(sources[i].url)})" for i in ids)

    return CITATION.sub(link, text)


def _safe_url(url: str) -> str:
    return url.replace(" ", "%20").replace("(", "%28").replace(")", "%29")


def format_reference(source: Source) -> str:
    access = {
        ContentStatus.FULL_TEXT: "page text retrieved",
        ContentStatus.ABSTRACT: "abstract only",
        ContentStatus.SNIPPET: "search excerpt only; the page itself was not retrieved",
        ContentStatus.NONE: "metadata only",
    }[source.content_status]
    title = source.title.replace("[", "(").replace("]", ")")
    parts = [
        source.author,
        f"({(source.published_at or 'n.d.')[:10]})",
        f"[{title}]({_safe_url(source.url)}).",
        f"{source.publisher}." if source.publisher else None,
        f"Retrieved {source.retrieved_at[:10]}; {access}.",
    ]
    return " ".join(p for p in parts if p)


def supporting_ids(claims: Iterable[Claim]) -> list[str]:
    return list(dict.fromkeys(e.source_id for c in claims for e in c.evidence))
