"""The source registry: the only place citations can come from.

Sources enter it when a tool retrieves them. Agents can only refer to registry ids such as
[S3], so a citation to something that was never retrieved cannot survive validation.
"""

from __future__ import annotations

import hashlib
import re
import threading
import unicodedata
from collections.abc import Iterable
from urllib.parse import parse_qsl, urlencode, urlsplit

from models.claim import Claim, Evidence
from models.source import ContentStatus, Source
from tools.safety import REMOVED, sanitise_content

CITATION = re.compile(r"\[(S\d+(?:\s*[,;]\s*S\d+)*)\]")
_ID = re.compile(r"S\d+")
# Any bracket or parenthesis holding only source ids, claim ids and joining words.
_LOOSE = re.compile(
    r"[\[(]\s*((?:(?:sources?|claims?|see|and|also|[SCD]\d+)\b|[\s,;&+\u2013-])*?\bS\d+\b"
    r"(?:(?:sources?|claims?|see|and|also|[SCD]\d+)\b|[\s,;&+\u2013-])*)[\])]",
    re.IGNORECASE,
)
_RANGE = re.compile(r"S(\d+)\s*[-\u2013]\s*S?(\d+)", re.IGNORECASE)
_TRACKING = re.compile(r"^(utm_|fbclid|gclid|mc_|ref$|ref_src$|igshid)", re.I)
MIN_QUOTE_CHARS = 15
_RANK = {ContentStatus.NONE: 0, ContentStatus.SNIPPET: 1, ContentStatus.ABSTRACT: 2, ContentStatus.FULL_TEXT: 3}
# Enough of the public suffix list to keep separate organisations apart.
_TWO_PART_SUFFIX = re.compile(r"\.(co|com|org|net|ac|gov|edu|or|ne|go)\.[a-z]{2}$")


def canonical_url(url: str) -> str:
    parts = urlsplit(url.strip())
    host = (parts.hostname or "").removeprefix("www.")
    query = urlencode(
        sorted((k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if not _TRACKING.match(k))
    )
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
    text = re.sub(r"\s+(?=[,.;:!?)\]])|(?<=[(\[])\s+", "", text)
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
        # Whole words and numbers only: "rose to 3" is not in "rose to 35" or "rose to 3.5".
        found = re.compile(rf"(?<!\w){re.escape(piece)}(?!\w|[.,]\d)").search(haystack, position)
        if not found:
            return False
        position = found.end()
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
        if source.source_type == "academic":
            # The same paper from two databases. "Title - PubMed" is still "Title".
            title = re.sub(r"\s+[-|\u2013\u2014]\s+[^-|\u2013\u2014]{2,40}$", "", source.title)
            title = re.sub(r"\W+", " ", title.lower()).strip()
            if len(title) > 25 and REMOVED not in source.title:
                keys.append(f"title:{title}")
        elif len(source.content) > 400:
            # One article on two addresses. A shared title alone is not enough: "Monthly report".
            keys.append(f"text:{hashlib.sha256(_normalise(source.content[:4000]).encode()).hexdigest()}")
        return keys

    def _find(self, source: Source, keys: list[str]) -> str | None:
        for key in keys:
            found = self._keys.get(key)
            other = self._sources[found].doi if found else None
            if found and not (source.doi and other and source.doi != other):
                return found
        return None

    def restore(self, sources: list[Source]) -> None:
        """Refill an empty registry from a saved run, keeping each source's id."""
        with self._lock:
            for source in sources:
                self._sources[source.id] = source
                for key in self._keys_for(source):
                    self._keys.setdefault(key, source.id)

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
            existing_id = self._find(source, keys)
            if existing_id:
                stored = self._sources[existing_id]
                self._merge(stored, source)
                for key in keys:
                    self._keys.setdefault(key, existing_id)
                return stored, False
            if len(self._sources) >= min(limit or self.limit, self.limit):
                return None, False
            source.id = f"S{len(self._sources) + 1}"
            self._sources[source.id] = source
            for key in keys:
                self._keys.setdefault(key, source.id)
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
        """Distinct origins: a paper with a DOI counts as itself, anything else by its site.

        Papers by the same authors count once. They are often the preprint and the published
        version of one study, which have different DOIs. So do pages with the same long title, such as
        a paper and a summary of it on another site.
        """
        origins: set[str] = set()
        titles: list[str] = []
        teams: list[set[str]] = []
        for item in evidence:
            if not (source := self.get(item.source_id)):
                continue
            origin = source.doi or site_of(source.url)
            words = re.findall(r"[^\W_]+", source.title.lower())
            title = f" {' '.join(words)} "
            if any(_same_title(title, other) for other in titles):
                continue
            if source.doi and origin not in origins:
                team = set(re.findall(r"[^\W\d_]{3,}", (source.author or "").lower()))
                if team and any(team <= other or other <= team for other in teams):
                    continue
                if team:
                    teams.append(team)
            origins.add(origin)
            titles.append(title)
        return origins


def _same_title(a: str, b: str) -> bool:
    """One title within the other. Short ones are too common to mean the same work."""
    shorter, longer = sorted((a, b), key=len)
    return len(shorter.split()) >= 5 and shorter in longer


def cited_ids(text: str) -> list[str]:
    ids = [i for group in CITATION.findall(text) for i in _ID.findall(group)]
    return list(dict.fromkeys(ids))


def normalise_citations(text: str) -> str:
    """Rewrite the citation styles models use, such as (S1) or [S1 and S2], as [S1, S2]."""

    def expand(match: re.Match) -> str:
        first, last = int(match.group(1)), int(match.group(2))
        if not first < last <= first + 30:
            return f"S{first}, S{last}"
        return ", ".join(f"S{i}" for i in range(first, last + 1))

    def rewrite(match: re.Match) -> str:
        ids = [i.upper() for i in re.findall(r"S\d+", _RANGE.sub(expand, match.group(1)), re.IGNORECASE)]
        return f"[{', '.join(dict.fromkeys(ids))}]"

    text = re.sub(r"\[(S\d+)\]\(https?:[^)]*\)", r"[\1]", text, flags=re.IGNORECASE)
    return _LOOSE.sub(rewrite, text)


def remove_unknown_citations(text: str, known: set[str]) -> tuple[str, list[str]]:
    """Strip citations to ids that are not in the registry, and any URLs the model typed."""
    unknown: list[str] = []
    text = normalise_citations(text)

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
    text = re.sub(r"(?<=\S)  +", " ", text)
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
