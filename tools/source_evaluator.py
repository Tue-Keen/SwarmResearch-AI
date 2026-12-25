"""Rule-based source scoring. Transparent and repeatable, and never proof that a claim is true."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from urllib.parse import urlsplit

from models.source import ContentStatus, Source, SourceScore, SourceType

DISCLAIMER = "Scores describe the source, not the truth of any claim in it."

WEIGHTS = {
    "authority": 0.25,
    "relevance": 0.20,
    "recency": 0.10,
    "evidence_quality": 0.20,
    "transparency": 0.10,
    "independence": 0.15,
}

_OFFICIAL = re.compile(
    r"(\.gov|\.mil|\.int|\.europa\.eu|\.gov\.[a-z]{2}|\.gc\.ca|\.gouv\.fr)$"
    r"|(^|\.)(who\.int|oecd\.org|worldbank\.org|imf\.org|un\.org|iea\.org)$"
)
_ACADEMIC = re.compile(
    r"(\.edu|\.ac\.[a-z]{2}|\.edu\.[a-z]{2})$"
    r"|(^|\.)(doi\.org|arxiv\.org|nature\.com|science\.org|sciencedirect\.com|springer\.com|"
    r"ncbi\.nlm\.nih\.gov|plos\.org|jstor\.org|wiley\.com|biorxiv\.org|medrxiv\.org)$"
)
_NEWS = re.compile(
    r"(^|\.)(reuters\.com|apnews\.com|bbc\.(com|co\.uk)|nytimes\.com|washingtonpost\.com|wsj\.com|"
    r"ft\.com|economist\.com|theguardian\.com|npr\.org|bloomberg\.com|aljazeera\.com|dw\.com|"
    r"propublica\.org|politico\.com|axios\.com)$"
)
_REFERENCE = re.compile(r"(^|\.)(wikipedia\.org|britannica\.com)$")
_USER_CONTENT = re.compile(
    r"(^|\.)(medium\.com|substack\.com|reddit\.com|quora\.com|blogspot\.com|wordpress\.com|"
    r"facebook\.com|x\.com|twitter\.com|linkedin\.com|youtube\.com|tiktok\.com)$"
)
_PREPRINT = re.compile(r"arxiv|biorxiv|medrxiv|preprint|ssrn|research square|10\.21203/|10\.20944/|osf\.io", re.I)
_PROMOTIONAL = re.compile(r"\b(sponsored|advertorial|press release|buy now|affiliate links?)\b", re.I)
_STOP = frozenset(
    (
        "the and for with are was were from that this what how why which does did has have had its their "
        "there than into about between can could should would"
    ).split()
)


# These weigh many studies, so they answer a question better than any one of them.
REVIEW = re.compile(r"\b(systematic review|meta-?\s?analy|umbrella review)", re.IGNORECASE)


def is_published_review(source: Source) -> bool:
    """A systematic review or meta-analysis that is neither a preprint nor retracted."""
    return bool(
        source.source_type == SourceType.ACADEMIC
        and REVIEW.search(source.title)
        and not _PREPRINT.search(f"{urlsplit(source.url).hostname or ''} {source.publisher} {source.doi or ''}")
        and not any(n.startswith("Retracted") for n in source.credibility_notes)
    )


def classify(url: str) -> tuple[SourceType, bool]:
    """Guess (type, is primary) from the host. Academic databases set these themselves."""
    host = (urlsplit(url).hostname or "").lower()
    # Academic comes first so that PubMed (under nih.gov) counts as academic.
    if _ACADEMIC.search(host):
        return SourceType.ACADEMIC, True
    if _OFFICIAL.search(host):
        return SourceType.OFFICIAL, True
    if _NEWS.search(host):
        return SourceType.NEWS, False
    if _REFERENCE.search(host):
        return SourceType.REFERENCE, False
    return SourceType.OTHER, False


def keywords(text: str) -> set[str]:
    return set(search_terms(text))


def search_terms(text: str) -> list[str]:
    """The meaningful words of a text, once each, in the order they appear."""
    return list(dict.fromkeys(w for w in re.findall(r"[^\W_]{3,}", text.lower()) if w not in _STOP))


def year_of(value: str | None) -> int | None:
    match = re.search(r"\b(19|20)\d{2}\b", value or "")
    return int(match.group()) if match else None


def evaluate(source: Source, question: str, now: datetime | None = None) -> Source:
    """Score a source in place and record the reasons in plain words."""
    year_now = (now or datetime.now(UTC)).year
    host = (urlsplit(source.url).hostname or "").lower()
    notes = [n for n in source.credibility_notes if n.startswith("Retracted")]
    retracted = bool(notes)

    authority = {
        SourceType.OFFICIAL: 90,
        SourceType.ACADEMIC: 85,
        SourceType.NEWS: 70,
        SourceType.REFERENCE: 60,
        SourceType.OTHER: 45,
    }[source.source_type]
    independence = {
        SourceType.ACADEMIC: 80,
        SourceType.NEWS: 75,
        SourceType.REFERENCE: 75,
        SourceType.OFFICIAL: 65,
        SourceType.OTHER: 50,
    }[source.source_type]
    if _USER_CONTENT.search(host):
        authority, independence = 25, 40
        notes.append("User-published platform; no editorial review can be assumed")

    evidence = {
        ContentStatus.FULL_TEXT: 65,
        ContentStatus.ABSTRACT: 60,
        ContentStatus.SNIPPET: 25,
        ContentStatus.NONE: 5,
    }[source.content_status]
    if source.is_primary:
        evidence += 20
        notes.append("Primary source")
    else:
        notes.append("Secondary source")
    if source.citation_count and source.citation_count >= 50:
        evidence += 10
        notes.append(f"Cited {source.citation_count} times")
    if _PREPRINT.search(f"{host} {source.publisher} {source.doi or ''}"):
        evidence -= 20
        notes.append("Preprint; may not be peer reviewed")
    if source.content_status == ContentStatus.SNIPPET:
        notes.append(f"Only a search excerpt was available ({source.retrieval_error or 'page not read'})")
    elif source.content_status == ContentStatus.ABSTRACT:
        notes.append("Only the abstract was read")
    elif source.content_status == ContentStatus.NONE:
        notes.append("No text was retrieved; it cannot support a claim")

    wanted = keywords(question)
    found = wanted & keywords(f"{source.title} {source.content}")
    relevance = round(100 * len(found) / len(wanted)) if wanted else 50

    year = year_of(source.published_at)
    if year is None:
        recency = 40
        notes.append("Publication date unknown")
    else:
        age = max(0, year_now - year)
        recency = max(10, 100 - 9 * age)
        if age > 5:
            notes.append(f"Published {age} years ago; check whether it is still current")

    transparency = 30 + 30 * bool(source.author) + 25 * bool(year) + 15 * bool(source.publisher)
    if _PROMOTIONAL.search(source.content[:3000]):
        independence -= 30
        notes.append("Contains promotional or sponsored wording")
    if source.injection_flags:
        authority -= 20
        independence -= 20
        notes.append("Contained text that looked like instructions to an AI; that text was removed")
    if retracted:
        authority, evidence = 0, 0

    parts = {
        "authority": authority,
        "relevance": relevance,
        "recency": recency,
        "evidence_quality": evidence,
        "transparency": transparency,
        "independence": independence,
    }
    parts = {k: max(0, min(100, v)) for k, v in parts.items()}
    overall = round(sum(parts[k] * w for k, w in WEIGHTS.items()))
    source.score = SourceScore(**parts, overall=min(overall, 10) if retracted else overall)
    source.credibility_notes = notes
    return source
