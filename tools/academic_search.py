"""Academic discovery through OpenAlex, Crossref and Semantic Scholar.

These return metadata, the abstract when available, and sometimes a link to an open-access PDF.
A paper is stored as ABSTRACT until the collector has really read that PDF.
"""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod

from bs4 import BeautifulSoup

from config.settings import Settings
from models.source import ContentStatus, Source, SourceType
from tools.http_client import FetchError, HttpClient

log = logging.getLogger("swarmresearch.academic")


def _paper(**fields) -> Source:
    content = fields.pop("content", "") or ""
    title = re.sub(r"\s+", " ", BeautifulSoup(fields.pop("title"), "html.parser").get_text()).strip()
    return Source(
        title=title,
        content=content,
        content_status=ContentStatus.ABSTRACT if content else ContentStatus.NONE,
        source_type=SourceType.ACADEMIC,
        is_primary=True,
        **fields,
    )


def clean_doi(value: str | None) -> str | None:
    if not value:
        return None
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", value.strip(), flags=re.IGNORECASE).lower()


class AcademicProvider(ABC):
    name: str

    def __init__(self, http: HttpClient, settings: Settings):
        self.http = http
        self.settings = settings

    @abstractmethod
    def search(self, query: str, limit: int) -> list[Source]: ...


class OpenAlex(AcademicProvider):
    name = "openalex"

    def search(self, query: str, limit: int) -> list[Source]:
        params = {"search": query, "per_page": limit}
        if key := self.settings.openalex_api_key.get_secret_value():
            params["api_key"] = key
        data = self.http.request_json("GET", "https://api.openalex.org/works", params=params)
        papers = []
        for row in data.get("results") or []:
            doi = clean_doi(row.get("doi"))
            location = row.get("primary_location") or {}
            url = f"https://doi.org/{doi}" if doi else location.get("landing_page_url") or row.get("id")
            if not (row.get("title") and url):
                continue
            notes = ["Retracted, according to OpenAlex"] if row.get("is_retracted") else []
            authors = [(a.get("author") or {}).get("display_name") for a in row.get("authorships") or []]
            papers.append(
                _paper(
                    title=row["title"],
                    url=url,
                    publisher=(location.get("source") or {}).get("display_name") or "",
                    author=_authors(authors),
                    published_at=row.get("publication_date"),
                    content=self.abstract(row.get("abstract_inverted_index")),
                    doi=doi,
                    citation_count=row.get("cited_by_count"),
                    full_text_url=(row.get("best_oa_location") or {}).get("pdf_url"),
                    credibility_notes=notes,
                )
            )
        return papers

    @staticmethod
    def abstract(inverted: dict[str, list[int]] | None) -> str:
        """OpenAlex publishes abstracts as {word: [positions]}."""
        if not inverted:
            return ""
        words = sorted((pos, word) for word, positions in inverted.items() for pos in positions)
        return " ".join(word for _, word in words)


class Crossref(AcademicProvider):
    name = "crossref"

    def search(self, query: str, limit: int) -> list[Source]:
        params = {"query.bibliographic": query, "rows": limit}
        if self.settings.contact_email:
            params["mailto"] = self.settings.contact_email
        data = self.http.request_json("GET", "https://api.crossref.org/works", params=params)
        papers = []
        for row in (data.get("message") or {}).get("items") or []:
            if not (row.get("title") and row.get("DOI")):
                continue
            parts = ((row.get("issued") or {}).get("date-parts") or [[None]])[0]
            date = "-".join(f"{p:02d}" for p in parts if p) or None
            abstract = BeautifulSoup(row.get("abstract") or "", "html.parser").get_text(" ", strip=True)
            papers.append(
                _paper(
                    title=row["title"][0],
                    url=f"https://doi.org/{clean_doi(row['DOI'])}",
                    publisher=(row.get("container-title") or [row.get("publisher") or ""])[0],
                    author=_authors(
                        [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in row.get("author") or []]
                    ),
                    published_at=date,
                    content=abstract,
                    doi=clean_doi(row["DOI"]),
                    citation_count=row.get("is-referenced-by-count"),
                )
            )
        return papers


class SemanticScholar(AcademicProvider):
    name = "semantic_scholar"
    fields = "title,abstract,authors,year,publicationDate,venue,externalIds,url,citationCount,openAccessPdf"

    def search(self, query: str, limit: int) -> list[Source]:
        key = self.settings.semantic_scholar_api_key.get_secret_value()
        data = self.http.request_json(
            "GET",
            "https://api.semanticscholar.org/graph/v1/paper/search",
            # Its search finds nothing for hyphenated terms.
            params={"query": query.replace("-", " "), "limit": limit, "fields": self.fields},
            headers={"x-api-key": key} if key else {},
        )
        papers = []
        for row in data.get("data") or []:
            doi = clean_doi((row.get("externalIds") or {}).get("DOI"))
            url = f"https://doi.org/{doi}" if doi else row.get("url")
            if not (row.get("title") and url):
                continue
            year = row.get("year")
            papers.append(
                _paper(
                    title=row["title"],
                    url=url,
                    publisher=row.get("venue") or "",
                    author=_authors([a.get("name") for a in row.get("authors") or []]),
                    published_at=row.get("publicationDate") or (str(year) if year else None),
                    content=row.get("abstract"),
                    doi=doi,
                    citation_count=row.get("citationCount"),
                    full_text_url=(row.get("openAccessPdf") or {}).get("url") or None,
                )
            )
        return papers


def _authors(names: list[str | None]) -> str | None:
    names = [n for n in names if n]
    if not names:
        return None
    return ", ".join(names[:3]) + (" et al." if len(names) > 3 else "")


ACADEMIC: dict[str, type[AcademicProvider]] = {p.name: p for p in (OpenAlex, Crossref, SemanticScholar)}


class AcademicSearch:
    """Queries every enabled provider. One being down does not stop the others."""

    def __init__(self, providers: list[AcademicProvider]):
        self.providers = providers

    @classmethod
    def from_settings(cls, settings: Settings, http: HttpClient) -> AcademicSearch:
        return cls([ACADEMIC[n](http, settings) for n in settings.academic_provider_list])

    def search(self, query: str, limit: int) -> tuple[list[Source], list[str]]:
        papers: list[Source] = []
        errors: list[str] = []
        for provider in self.providers:
            try:
                papers.extend(provider.search(query, limit))
            except (FetchError, AttributeError, KeyError, TypeError, ValueError) as error:
                log.warning("%s failed: %s", provider.name, error)
                reason = error if isinstance(error, FetchError) else "unexpected response"
                errors.append(f"{provider.name} search failed: {reason}")
        # Papers whose text was retrieved are far more useful than bare titles.
        papers.sort(key=lambda p: p.content_status == ContentStatus.NONE)
        return papers, errors
