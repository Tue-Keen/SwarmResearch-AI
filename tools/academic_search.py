"""Academic discovery through Europe PMC, OpenAlex, Crossref and Semantic Scholar.

These return metadata, the abstract when available, and sometimes a link to an open-access PDF.
A paper is stored as ABSTRACT until the collector has really read that PDF.
"""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from bs4 import BeautifulSoup

from config.settings import Settings
from models.source import ContentStatus, Source, SourceType
from tools.http_client import PROVIDER_PAUSE_SECONDS, FetchError, HostPaused, HttpClient
from tools.source_evaluator import search_terms

log = logging.getLogger("tueswarm.academic")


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

    @property
    def key(self) -> str:
        return ""

    def _get(self, url: str, params: dict[str, Any], headers: dict[str, str] | None = None) -> Any:
        # A provider that refuses for want of a key does not change its mind in the seconds that retries take.
        pause = 0 if self.key else PROVIDER_PAUSE_SECONDS
        return self.http.request_json("GET", url, params=params, headers=headers or {}, pause=pause)

    @abstractmethod
    def search(self, query: str, limit: int) -> list[Source]: ...


class EuropePMC(AcademicProvider):
    """Life sciences, medicine and psychology. Free, and needs no key."""

    name = "europe_pmc"

    def search(self, query: str, limit: int) -> list[Source]:
        # Every word must appear, so a long query often finds nothing. The last words are the most
        # specific, and are dropped until something turns up.
        terms = search_terms(query)[:7]
        papers: list[Source] = []
        while terms:
            seen = {p.url for p in papers}
            papers += [p for p in self._find(terms, limit) if p.url not in seen]
            if len(papers) >= limit or len(terms) <= 2:
                break
            terms = terms[: max(2, len(terms) - 2)]
        return papers[:limit]

    def _find(self, terms: list[str], limit: int) -> list[Source]:
        data = self._get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            params={
                # Its default is the full text, where papers on anything mention these words.
                "query": f"TITLE_ABS:({' AND '.join(terms)}) AND HAS_ABSTRACT:Y",
                "resultType": "core",
                "pageSize": limit,
                "format": "json",
            },
        )
        papers = []
        for row in (data.get("resultList") or {}).get("result") or []:
            doi = clean_doi(row.get("doi"))
            url = f"https://doi.org/{doi}" if doi else None
            if not url and row.get("source") and row.get("id"):
                url = f"https://europepmc.org/article/{row['source']}/{row['id']}"
            if not (row.get("title") and url):
                continue
            kinds = " ".join((row.get("pubTypeList") or {}).get("pubType") or []).lower()
            notes = ["Retracted, according to Europe PMC"] if "retracted publication" in kinds else []
            links = (row.get("fullTextUrlList") or {}).get("fullTextUrl") or []
            pdfs = [
                x["url"] for x in links if x.get("documentStyle") == "pdf" and x.get("availabilityCode") in ("OA", "F")
            ]
            journal = ((row.get("journalInfo") or {}).get("journal") or {}).get("title")
            preprint = "Preprint" if row.get("source") == "PPR" else ""
            papers.append(
                _paper(
                    title=row["title"].rstrip("."),
                    url=url,
                    publisher=journal or preprint,
                    author=_authors((row.get("authorString") or "").rstrip(".").split(", ")),
                    published_at=row.get("firstPublicationDate") or row.get("pubYear"),
                    content=BeautifulSoup(row.get("abstractText") or "", "html.parser").get_text(" ", strip=True),
                    doi=doi,
                    citation_count=row.get("citedByCount"),
                    full_text_url=pdfs[0] if pdfs else None,
                    credibility_notes=notes,
                )
            )
        return papers


class OpenAlex(AcademicProvider):
    name = "openalex"

    @property
    def key(self) -> str:
        return self.settings.openalex_api_key.get_secret_value()

    def search(self, query: str, limit: int) -> list[Source]:
        params = {"search": query, "per_page": limit}
        if self.key:
            params["api_key"] = self.key
        data = self._get("https://api.openalex.org/works", params)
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
        # Many Crossref records are bare titles, which cannot support a claim.
        params = {"query.bibliographic": query, "rows": limit, "filter": "has-abstract:true"}
        if self.settings.contact_email:
            params["mailto"] = self.settings.contact_email
        data = self._get("https://api.crossref.org/works", params)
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

    @property
    def key(self) -> str:
        return self.settings.semantic_scholar_api_key.get_secret_value()

    def search(self, query: str, limit: int) -> list[Source]:
        data = self._get(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            # Its search finds nothing for hyphenated terms.
            params={"query": query.replace("-", " "), "limit": limit, "fields": self.fields},
            headers={"x-api-key": self.key} if self.key else {},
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


ACADEMIC: dict[str, type[AcademicProvider]] = {p.name: p for p in (EuropePMC, OpenAlex, Crossref, SemanticScholar)}


class AcademicSearch:
    """Queries every enabled provider. One being down does not stop the others.

    The providers are asked at the same time. Each gets one request at a time, and none after it has
    refused for too many requests: asking again only prolongs the refusal and slows the run.
    """

    def __init__(self, providers: list[AcademicProvider]):
        self.providers = providers
        self._refused: set[str] = set()
        self._paused: set[str] = set()

    @classmethod
    def from_settings(cls, settings: Settings, http: HttpClient) -> AcademicSearch:
        return cls([ACADEMIC[n](http, settings) for n in settings.academic_provider_list])

    def search(self, query: str, limit: int) -> tuple[list[Source], list[str]]:
        return self.search_all([query], limit)[0]

    def search_all(self, queries: list[str], limit: int) -> list[tuple[list[Source], list[str]]]:
        """The papers and the errors for each query, in the order of the queries and the providers."""
        if not queries or not self.providers:
            return [([], []) for _ in queries]
        with ThreadPoolExecutor(max_workers=len(self.providers)) as pool:
            answers = list(pool.map(lambda p: [self._ask(p, query, limit) for query in queries], self.providers))
        results = []
        for answer in zip(*answers, strict=True):
            papers = [paper for found, _ in answer for paper in found]
            # Papers whose text was retrieved are far more useful than bare titles.
            papers.sort(key=lambda p: p.content_status == ContentStatus.NONE)
            results.append((papers, [error for _, error in answer if error]))
        return results

    def _ask(self, provider: AcademicProvider, query: str, limit: int) -> tuple[list[Source], str]:
        if provider.name in self._refused:
            return [], ""
        try:
            return provider.search(query, limit), ""
        except (FetchError, AttributeError, KeyError, TypeError, ValueError) as error:
            reason = str(error) if isinstance(error, FetchError) else "unexpected response"
            if isinstance(error, HostPaused):
                # It is asked again in this run if the pause ends in time. One warning is enough.
                if provider.name in self._paused:
                    return [], ""
                self._paused.add(provider.name)
            elif isinstance(error, FetchError) and error.status == 429:
                self._refused.add(provider.name)
                reason += ", so this run continues without it"
            log.warning("%s failed: %s", provider.name, error)
            return [], f"{provider.name} search failed: {reason}"
