"""Interchangeable web search providers.

To add one: subclass ``SearchProvider``, implement ``search``, and register it in ``PROVIDERS``
(and in the ``search_provider`` choices in ``config/settings.py``).
"""

from __future__ import annotations

import html
from abc import ABC, abstractmethod

from pydantic import BaseModel

from config.settings import Settings
from tools.http_client import FetchError, HttpClient


class SearchHit(BaseModel):
    title: str
    url: str
    snippet: str = ""
    published_at: str | None = None


class SearchProvider(ABC):
    name: str

    def __init__(self, http: HttpClient, settings: Settings):
        self.http = http
        self.key = settings.search_key
        self.settings = settings

    @abstractmethod
    def search(self, query: str, limit: int) -> list[SearchHit]: ...


def _hits(rows: list[dict], url: str, snippet: str, date: str) -> list[SearchHit]:
    return [
        SearchHit(
            title=html.unescape(row.get("title") or row[url]),
            url=row[url],
            snippet=row.get(snippet) or "",
            published_at=row.get(date) or None,
        )
        for row in rows
        if row.get(url)
    ]


class TavilySearch(SearchProvider):
    name = "tavily"

    def search(self, query: str, limit: int) -> list[SearchHit]:
        data = self.http.request_json(
            "POST",
            "https://api.tavily.com/search",
            # Without a key: https://docs.tavily.com/documentation/keyless
            headers={"Authorization": f"Bearer {self.key}"} if self.key else {"X-Tavily-Access-Mode": "keyless"},
            json={
                "query": query[:400],
                "max_results": min(limit, 20),
                "search_depth": "basic",
                "include_published_date": True,
            },
        )
        if "results" not in data:  # Tavily explains a used-up allowance in words instead of an error code.
            raise FetchError("Tavily sent no results, probably because its free limit was reached")
        return _hits(data["results"] or [], "url", "content", "published_date")


class BraveSearch(SearchProvider):
    name = "brave"

    def search(self, query: str, limit: int) -> list[SearchHit]:
        data = self.http.request_json(
            "GET",
            "https://api.search.brave.com/res/v1/web/search",
            headers={"X-Subscription-Token": self.key, "Accept": "application/json"},
            params={"q": " ".join(query.split()[:50])[:400], "count": min(limit, 20), "text_decorations": "false"},
        )
        return _hits((data.get("web") or {}).get("results") or [], "url", "description", "page_age")


class SerperSearch(SearchProvider):
    name = "serper"

    def search(self, query: str, limit: int) -> list[SearchHit]:
        data = self.http.request_json(
            "POST",
            "https://google.serper.dev/search",
            headers={"X-API-KEY": self.key},
            json={"q": query, "num": limit},
        )
        return _hits(data.get("organic") or [], "link", "snippet", "date")[:limit]


class SearxngSearch(SearchProvider):
    """A self-hosted SearXNG instance with the JSON format enabled. Needs no API key."""

    name = "searxng"

    def search(self, query: str, limit: int) -> list[SearchHit]:
        data = self.http.request_json(
            "GET",
            f"{self.settings.searxng_url.rstrip('/')}/search",
            params={"q": query, "format": "json"},
        )
        return _hits(data.get("results") or [], "url", "content", "publishedDate")[:limit]


PROVIDERS: dict[str, type[SearchProvider]] = {
    p.name: p for p in (TavilySearch, BraveSearch, SerperSearch, SearxngSearch)
}


def build_search_provider(settings: Settings, http: HttpClient) -> SearchProvider | None:
    if not settings.web_search_ready:
        return None
    return PROVIDERS[settings.search_provider](http, settings)
