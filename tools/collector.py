"""Runs searches chosen by the agents, reads the results, and fills the source registry.

Agents decide *what* to look for; this code does the looking. No model ever holds a tool that
reaches the network, so text on a hostile page has nothing to hijack.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from urllib.parse import urlsplit

from models.research import Subtask
from models.source import ContentStatus, Source, SourceType
from tools.academic_search import AcademicSearch
from tools.citation_manager import SourceRegistry
from tools.http_client import FetchError
from tools.passages import relevant_excerpt, stem
from tools.safety import wrap_untrusted
from tools.source_evaluator import REVIEW, classify, evaluate, keywords
from tools.web_search import SearchHit, SearchProvider
from tools.webpage_extractor import PageContent, WebpageExtractor

log = logging.getLogger("tueswarm.collector")


class Collector:
    def __init__(
        self,
        registry: SourceRegistry,
        web: SearchProvider | None,
        academic: AcademicSearch,
        extractor: WebpageExtractor,
        question: str,
        preferred: list[SourceType],
        on_source: Callable[[int], None] = lambda n: None,
        on_warning: Callable[[str], None] = lambda m: None,
        should_stop: Callable[[], None] = lambda: None,
        topic: str = "",
    ):
        self.registry = registry
        self.web = web
        self.academic = academic
        self.extractor = extractor
        self.question = question
        self.preferred = set(preferred)
        self.on_source = on_source
        self.on_warning = on_warning
        self.should_stop = should_stop
        self.topic = topic
        self.queries: list[str] = []
        self._web_refused = False

    def collect(
        self,
        subtasks: list[Subtask],
        queries_per_subtask: int,
        results_per_query: int,
        limit: int | None = None,
        verification: bool = False,
    ) -> list[Source]:
        """Run the subtasks' searches in parallel and return the sources that are new."""
        jobs: list[tuple[str, str]] = []
        for task in subtasks:
            for query in (task.search_queries or [task.question])[:queries_per_subtask]:
                query = re.sub(r"\s+", " ", query).strip()[:300]
                for kind in self._routes(task.agent):
                    if query and (kind, query) not in jobs:
                        jobs.append((kind, query))
        if not jobs:
            return []
        self.queries.extend(q for _, q in jobs if q not in self.queries)

        with ThreadPoolExecutor(max_workers=4) as pool:
            hits = pool.map(lambda q: self._search_web(q, results_per_query), [q for k, q in jobs if k == "web"])
            papers = iter(self._search_papers([q for k, q in jobs if k == "academic"], results_per_query))
            batches = [next(hits if kind == "web" else papers) for kind, _ in jobs]
        self.should_stop()

        # Interleave so one query cannot use up the whole source allowance.
        candidates: list[SearchHit | Source] = []
        for rank in range(max(map(len, batches), default=0)):
            candidates.extend(batch[rank] for batch in batches if rank < len(batch))
        candidates.sort(key=lambda item: (self._preference(item), -self._relevance(item)))

        new: list[Source] = []
        capacity = min(limit or self.registry.limit, self.registry.limit)
        while candidates and len(self.registry) < capacity:
            self.should_stop()
            room = capacity - len(self.registry)
            batch, candidates = candidates[:room], candidates[room:]
            pages: dict[str, Future[PageContent]] = {}
            with ThreadPoolExecutor(max_workers=10) as pool:
                addresses = [self._to_read(item) for item in batch]
                for url in addresses:
                    if url and url not in pages:  # Several searches often find the same page.
                        pages[url] = pool.submit(self._read, url)
            loaded = [self._load(item, pages.get(url or "")) for item, url in zip(batch, addresses, strict=True)]
            for source in loaded:
                if source is None:
                    continue
                source.for_verification = verification
                stored, is_new = self.registry.add(source, capacity)
                if stored:
                    evaluate(stored, self.question)
                if stored and is_new:
                    new.append(stored)
                    self.on_source(len(self.registry))
        return new

    def _to_read(self, item: SearchHit | Source) -> str | None:
        """The address to read for a result. A paper's is its open-access copy, if there is one."""
        url = item.full_text_url if isinstance(item, Source) else item.url
        return url if url and not self.registry.is_known(item.url) else None

    def _routes(self, agent: str) -> list[str]:
        routes = {"primary": ["web"], "academic": ["academic"], "data": ["web", "academic"]}[agent]
        if self.web is None:
            return ["academic"]
        if not self.academic.providers:
            return ["web"]
        return routes

    def _preference(self, item: SearchHit | Source) -> int:
        kind = item.source_type if isinstance(item, Source) else classify(item.url)[0]
        return 0 if not self.preferred or kind in self.preferred else 1

    def _relevance(self, item: SearchHit | Source) -> int:
        """How well a result fits, from 0 to 10.

        Mostly how many of the question's words it mentions. A review of many studies gets 1 more,
        and a title up to 4 more for naming the topic, because a paper can mention it in passing.
        A result without most of the topic's words is 0, however many general words it shares, and one
        that lacks any of them is at most 2.
        Coarse, so that among similar results the search engines' own order still counts.
        """

        def stems(text: str) -> set[str]:
            return {stem(w) for w in keywords(spell_out(text, self.topic))}

        wanted, topic, title = stems(self.question), stems(self.topic), stems(item.title)
        present = title | stems(item.content if isinstance(item, Source) else item.snippet)
        if topic and 2 * len(topic & present) <= len(topic):
            return 0
        if not wanted & present:
            return 0
        score = 1 + round(4 * len(wanted & present) / len(wanted))
        named = 4 * len(topic & title) // len(topic) if topic else 0
        score += bool(REVIEW.search(item.title)) + named
        # "Large language models for proteins" is not about "large language model quantization".
        return score if topic <= present else min(score, 2)

    def _search_papers(self, queries: list[str], limit: int) -> list[list[Source]]:
        batches = []
        for query, (papers, errors) in zip(queries, self.academic.search_all(queries, limit), strict=True):
            for error in errors:
                self.on_warning(error)
            for paper in papers:
                paper.found_by = f"academic search: {query}"
            batches.append(papers[: limit * 2])
        return batches

    def _search_web(self, query: str, limit: int) -> list[SearchHit]:
        if self.web is None or self._web_refused:
            return []
        try:
            return [hit for hit in self.web.search(query, limit) if _is_web_address(hit.url)]
        except (FetchError, AttributeError, KeyError, TypeError, ValueError) as error:
            reason = error if isinstance(error, FetchError) else "unexpected response"
            if isinstance(error, FetchError) and error.status in (401, 403):
                reason = "it did not accept SEARCH_API_KEY. Check the key in the settings file"
            if isinstance(error, FetchError) and error.status == 429:
                # Asking again only prolongs the wait and slows the run.
                self._web_refused = True
                reason = "its request limit was reached, so this run continues without more web searches"
                if self.web.name == "tavily" and not self.web.key:
                    reason += ". A free key from tavily.com allows more"
            self.on_warning(f"{self.web.name} search failed: {reason}")
            return []

    def _read(self, url: str) -> PageContent:
        """Extract a page. No page, however broken, may end the run."""
        try:
            # Asked first, or the pause would be taken for a robots.txt that could not be read.
            self.extractor.http.check_page_pause(url)
            return self.extractor.extract(url)
        except FetchError:
            raise
        except Exception as error:
            log.warning("Unexpected %s while reading %s", type(error).__name__, url)
            raise FetchError(f"The page could not be processed ({type(error).__name__})") from error

    def _load(self, item: SearchHit | Source, reading: Future[PageContent] | None) -> Source | None:
        if isinstance(item, Source):
            return self._with_full_text(item, reading) if reading else item
        if reading is None:
            return None
        source_type, primary = classify(item.url)
        source = Source(
            title=item.title,
            url=item.url,
            published_at=item.published_at,
            source_type=source_type,
            is_primary=primary,
            found_by="web search",
        )
        try:
            page = reading.result()
        except FetchError as error:
            log.info("Could not read %s: %s", item.url, error)
            source.retrieval_error = str(error)
            source.content = item.snippet
            source.content_status = ContentStatus.SNIPPET if item.snippet else ContentStatus.NONE
            # Unreadable and nothing to quote: it cannot support anything.
            return source if item.snippet else None
        source.url = page.url
        source.source_type, source.is_primary = classify(page.url)
        source.title = page.title or item.title
        source.doi = page.doi
        source.publisher = page.publisher
        source.author = page.author
        source.published_at = page.published_at or item.published_at
        source.content = page.text
        source.content_status = ContentStatus.FULL_TEXT
        source.injection_flags = page.injection_flags
        return source

    def _with_full_text(self, paper: Source, reading: Future[PageContent]) -> Source:
        """Use a paper's open-access copy if it could be read; otherwise keep the abstract."""
        try:
            page = reading.result()
        except FetchError as error:
            log.info("No full text for %s: %s", paper.url, error)
            paper.retrieval_error = f"full text not read: {error}"
            return paper
        # A landing page is not the paper: accept only something much longer than the abstract.
        if len(page.text) < max(3000, 3 * len(paper.content)):
            return paper
        paper.content = f"{paper.content}\n{page.text}".strip()
        paper.content_status = ContentStatus.FULL_TEXT
        paper.injection_flags = page.injection_flags
        return paper


def spell_out(text: str, topic: str) -> str:
    """Add the topic's words where a text uses their initials: "LLM" for "large language model"."""
    words = re.findall(r"[^\W_]+", topic)
    for size in range(3, len(words) + 1):
        for start in range(len(words) - size + 1):
            phrase = words[start : start + size]
            initials = "".join(w[0] for w in phrase)
            if re.search(rf"\b{re.escape(initials)}s?\b", text, re.IGNORECASE):
                text += " " + " ".join(phrase)
    return text


def _is_web_address(url: str) -> bool:
    try:
        parts = urlsplit(url)
        return parts.scheme in ("http", "https") and bool(parts.hostname)
    except ValueError:
        return False


def evidence_pack(
    sources: list[Source], question: str, excerpt_chars: int, passages: Sequence[tuple[str, str]] = ()
) -> str:
    """The sources as fenced, untrusted text for an agent's prompt, then any passages picked for it."""
    blocks = []
    for source in sources:
        if not source.content:
            continue
        header = (
            f"[{source.id}] title={source.title!r} publisher={source.publisher!r} "
            f"date={source.published_at or 'unknown'} type={source.source_type} "
            f"{'primary' if source.is_primary else 'secondary'} text={source.content_status} "
            f"credibility={source.score.overall if source.score else 'n/a'}/100"
        )
        blocks.append((header, relevant_excerpt(source.content, question, excerpt_chars)))
    blocks += passages
    return wrap_untrusted(blocks) if blocks else "No source text is available."
