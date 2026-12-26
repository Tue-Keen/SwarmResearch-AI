"""Gathering wastes no time on hosts that refuse, and finds the same sources in the same order."""

from __future__ import annotations

import random
import threading
import time
from collections import Counter

import httpx
import pytest

from models.research import Subtask
from models.source import ContentStatus
from tests.fakes import FakeWeb
from tools.academic_search import AcademicSearch
from tools.citation_manager import SourceRegistry
from tools.collector import Collector
from tools.http_client import FetchError, HostPaused
from tools.web_search import build_search_provider
from tools.webpage_extractor import WebpageExtractor

TEXT = "Ordinary article text that a reader can see and an agent can quote. " * 8
SCHOLAR = "api.semanticscholar.org"
ALL = "europe_pmc,openalex,crossref,semantic_scholar"


def paper(name: str, pdf: str | None = None) -> dict:
    return FakeWeb.paper() | {
        "title": name,
        "doi": f"https://doi.org/10.1/{name}",
        "best_oa_location": {"pdf_url": pdf},
    }


class Internet:
    """Answers every provider and page, refuses for the hosts it is told to, and counts requests."""

    def __init__(self, refuses=(), headers=None, delay=lambda request: 0.0):
        self.refuses, self.headers, self.delay = set(refuses), headers or {}, delay
        self.hits: list[str] = []
        self.asked: Counter[str] = Counter()
        self.running: Counter[str] = Counter()
        self.most: Counter[str] = Counter()
        self.lock = threading.Lock()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        with self.lock:
            self.asked[host] += 1
            for name in (host, "all"):
                self.running[name] += 1
                self.most[name] = max(self.most[name], self.running[name])
        try:
            time.sleep(self.delay(request))
            return httpx.Response(429, headers=self.headers) if host in self.refuses else self.answer(request, host)
        finally:
            with self.lock:
                self.running.subtract([host, "all"])

    def answer(self, request: httpx.Request, host: str) -> httpx.Response:
        params = request.url.params
        if host == "api.tavily.com":
            rows = [{"title": f"Title of {u}", "url": u, "content": f"Snippet of {u}"} for u in self.hits]
            return httpx.Response(200, json={"results": rows})
        if host == "api.openalex.org":
            return httpx.Response(200, json={"results": [paper(f"openalex-{params['search']}"), paper("shared")]})
        if host == "www.ebi.ac.uk":
            row = {"title": f"europe-{params['query'][11:14]}", "doi": "10.1/europe", "abstractText": TEXT}
            return httpx.Response(200, json={"resultList": {"result": [row]}})
        if host == "api.crossref.org":
            query = params["query.bibliographic"]
            items = [{"DOI": f"10.1/{n}", "title": [n], "abstract": TEXT} for n in (f"crossref-{query}", "shared")]
            return httpx.Response(200, json={"message": {"items": items}})
        if host == SCHOLAR:
            row = {
                "title": f"scholar-{params['query']}",
                "abstract": TEXT,
                "url": f"https://s2.example/{params['query']}",
            }
            return httpx.Response(200, json={"data": [row]})
        return httpx.Response(200, text=f"<p>{TEXT} {request.url}</p>", headers={"content-type": "text/html"})


@pytest.fixture
def make_run(make_http, make_settings):
    """Starts runs of one process: they share the HTTP client, and nothing else."""

    def build(internet: Internet, **settings):
        now = [1000.0]
        http = make_http(internet, clock=lambda: now[0])
        chosen = make_settings(**settings)

        def collector(limit: int = 20, web: bool = True) -> Collector:
            warnings: list[str] = []
            made = Collector(
                SourceRegistry(limit),
                build_search_provider(chosen, http) if web else None,
                AcademicSearch.from_settings(chosen, http),
                WebpageExtractor(http),
                "ordinary question",
                [],
                on_warning=warnings.append,
            )
            made.warnings = warnings
            return made

        return collector, now

    return build


def search(collector: Collector, *queries: str, agent: str = "academic") -> list[str]:
    found = collector.collect([Subtask(agent=agent, question="q", search_queries=list(queries))], len(queries), 5)
    return [source.title for source in found]


# --- Providers that refuse ----------------------------------------------------------------------


def test_a_provider_that_refused_is_skipped_until_the_pause_ends(make_run):
    internet = Internet(refuses=[SCHOLAR])
    start, now = make_run(internet, academic_providers=ALL)
    first = start(web=False)
    found = search(first, "one", "two")
    assert internet.asked[SCHOLAR] == 4  # One query with its three retries, and not the second query.
    assert "HTTP 429, so this run continues without it" in first.warnings[0]

    now[0] += 60
    second = start(web=False)
    assert search(second, "one", "two") == found  # Skipping it loses nothing that asking had found.
    assert internet.asked[SCHOLAR] == 4
    [warning] = second.warnings
    # The report shows the warnings that say "search failed".
    assert "semantic_scholar search failed" in warning and "not asked again for 4 minutes" in warning

    internet.refuses.clear()
    now[0] += 239
    assert search(second, "three") and internet.asked[SCHOLAR] == 4 and len(second.warnings) == 1
    now[0] += 1
    assert "scholar-four" in search(second, "four") and internet.asked[SCHOLAR] == 5


@pytest.mark.parametrize(("key", "after"), [("", "1200"), ("a-key", "1200"), ("", "1e999")])
def test_a_named_wait_is_kept_to(make_run, key, after):
    internet = Internet(refuses=[SCHOLAR], headers={"retry-after": after})
    start, now = make_run(internet, academic_providers="semantic_scholar", semantic_scholar_api_key=key)
    search(start(web=False), "one")
    internet.refuses.clear()
    wait = min(float(after), 86_400)  # No answer can shut a host out for good.
    now[0] += wait - 1
    assert search(start(web=False), "one") == [] and internet.asked[SCHOLAR] == 1
    now[0] += 1
    assert search(start(web=False), "one") == ["scholar-one"]


def test_with_a_key_the_next_run_asks_at_once(make_run):
    internet = Internet(refuses=[SCHOLAR])
    start, _ = make_run(internet, academic_providers="semantic_scholar", semantic_scholar_api_key="a-key")
    assert search(start(web=False), "one") == []
    internet.refuses.clear()
    assert search(start(web=False), "one") == ["scholar-one"]


# --- Asking and reading at the same time --------------------------------------------------------


def test_providers_are_asked_together_but_each_one_request_at_a_time(make_run):
    together = threading.Barrier(5)  # Four databases and the web search, or it breaks.
    seen: set[str] = set()

    def delay(request) -> float:
        host = request.url.host
        if host not in seen and "example" not in host:
            seen.add(host)
            together.wait(10)
        return 0.01

    internet = Internet(delay=delay)
    start, _ = make_run(internet, academic_providers=ALL)
    assert search(start(), "one", "two", "three", agent="data")
    assert internet.most["api.tavily.com"] <= 4
    assert {internet.most[h] for h in ("www.ebi.ac.uk", "api.openalex.org", "api.crossref.org", SCHOLAR)} == {1}


def test_sources_and_their_order_do_not_depend_on_who_answers_first(make_run):
    pages = [f"https://site{n}.example/a" for n in range(6)]
    # Taken from the code as it was before providers were asked at the same time.
    expected = [
        "europe-one",
        "crossref-one",
        "crossref-two",
        "shared",
        "scholar-one",
        "scholar-two",
        "Title of https://site0.example/a",
        "openalex-one",
        "openalex-two",
        "Title of https://site1.example/a",
        "Title of https://site2.example/a",
        "Title of https://site3.example/a",
        "Title of https://site4.example/a",
    ]
    for seed in range(5):
        chance = random.Random(seed)
        internet = Internet(delay=lambda request, chance=chance: chance.uniform(0, 0.02))
        internet.hits = [pages[0], *pages]
        start, _ = make_run(internet, academic_providers=ALL)
        assert search(start(limit=13), "one", "two", agent="data") == expected


def test_a_page_found_twice_is_read_once(make_run):
    internet = Internet(delay=lambda request: 0.02)
    internet.hits = [f"https://site{n}.example/a" for n in (1, 1, 2, 3)]
    start, _ = make_run(internet, academic_providers="none")
    assert len(search(start(), "one", "two", agent="primary")) == 3
    assert all(internet.asked[f"site{n}.example"] == 1 for n in (1, 2, 3))


def test_one_site_gets_at_most_six_requests_at_once(make_run):
    internet = Internet(delay=lambda request: 0.05)
    internet.hits = [f"https://busy.example/{n}" for n in range(12)]
    start, _ = make_run(internet, academic_providers="none")
    collector = start(limit=12)
    assert len(collector.collect([Subtask(agent="primary", question="q")], 1, 12)) == 12
    assert internet.most["busy.example"] == 6


# --- Pages that refuse --------------------------------------------------------------------------


def test_a_site_that_refused_is_left_alone_for_a_minute(make_run):
    internet = Internet(refuses=["busy.example"])
    start, now = make_run(internet, academic_providers="none")
    collector = start()
    internet.hits = ["https://busy.example/1"]
    search(collector, "one", agent="primary")
    assert internet.asked["busy.example"] == 4

    internet.hits = ["https://busy.example/2", "https://calm.example/1"]
    search(collector, "two", agent="primary")
    skipped, calm = collector.registry.all()[1:]
    assert internet.asked["busy.example"] == 4 and calm.content_status == ContentStatus.FULL_TEXT
    # The excerpt is kept as before, and the reason is the real one.
    assert skipped.content_status == ContentStatus.SNIPPET and skipped.content.startswith("Snippet of")
    assert "recently refused requests (HTTP 429)" in skipped.retrieval_error

    internet.refuses.clear()
    now[0] += 60
    internet.hits = ["https://busy.example/3"]
    search(collector, "three", agent="primary")
    assert collector.registry.all()[-1].content_status == ContentStatus.FULL_TEXT


def test_a_page_cannot_pause_a_provider(make_http):
    http = make_http(lambda r: httpx.Response(429 if r.url.path == "/page" else 200, json={}))
    for _ in range(2):
        with pytest.raises(Exception, match="429"):
            http.fetch_public("https://api.openalex.org/page")
    with pytest.raises(HostPaused):
        http.check_page_pause("https://api.openalex.org/other")
    assert http.request_json("GET", "https://api.openalex.org/works") == {}


def test_one_page_cannot_shut_out_its_site_for_long(make_http):
    now = [0.0]

    def answer(request):
        busy = request.url.path == "/busy"
        return httpx.Response(429 if busy else 200, headers={"Retry-After": "86400"} if busy else {}, text="Fine")

    http = make_http(answer, clock=lambda: now[0])
    with pytest.raises(FetchError, match="429"):
        http.fetch_public("https://site.example/busy")
    with pytest.raises(HostPaused):
        http.fetch_public("https://site.example/calm")
    now[0] += 60
    assert http.fetch_public("https://site.example/calm")[2] == b"Fine"


def test_a_pause_is_not_remembered_as_an_answer_from_robots_txt(make_http):
    now, refusing = [0.0], [True]
    http = make_http(
        lambda r: httpx.Response(429, headers={"Retry-After": "3600"}) if refusing[0] else page_or_no_robots(r),
        clock=lambda: now[0],
    )
    extractor = WebpageExtractor(http)
    with pytest.raises(FetchError):
        http.fetch_public("https://site.example/busy")
    with pytest.raises(HostPaused):
        extractor.extract("https://site.example/a")
    refusing[0], now[0] = False, 60.0
    assert TEXT.strip()[:40] in extractor.extract("https://site.example/a").text


def page_or_no_robots(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/robots.txt":
        return httpx.Response(404)
    return httpx.Response(200, text=f"<p>{TEXT}</p>", headers={"content-type": "text/html"})
