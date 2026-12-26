"""Citations, quote matching, deduplication, source scoring and report rendering."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from models.claim import Evidence
from models.report import AuditResult, ReportVersion, ResearchResult
from models.source import ContentStatus, SourceType
from reports.pdf import markdown_to_pdf
from reports.renderer import render_markdown
from tests.conftest import make_source
from tests.test_agents import make_draft
from tools.citation_manager import (
    SourceRegistry,
    canonical_url,
    cited_ids,
    link_citations,
    quote_in_text,
    remove_unknown_citations,
    site_of,
)
from tools.source_evaluator import classify, evaluate

SECTIONS = [
    "Executive Summary",
    "Research Question",
    "Research Methodology",
    "Key Findings",
    "Supporting Evidence",
    "Statistical Analysis",
    "Conflicting Evidence",
    "Critical Analysis",
    "Limitations",
    "Conclusions",
    "References",
]


def test_citation_ids():
    assert cited_ids("One [S1], two [S2, S3]; again [S1]. Not [C1] or [T1].") == ["S1", "S2", "S3"]


def test_unknown_citations_are_removed():
    text, unknown = remove_unknown_citations("A [S1, S9]. B [S8].", {"S1"})
    assert text == "A [S1]. B." and unknown == ["S9", "S8"]


def test_citations_link_to_the_real_url():
    source = make_source("https://x.org/a_(b)", id="S1")
    assert link_citations("Yes [S1].", {"S1": source}) == "Yes [[S1]](https://x.org/a_%28b%29)."


@pytest.mark.parametrize(
    ("quote", "expected"),
    [
        ("the Tower\u2019s height is 90 metres", True),
        ("THE TOWER'S  height\nis 90 metres.", True),
        ("The tower's height ... it opened in 1901", True),
        ("it opened in 1901 ... The tower's height", False),
        ("The tower's height is 95 metres", False),
        ("90 metres", False),
        ("", False),
        ("...", False),
    ],
)
def test_quote_matching(quote, expected):
    text = "The tower's height is 90 metres. Experts say it opened in 1901, before the war."
    assert quote_in_text(quote, text) is expected


# --- Deduplication ----------------------------------------------------------------------------


def test_address_variants_are_one_source(registry):
    urls = [
        "https://www.example.com/story/",
        "http://example.com/story?utm_source=mail",
        "https://example.com/story#comments",
    ]
    results = [registry.add(make_source(u, "text")) for u in urls]
    assert [new for _, new in results] == [True, False, False]
    assert len(registry) == 1
    assert canonical_url("https://example.com/s?id=1") != canonical_url("https://example.com/s?id=2")


def test_same_paper_from_two_databases_is_one_source(registry):
    title = "A long enough paper title about lighthouses"
    first = make_source(
        "https://doi.org/10.1/a",
        title=title,
        doi="10.1/a",
        source_type=SourceType.ACADEMIC,
        content_status=ContentStatus.NONE,
    )
    second = make_source(
        "https://api.example/p/1",
        "The abstract.",
        title=title,
        source_type=SourceType.ACADEMIC,
        content_status=ContentStatus.ABSTRACT,
    )
    registry.add(first)
    stored, new = registry.add(second)
    assert not new and stored.id == "S1"
    assert stored.content == "The abstract." and stored.content_status == ContentStatus.ABSTRACT


def test_registry_limit():
    registry = SourceRegistry(limit=2)
    results = [registry.add(make_source(f"https://site{i}.com/")) for i in range(3)]
    assert results[2] == (None, False) and len(registry) == 2


def test_sites():
    assert site_of("https://news.bbc.co.uk/x") == "bbc.co.uk"
    assert site_of("https://a.b.example.com") == "example.com"


# --- Source evaluation ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("url", "kind", "primary"),
    [
        ("https://www.census.gov/x", SourceType.OFFICIAL, True),
        ("https://pmc.ncbi.nlm.nih.gov/x", SourceType.ACADEMIC, True),
        ("https://www.reuters.com/x", SourceType.NEWS, False),
        ("https://en.wikipedia.org/x", SourceType.REFERENCE, False),
        ("https://notreuters.com/x", SourceType.OTHER, False),
        ("https://census.gov.evil.com/x", SourceType.OTHER, False),
    ],
)
def test_classification(url, kind, primary):
    assert classify(url) == (kind, primary)


def score(url="https://a.example.com/", content="lighthouse history text", **fields):
    source = make_source(url, content, **fields)
    return evaluate(source, "lighthouse history", datetime(2026, 6, 1, tzinfo=UTC))


def test_scoring_order_and_reasons():
    official = score(source_type=SourceType.OFFICIAL, is_primary=True, published_at="2026-01-01", author="A")
    forum = score("https://www.reddit.com/r/x", content_status=ContentStatus.SNIPPET)
    assert official.score.overall > forum.score.overall
    assert "Primary source" in official.credibility_notes
    assert any("User-published" in n for n in forum.credibility_notes)
    assert "Publication date unknown" in forum.credibility_notes


def test_old_retracted_and_injected_sources_are_marked_down():
    assert score(published_at="2010").score.recency < score(published_at="2025").score.recency
    retracted = score(credibility_notes=["Retracted, according to OpenAlex"], source_type=SourceType.ACADEMIC)
    assert retracted.score.overall <= 10
    assert score(injection_flags=["x"]).score.authority < score().score.authority


def test_scoring_twice_changes_nothing():
    source = score(published_at="2010")
    before = source.model_copy(deep=True)
    evaluate(source, "lighthouse history", datetime(2026, 6, 1, tzinfo=UTC))
    assert source == before


# --- Rendering --------------------------------------------------------------------------------


@pytest.fixture
def report(request_, registry):
    registry.add(make_source("https://one.org/a", "text", title="First [draft] title", author="A. Writer"))
    registry.add(make_source("https://two.org/b", "text", title="Never cited"))
    registry.add(make_source("https://three.org/c", "text", content_status=ContentStatus.SNIPPET))
    result = ResearchResult(request=request_, sources=registry.all())
    draft = make_draft(executive_summary="A statement [S1]. ## Not a heading | pipe", title="Łódź — 東京 report")
    return render_markdown(
        result, ReportVersion(version=1, draft=draft, audit=AuditResult()), 85, ["tavily search failed: x"]
    )


def test_report_has_every_required_section_in_order(report):
    headings = [line.split(". ", 1)[1] for line in report.splitlines() if line.startswith("## ")]
    assert headings == SECTIONS


def test_references_list_only_cited_sources(report):
    references = report.split("## 11. References")[1]
    assert "(https://one.org/a)" in references and "two.org" not in references
    assert "[[S1]](https://one.org/a)" in report


def test_report_discloses_what_was_not_read(report):
    assert "search excerpts: S3" in report and "tavily search failed" in report
    assert "did not complete its quality review" in report


def test_pdf(report):
    data = markdown_to_pdf(report + "\n\n<script>alert(1)</script> & <b>bold</b>\n\n1. one\n2. two\n", "Title")
    assert data.startswith(b"%PDF") and len(data) > 5000


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("A (S1).", "A [S1]."),
        ("A [S1 and S2].", "A [S1, S2]."),
        ("A [s1; C4].", "A [S1]."),
        ("A [Source S1].", "A [S1]."),
        ("A [S1-S3].", "A [S1, S2]."),
        ("A [S1](https://x.org/a).", "A [S1]."),
        ("A [S99, C1] and (S98).", "A and."),
        ("The S2 enzyme (see figure 3) stays.", "The S2 enzyme (see figure 3) stays."),
    ],
)
def test_citation_styles(text, expected):
    assert remove_unknown_citations(text, {"S1", "S2"})[0] == expected


def test_quotes_do_not_match_inside_words_or_numbers():
    text = "Unemployment rose to 35% while output fell by 3.5 points in the north"
    assert not quote_in_text("Unemployment rose to 3", text)
    assert not quote_in_text("while output fell by 3", text)
    assert quote_in_text("Unemployment rose to 35%", text)


def test_quotes_ignore_spacing_around_punctuation():
    assert quote_in_text(
        "According to the WHO, smoking kills (often early)", "According to the WHO , smoking kills ( often early )."
    )


def test_different_sources_with_one_title_are_kept_apart(registry):
    title = "Introduction to the special issue on work"
    for number in (1, 2):
        registry.add(
            make_source(
                f"https://doi.org/10.1/{number}",
                "x",
                title=title,
                doi=f"10.1/{number}",
                source_type=SourceType.ACADEMIC,
            )
        )
        registry.add(
            make_source(f"https://bls.gov/{number}.htm", f"Report {number}", title="Employment Situation Summary")
        )
        registry.add(make_source(f"https://old.example.com/a.php?{number}", "x", title="t"))
    assert len(registry) == 6


def test_one_article_on_two_addresses_is_one_source(registry):
    body = "The council approved the harbour plan after a long debate. " * 20
    registry.add(make_source("https://news.example.com/a", body))
    assert not registry.add(make_source("https://syndicated.example.net/b", body))[1]


def test_a_paper_and_a_page_about_it_are_one_origin(registry):
    """Seen in a real run: a paper and a "quick review" of it on another site counted as two."""
    title = "A Comprehensive Evaluation of Quantization Strategies for Large Language Models"
    registry.add(make_source("https://papers.example/abs/1", "Text one.", title=title))
    registry.add(make_source("https://liner.example/review", "Text two.", title=f"{title} [Quick Review]"))
    registry.add(make_source("https://other.example/post", "Text three.", title="Large Language Models"))
    evidence = [Evidence(source_id=f"S{n}", quote="x") for n in (1, 2, 3)]
    assert len(registry.independent_origins(evidence[:2])) == 1
    assert len(registry.independent_origins(evidence)) == 2
