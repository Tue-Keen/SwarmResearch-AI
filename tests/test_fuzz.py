"""Rules for citations, quotes and numbers that must hold for any text a model or page may contain."""

from __future__ import annotations

import re

from hypothesis import example, given, settings
from hypothesis import strategies as st

from tests.conftest import make_source
from tools.citation_manager import (
    canonical_url,
    cited_ids,
    link_citations,
    normalise_citations,
    quote_in_text,
    remove_unknown_citations,
)
from tools.numbers import amounts_in, matches, values_in
from tools.safety import sanitise_content
from tools.webpage_extractor import parse_html

# Ordinary random text rarely looks like a citation, so mix in the pieces that matter.
PIECES = [
    "[",
    "]",
    "(",
    ")",
    "S1",
    "S2",
    "S99",
    "s3",
    ", ",
    "-",
    " and ",
    "https://x.org/a",
    "[S1]",
    "](",
    " ",
    ".",
    "é",
]
messy = st.lists(st.one_of(st.sampled_from(PIECES), st.text(max_size=5)), max_size=25).map("".join)
KNOWN = {"S1", "S2", "S3"}
words = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=2, max_size=9)
sentence = st.lists(words, min_size=10, max_size=15).map(" ".join)


@settings(max_examples=500, deadline=None)
@given(messy)
@example("[S99, S1](https://evil.example/)")
@example("((S1])[S99")
@example("[S1-S99]")
def test_no_unknown_source_survives(text):
    cleaned, unknown = remove_unknown_citations(text, KNOWN)
    assert set(cited_ids(cleaned)) <= KNOWN
    assert not re.search(r"https?://\w", cleaned)
    assert not {i for i in unknown if re.fullmatch(r"S\d+", i)} & KNOWN


@settings(max_examples=300, deadline=None)
@given(messy)
def test_rewriting_citations_twice_changes_nothing(text):
    once = normalise_citations(text)
    assert normalise_citations(once) == once


@settings(max_examples=300, deadline=None)
@given(messy)
def test_links_only_go_to_registered_sources(text):
    cleaned, _ = remove_unknown_citations(text, {"S1"})
    linked = link_citations(cleaned, {"S1": make_source("https://real.example/a(1)")})
    assert set(re.findall(r"\]\((https?://[^)]*)\)", linked)) <= {"https://real.example/a%281%29"}


@settings(max_examples=300, deadline=None)
@given(sentence, sentence, sentence)
def test_a_real_quote_is_found_and_a_changed_one_is_not(before, quote, after):
    text = f"{before}. {quote}. {after}."
    assert quote_in_text(quote, text)
    assert quote_in_text(f"\u201c{quote.upper()}\u201d", text)
    assert not quote_in_text(f"{quote} 7", text)
    assert not quote_in_text(quote + "x", f"{before}. {quote}. {before}.") or f"{quote}x" in text


@settings(max_examples=300, deadline=None)
@given(st.integers(0, 10**6), st.integers(0, 10**6))
def test_a_quote_with_another_number_is_not_accepted(real, claimed):
    text = f"The survey counted {real} cyclists in the capital."
    assert quote_in_text(f"The survey counted {claimed} cyclists", text) == (real == claimed)


@settings(max_examples=500, deadline=None)
@given(st.text(max_size=80))
@example("1,,,2")
@example("-1,234.5.6 million")
@example("٣ ²  ½ 1e999")
@example("9" * 80)
def test_reading_numbers_never_fails(text):
    for amount in amounts_in(text):
        assert amount.precision > 0
    values_in(text)
    quote_in_text(text, text)


@settings(max_examples=300, deadline=None)
@given(st.integers(-(10**9), 10**9), st.sampled_from(["", " million", " billion", "%"]))
def test_numbers_are_read_back_as_written(number, suffix):
    factor = {" million": 10**6, " billion": 10**9}.get(suffix, 1)
    for written in (f"{number}", f"{number:,}"):
        (amount,) = amounts_in(f"It was {written}{suffix} in total")
        assert amount.value == number * factor
        assert matches(amount, [number * factor])


@settings(max_examples=300, deadline=None)
@given(st.decimals(0, 1000, places=1), st.decimals(0, 1000, places=1))
def test_a_different_number_does_not_match(one, other):
    (amount,) = amounts_in(f"{one}")
    assert matches(amount, [float(other)]) == (one == other)


@settings(max_examples=200, deadline=None)
@given(st.text(max_size=200))
def test_hostile_text_never_breaks_the_reader(text):
    clean, _ = sanitise_content(text)
    assert isinstance(clean, str)
    parse_html(f"<html><body><article><p>{text}</p></article>", "https://x.example/")


@settings(max_examples=200, deadline=None)
@given(st.text(alphabet="abc/?=&%.-_#", max_size=30))
def test_addresses_have_one_canonical_form(tail):
    url = f"https://www.site.example/{tail}"
    assert canonical_url(url) == canonical_url(f"http://site.example/{tail}")
    assert canonical_url(f"https://{canonical_url(url)}") == canonical_url(url)
