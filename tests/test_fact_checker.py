"""What evidence each verification status needs."""

from __future__ import annotations

import pytest

from agents.critical_analyst import claim_conflicts
from agents.fact_checker import (
    adjudicate,
    adjudicate_all,
    apply_pairs,
    claims_task,
    numbered_passages,
    pairs_to_judge,
    shared_claims,
    split_unjudged,
)
from models.claim import Claim, ClaimCategory, Evidence
from models.claim import VerificationStatus as S
from models.research import ComparisonOutput, FactCheckOutput, PairOutput, Verdict
from models.source import ContentStatus, SourceType
from tests.conftest import make_source

TEXT = "The lighthouse was finished in 1887."


@pytest.fixture
def sources(registry):
    """S1 official, S2 and S3 secondary on different sites, S4 same site as S2, S5 excerpt only."""
    registry.add(make_source("https://a.gov/x", TEXT, is_primary=True, source_type=SourceType.OFFICIAL))
    registry.add(make_source("https://one.example.com/x", TEXT))
    registry.add(make_source("https://two.example.org/x", TEXT))
    registry.add(make_source("https://www.example.com/y", TEXT))
    registry.add(make_source("https://three.example.net/x", TEXT, content_status=ContentStatus.SNIPPET))
    return registry


def check(registry, status, ids=(), category=ClaimCategory.GENERAL, against=(), quote=TEXT):
    evidence = [Evidence(source_id=i, quote=quote) for i in ids]
    evidence += [Evidence(source_id=i, quote=quote, stance="contradicts") for i in against]
    claim = Claim(id="C1", text="Finished in 1887", category=category)
    return adjudicate(claim, Verdict(claim_id="C1", status=status, explanation="Because.", evidence=evidence), registry)


@pytest.mark.parametrize(
    ("ids", "category", "expected"),
    [
        (["S1"], ClaimCategory.GENERAL, S.VERIFIED),
        (["S2"], ClaimCategory.GENERAL, S.PARTIALLY_VERIFIED),
        (["S2", "S3"], ClaimCategory.GENERAL, S.VERIFIED),
        (["S2", "S4"], ClaimCategory.GENERAL, S.PARTIALLY_VERIFIED),
        (["S2", "S5"], ClaimCategory.GENERAL, S.PARTIALLY_VERIFIED),
        (["S1"], ClaimCategory.HEALTH, S.PARTIALLY_VERIFIED),
        (["S1", "S3"], ClaimCategory.HEALTH, S.VERIFIED),
        ([], ClaimCategory.GENERAL, S.UNVERIFIED),
        (["S99"], ClaimCategory.GENERAL, S.UNVERIFIED),
    ],
    ids=[
        "primary",
        "one-secondary",
        "two-sites",
        "same-site-twice",
        "excerpt",
        "health-one",
        "health-two",
        "none",
        "invented",
    ],
)
def test_what_verified_requires(sources, ids, category, expected):
    claim = check(sources, S.VERIFIED, ids, category)
    assert claim.status == expected
    assert claim.explanation.startswith("Because.")
    assert ("Status lowered" in claim.explanation) == (expected != S.VERIFIED)


@pytest.mark.parametrize("category", [c for c in ClaimCategory if c != ClaimCategory.GENERAL])
def test_every_sensitive_category_needs_two_sources(sources, category):
    assert check(sources, S.VERIFIED, ["S1"], category).status == S.PARTIALLY_VERIFIED


def test_a_made_up_quote_is_not_evidence(sources):
    claim = check(sources, S.VERIFIED, ["S1"], quote="The lighthouse was demolished in 1912.")
    assert claim.status == S.UNVERIFIED
    assert "not in the source" in claim.flags[0]


def test_contradiction_needs_evidence(sources):
    assert check(sources, S.CONTRADICTED).status == S.UNVERIFIED
    assert check(sources, S.CONTRADICTED, against=["S1"]).status == S.CONTRADICTED
    assert check(sources, S.VERIFIED, ["S1"], against=["S3"]).status == S.PARTIALLY_VERIFIED


def test_outdated_needs_evidence(sources):
    assert check(sources, S.OUTDATED).status == S.UNVERIFIED
    assert check(sources, S.OUTDATED, ["S1"]).status == S.OUTDATED


def test_status_is_never_raised(sources):
    assert check(sources, S.UNVERIFIED, ["S1", "S2", "S3"]).status == S.UNVERIFIED


def test_claims_without_a_verdict_stay_unverified(sources):
    claims = [Claim(id="C1", text="a"), Claim(id="C2", text="b")]
    verdict = Verdict(
        claim_id="C2", status=S.VERIFIED, explanation="x", evidence=[Evidence(source_id="S1", quote=TEXT)]
    )
    adjudicate_all(claims, FactCheckOutput(verdicts=[verdict]), sources)
    assert [c.status for c in claims] == [S.UNVERIFIED, S.VERIFIED]
    assert "no verdict" in claims[0].explanation


def test_disputed_claims_become_conflicts(sources):
    [conflict] = claim_conflicts([check(sources, S.CONTRADICTED, ["S2"], against=["S1"])])
    assert conflict.source_ids == ["S2", "S1"]


def test_the_same_quote_read_as_a_contradiction_counts_against_the_claim(sources):
    claim = Claim(id="C1", text="Finished in 1901", evidence=[Evidence(source_id="S1", quote=TEXT, located=True)])
    against = Evidence(source_id="S1", quote=TEXT, stance="contradicts")
    verdict = Verdict(claim_id="C1", status=S.CONTRADICTED, explanation="It says 1887.", evidence=[against])
    assert adjudicate(claim, verdict, sources).status == S.CONTRADICTED
    assert [e.stance for e in claim.evidence] == ["contradicts"]


def test_an_unproven_contradiction_is_not_partial_support(sources):
    assert check(sources, S.CONTRADICTED, ["S1"]).status == S.UNVERIFIED


def test_a_failed_recheck_keeps_earlier_verdicts(sources):
    claim = check(sources, S.VERIFIED, ["S1"])
    adjudicate_all([claim], None, sources)
    assert claim.status == S.VERIFIED


def test_a_paper_and_its_listing_are_not_two_sources(registry):
    title = "Aspirin and mortality in older adults"
    paper = {"source_type": SourceType.ACADEMIC, "is_primary": True}
    registry.add(make_source("https://doi.org/10.1000/abc", TEXT, title=title, doi="10.1000/abc", **paper))
    registry.add(make_source("https://pubmed.ncbi.nlm.nih.gov/1/", TEXT, title=f"{title} - PubMed", **paper))
    assert len(registry) == 1
    for page in ("a", "b"):
        registry.add(make_source(f"https://www.stanford.edu/{page}", TEXT, title=f"Page {page}", **paper))
    assert check(registry, S.VERIFIED, ["S2", "S3"], ClaimCategory.HEALTH).status == S.PARTIALLY_VERIFIED


def test_a_preprint_and_its_published_version_are_one_origin(registry):
    """Europe PMC lists both, under different DOIs and titles."""
    team = "Burel J, Trost O, Demeyere M et al."
    for number, author in enumerate([team, team, "Jean Burel, Olivier Trost, Mats Demeyere", "Luu NK, Severance S"]):
        registry.add(make_source(f"https://doi.org/10.1/{number}", TEXT, doi=f"10.1/{number}", author=author))
    evidence = [Evidence(source_id=s.id, quote=TEXT) for s in registry.all()]
    assert len(registry.independent_origins(evidence[:2])) == 1
    assert len(registry.independent_origins([evidence[2], evidence[0]])) == 1
    assert len(registry.independent_origins(evidence)) == 2


@pytest.mark.parametrize(
    ("title", "publisher", "category", "expected"),
    [
        ("Bridges: A Systematic Review", "Journal", ClaimCategory.SCIENTIFIC, S.VERIFIED),
        ("A meta-analysis of bridges", "Journal", ClaimCategory.HEALTH, S.VERIFIED),
        ("Bridges: A Systematic Review", "Research Square preprint", ClaimCategory.SCIENTIFIC, S.PARTIALLY_VERIFIED),
        ("Bridges: A Systematic Review", "Journal", ClaimCategory.LEGAL, S.PARTIALLY_VERIFIED),
        ("Bridges in one town", "Journal", ClaimCategory.SCIENTIFIC, S.PARTIALLY_VERIFIED),
    ],
)
def test_one_published_systematic_review_can_carry_a_scientific_claim(registry, title, publisher, category, expected):
    paper = make_source(
        "https://doi.org/10.1/r", TEXT, title=title, publisher=publisher, source_type=SourceType.ACADEMIC
    )
    registry.add(paper)
    claim = check(registry, S.VERIFIED, ["S1"], category)
    assert claim.status == expected
    assert ("Rests on one systematic review" in claim.flags) == (expected == S.VERIFIED)


# --- Findings that several sources share ----------------------------------------------------

ONE = "Accuracy drops by 3-6% at 3 bits, which is noticeable on hard tasks."
TWO = "Scalar methods lose accuracy sharply at 3 bits or fewer."
THREE = "VPTQ loses accuracy at 3 bits."


@pytest.fixture
def compared(registry):
    registry.add(make_source("https://one.example.com/x", ONE))
    registry.add(make_source("https://two.example.org/x", TWO))
    registry.add(make_source("https://www.example.com/y", THREE))  # The same site as the first.
    return registry


def shared(registry, statement, *numbers):
    output = ComparisonOutput(shared=[{"statement": statement, "passages": list(numbers)}])
    return shared_claims(output, [("S1", ONE), ("S2", TWO), ("S3", THREE)], ClaimCategory.SCIENTIFIC, registry)


def test_statements_keep_the_listed_passages(compared):
    [found] = shared(compared, "Accuracy drops noticeably at 3 bits", "P1", "P2", "P9", "P0")
    assert [e.source_id for e in found.evidence] == ["S1", "S2"] and all(e.located for e in found.evidence)


@pytest.mark.parametrize(
    ("statement", "numbers"),
    [
        ("Accuracy drops noticeably at 3 bits", ["P9"]),
        ("Accuracy drops by 12% at 3 bits", ["P1", "P2"]),
        ("VPTQ loses accuracy at 3 bits", ["P2"]),
    ],
    ids=["invented passage", "invented number", "another method"],
)
def test_unfounded_statements_are_dropped(compared, statement, numbers):
    assert shared(compared, statement, *numbers) == []


def test_pairs_leave_out_passages_without_the_claims_numbers(compared):
    evidence = [Evidence(source_id="S1", quote=ONE, located=True)]
    plain = Claim(id="C1", text="Accuracy is lost sharply at 3 bits (2023)", evidence=evidence)
    numeric = Claim(id="C2", text="Accuracy is lost sharply at 3 bits, by 6%", evidence=evidence)
    pairs = pairs_to_judge([plain, numeric], compared)
    assert ("C1", "S2") in {(c.id, s) for c, s, _ in pairs} and "C2" not in {c.id for c, _, _ in pairs}


def test_only_clear_answers_become_evidence(compared):
    claims = [Claim(id=f"C{n}", text="Accuracy falls at 3 bits") for n in range(1, 5)]
    pairs = [(c, "S2", TWO) for c in claims]
    shows = ["all", "part", "contradicts", "nothing", "all"]
    output = PairOutput(answers=[{"pair": n, "shows": s} for n, s in enumerate(shows, 1)])
    apply_pairs(output, pairs, compared)
    assert [[e.stance for e in c.evidence] for c in claims] == [["supports"], [], ["contradicts"], []]


def test_a_passage_inside_another_is_listed_once():
    evidence = [Evidence(source_id="S1", quote="at 3 bits", located=True)]
    claims = [Claim(id="C1", text="x", evidence=evidence)]
    found = [
        ("[S1] passage that may bear on C1", TWO),
        ("[S2] passage that may bear on C1", "Accuracy falls at 3 bits."),
    ]
    assert numbered_passages(claims, found) == [("S1", "at 3 bits"), ("S2", "Accuracy falls at 3 bits.")]


def test_a_vague_source_does_not_confirm_a_claims_numbers(registry):
    """Seen in a real run: one source gave the range, two only said that accuracy suffers."""
    exact = "With 4-bit weights the quality drop can range from 2-15%."
    vague = "Low-bit quantization causes degradation of the models."
    registry.add(make_source("https://one.example.com/x", exact))
    registry.add(make_source("https://two.example.org/x", vague))
    registry.add(make_source("https://three.example.net/x", f"We agree. {exact}"))
    text = "With 4-bit quantization, accuracy drops by 2% to 15%, as shown in 2025"

    def judge(second, quote):
        evidence = [Evidence(source_id="S1", quote=exact), Evidence(source_id=second, quote=quote)]
        verdict = Verdict(claim_id="C1", status="VERIFIED", explanation="Yes.", evidence=evidence)
        return adjudicate(Claim(id="C1", text=text, category=ClaimCategory.SCIENTIFIC), verdict, registry)

    lowered = judge("S2", vague)
    assert lowered.status == S.PARTIALLY_VERIFIED and "does not give the claim's numbers" in lowered.explanation
    assert judge("S3", exact).status == S.VERIFIED


def test_one_finding_in_several_wordings_is_one_claim(registry):
    """Seen in a real run, where it made four verified claims out of one."""
    texts = [f"Text {n}: spaced repetition helps memory, and at 3 bits, 8 bits." for n in range(1, 7)]
    for number, text in enumerate(texts, 1):
        registry.add(make_source(f"https://site{number}.example/x", text))
    passages = [(f"S{n}", text) for n, text in enumerate(texts, 1)]
    wordings = [
        ("Spaced repetition is a method that can improve long-term memory retention.", "123456"),
        ("Using spaced repetition is a scientifically supported strategy for improving memory retention.", "2345"),
        ("Spaced repetition is a learning strategy that improves long-term memory.", "1234"),
        ("Spaced repetition is a technique that helps with long-term memory.", "35"),
    ]

    def kept(statements):
        output = ComparisonOutput(shared=[{"statement": s, "passages": [f"P{n}" for n in p]} for s, p in statements])
        return [c.text for c in shared_claims(output, passages, ClaimCategory.SCIENTIFIC, registry)]

    assert kept(wordings) == [wordings[0][0]]
    # Other numbers or other passages make another finding.
    other = [("Accuracy holds at 8 bits", "12"), ("Accuracy drops at 3 bits", "12"), ("Accuracy drops at 3 bits", "56")]
    assert len(kept(other)) == 3


STUDIED = "We study four models with 3-4 bit methods: GPTQ, AWQ, NF and EQAT."
SHOWN = "Methods such as GPTQ push performance to 3-4 bits with little accuracy drop."


def test_studying_a_subject_does_not_confirm_a_result(registry):
    """Seen in a real run, twice, in a report that scored 93."""
    registry.add(make_source("https://one.example/x", SHOWN))
    registry.add(make_source("https://two.example/x", STUDIED))
    registry.add(make_source("https://three.example/x", "At 3-4 bits GPTQ remains nearly lossless."))
    claim = {"id": "C1", "text": "GPTQ can reach 3-4 bits with little accuracy drop", "category": "scientific"}

    def judge(second, quote):
        evidence = [Evidence(source_id="S1", quote=SHOWN), Evidence(source_id=second, quote=quote)]
        verdict = Verdict(claim_id="C1", status="VERIFIED", explanation="Yes.", evidence=evidence)
        return adjudicate(Claim(**claim), verdict, registry)

    lowered = judge("S2", STUDIED)
    assert lowered.status == S.PARTIALLY_VERIFIED and "gives no result" in lowered.explanation
    assert judge("S3", "At 3-4 bits GPTQ remains nearly lossless.").status == S.VERIFIED


def test_the_comparers_other_passages_are_still_to_be_judged():
    def shared(text):
        evidence = [Evidence(source_id="S2", quote=STUDIED), Evidence(source_id="S1", quote=SHOWN)]
        return Claim(id="N1", text=text, evidence=evidence)

    text = "GPTQ can push performance to 3-4 bits with little accuracy drop"
    [new], pairs = split_unjudged([shared(text)], [])
    assert [e.source_id for e in new.evidence] == ["S1"] and pairs == [(new, "S2", STUDIED)]
    # A statement that repeats a claim is not added; its passages are judged for that claim.
    claim = Claim(id="C1", text=f"{text}.", evidence=[Evidence(source_id="S1", quote=SHOWN)])
    assert split_unjudged([shared(text)], [claim]) == ([], [(claim, "S2", STUDIED)])


def test_a_second_check_need_not_repeat_quotes_on_record(sources):
    """The fact-checker is told not to copy out what is already there."""
    verdict = Verdict(claim_id="C1", status=S.OUTDATED, explanation="Because.")
    assert adjudicate(check(sources, S.OUTDATED, ["S1"]), verdict, sources).status == S.OUTDATED
    verdict = Verdict(claim_id="C1", status=S.CONTRADICTED, explanation="Because.")
    assert adjudicate(check(sources, S.CONTRADICTED, against=["S1"]), verdict, sources).status == S.CONTRADICTED


def test_the_checker_sees_how_a_quote_was_read_and_can_correct_it(sources):
    claim = check(sources, S.VERIFIED, ["S1"], against=["S3"])
    task = claims_task([claim])
    assert "[S1], recorded as supports" in task and "[S3], recorded as contradicts" in task
    right = Evidence(source_id="S3", quote=TEXT, stance="supports")
    verdict = Verdict(claim_id="C1", status=S.VERIFIED, explanation="Because.", evidence=[right])
    assert adjudicate(claim, verdict, sources).status == S.VERIFIED
