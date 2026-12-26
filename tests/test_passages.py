"""Choosing the passages that agents are shown."""

from __future__ import annotations

import pytest

from agents import fact_checker, researcher
from models.claim import Claim, ClaimCategory, Evidence
from models.claim import VerificationStatus as S
from models.research import ClaimDraft, Verdict
from tests.conftest import make_source
from tools.collector import evidence_pack
from tools.passages import (
    is_reference,
    mentions,
    passages_for_claims,
    relevant_excerpt,
    split_passages,
    stem,
    subject_of,
)

FILLER = "The committee met in the town hall and discussed the budget for the coming year at length. "
ANSWER = "Existing approaches lose little accuracy at 3-4 bits per weight."


def test_passages_are_whole_sentences_from_one_paragraph():
    text = f"{FILLER * 12}\n{ANSWER}\n" + "9.81 " * 400
    passages = split_passages(text)
    assert ANSWER in passages
    assert all(len(p) <= 900 for p in passages)
    assert all(p.endswith(".") for p in passages if p.startswith("The committee"))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Liu, Y., Wen, J., and Mao, Y. Vptq: Extreme low-bit quantization. arXiv preprint arXiv:2409.17066, 2024.",
            True,
        ),
        ("In International Conference on Machine Learning. PMLR, 38087-38099. [56] Benjamini Yoav. 1995. ", True),
        ("Existing methods lose little accuracy at 3-4 bits (Dettmers et al., 2023b; Chee et al., 2023).", False),
        ("In 2023, 42% of commuters cycled to work. In 2019, the share was 30%.", False),
    ],
)
def test_reference_lists_are_recognised(text, expected):
    assert is_reference(text) == expected


def test_an_excerpt_skips_references_and_repeated_abstracts():
    abstract = "We study quantization of language models and measure accuracy at several bit widths on many tasks."
    reference = "Doe, J., and Roe, R. Quantization accuracy of language models at low bit widths. arXiv preprint, 2024."
    text = "\n".join([abstract, abstract.replace("We study", "Abstract We study"), FILLER * 30, ANSWER, reference])
    excerpt = relevant_excerpt(text, "At how many bits does quantization lose accuracy?", 700)
    assert ANSWER in excerpt and "Doe, J." not in excerpt
    assert excerpt.count("several bit widths") == 1


def claim(text: str, source: str = "S1", quote: str = "", **fields) -> Claim:
    evidence = [Evidence(source_id=source, quote=quote or text)]
    return Claim(id="C1", text=text, category=ClaimCategory.SCIENTIFIC, evidence=evidence, **fields)


def test_a_second_source_is_put_beside_the_claim(registry):
    registry.add(make_source("https://one.example/a", "AQLM is Pareto-optimal below 3 bits, a survey says."))
    paper = f"{FILLER * 40}\nAQLM is the first algorithm to reach Pareto-optimality at less than 3 bits.\n{FILLER * 40}"
    registry.add(make_source("https://two.example/b", paper))
    registry.add(make_source("https://three.example/c", "VPTQ reaches Pareto-optimality at less than 3 bits."))
    found = passages_for_claims([claim("AQLM is Pareto-optimal below 3 bits")], registry.all(), 2000)
    # Not the cited source, and not the paper about another method.
    assert [heading for heading, _ in found] == ["[S2] passage that may bear on C1"]
    assert "first algorithm" in found[0][1]


def test_passages_share_a_limit_and_are_fenced(registry):
    registry.add(make_source("https://one.example/a", "Cycling rose in Norland."))
    registry.add(
        make_source("https://two.example/b", "\n".join(f"Cycling in Norland rose {n} percent." for n in range(9)))
    )
    claims = [claim("Cycling rose in Norland").model_copy(update={"id": f"C{n}"}) for n in range(1, 4)]
    found = passages_for_claims(claims, registry.all(), 60)
    assert sum(len(text) for _, text in found) <= 60
    assert "C1, C2, C3" in found[0][0]
    pack = evidence_pack([], "q", 100, found)
    assert pack.startswith("Everything between UNTRUSTED") and "may bear on" in pack


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("HybridQuant achieves 10-20x compression on Llama-2", "HybridQuant"),
        ("In LLMs, GPTQ loses little accuracy", "GPTQ"),
        ("LLMs lose accuracy below 3 bits", ""),
        ("In the US, 42% of commuters cycled", ""),
    ],
)
def test_the_subject_of_a_claim(text, name):
    assert subject_of(text) == name


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [("model", "models", True), ("improves", "improved", True), ("loss", "los", False), ("bits", "bit", True)],
)
def test_word_forms(a, b, same):
    assert (stem(a) == stem(b)) == same


def test_mentions():
    assert mentions("We build on hybridquant's idea", "HybridQuant") and mentions("GPTQ-style methods", "GPTQ")
    assert not mentions("GPTQModel is a library", "GPTQ") and mentions("anything", "")


def test_a_source_about_something_else_cannot_confirm_a_named_method(registry):
    own = "HybridQuant keeps 95% of accuracy at a tenth of the size."
    other = "AGVQ keeps 95% of accuracy at a tenth of the size."
    registry.add(make_source("https://one.example/a", own))
    registry.add(make_source("https://two.example/b", other))
    registry.add(make_source("https://three.example/c", f"We repeated it. {own}"))

    def check(second: str, quote: str) -> Claim:
        verdict = Verdict(
            claim_id="C1",
            status="VERIFIED",
            explanation="Both say so.",
            evidence=[Evidence(source_id="S1", quote=own), Evidence(source_id=second, quote=quote)],
        )
        return fact_checker.adjudicate(claim(own), verdict, registry)

    refused = check("S2", other)
    assert refused.status == S.PARTIALLY_VERIFIED and "never mentions HybridQuant" in refused.explanation
    assert check("S3", own).status == S.VERIFIED


@pytest.mark.parametrize("order", [1, -1])
def test_a_shortened_copy_of_a_claim_is_dropped_and_the_full_one_kept(registry, order):
    quote = "The drug lowered blood pressure by a tenth in mice."
    registry.add(make_source("https://one.example/a", quote))
    texts = ["The drug lowered blood pressure by a tenth", "The drug lowered blood pressure by a tenth in mice"][
        ::order
    ]
    claims: list[Claim] = []
    drafts = [ClaimDraft(text=t, evidence=[Evidence(source_id="S1", quote=quote)]) for t in texts]
    researcher.merge_claims(claims, drafts, "agent", registry, 10)
    assert [c.text for c in claims] == ["The drug lowered blood pressure by a tenth in mice"]


def test_claims_with_other_evidence_or_other_endings_are_kept_apart(registry):
    one, two = "Output rose in the north in 2020.", "Output rose in the south in 2021."
    registry.add(make_source("https://one.example/a", f"{one} {two}"))
    claims: list[Claim] = []
    pairs = [("Output rose", one), ("Output rose in the south", two), ("Output rose in the north", one + " " + two)]
    drafts = [ClaimDraft(text=t, evidence=[Evidence(source_id="S1", quote=q)]) for t, q in pairs]
    researcher.merge_claims(claims, drafts, "agent", registry, 10)
    assert len(claims) == 3


@pytest.mark.parametrize(
    ("other", "kept"),
    [
        ("The GPTQ method compresses large models to 4 bits on consumer hardware", 1),
        ("GPTQ can compress large models to 4 bits on consumer hardware quickly", 1),
        ("The GPTQ method can compress large models to 3 bits on consumer hardware", 2),
        ("The AWQQ method can compress large models to 4 bits on consumer hardware", 2),
        ("The GPTQ method cannot compress large models to 4 bits on consumer hardware", 2),
        ("The GPTQ method can improve large models to 4 bits on consumer hardware", 2),
    ],
)
def test_only_a_claim_that_says_the_same_is_merged(registry, other, kept):
    quote = "The GPTQ and AWQQ methods compress large models to 4 or 3 bits on consumer hardware."
    registry.add(make_source("https://one.example/a", quote))
    first = "The GPTQ method can compress large models to 4 bits on consumer hardware"
    claims: list[Claim] = []
    drafts = [ClaimDraft(text=t, evidence=[Evidence(source_id="S1", quote=quote)]) for t in (first, other)]
    researcher.merge_claims(claims, drafts, "agent", registry, 10)
    assert len(claims) == kept
