"""One finding reported twice becomes one claim. Two findings that only look alike never do."""

from __future__ import annotations

import pytest

from agents.researcher import merge_claims, same_claim
from models.claim import Claim, ClaimCategory, Evidence
from models.research import ClaimDraft
from tests.conftest import make_source

# Two findings that a model reported twice in real runs.
DROPPED = (
    "Quantization to 8-bits barely affects performance, while noticeable drops are observed only after "
    "the models are dropped below 3.0\u20133.25 bits on average using Quanto."
)
QUANTIZED = DROPPED.replace("the models are dropped", "models are quantized")
LIMITED = (
    "The LLaMA3 model suffers from non-negligible degradation in linguistic and visual contexts, particularly "
    "under ultra-low bit widths when assessed with post-training quantization methods."
)
GENERAL = (
    "LLaMA3 models suffer from non-negligible degradation in linguistic and visual contexts, particularly "
    "under ultra-low bit widths."
)
SAID = (
    "LLaMA3 still suffers from non-negligible degradation in linguistic and visual contexts, particularly under "
    "ultra-low bit widths."
)
PAPER = f"We evaluate ten post-training quantization methods. Our results indicate that {SAID} More work is needed."

both_orders = pytest.mark.parametrize("order", [1, -1])


def merged(registry, *drafts: tuple[str, str], claims: list[Claim] | None = None) -> list[Claim]:
    """The claims left of (text, quote) drafts. A quote that is not in a source is no evidence."""
    claims = [] if claims is None else claims
    found = [ClaimDraft(text=t, evidence=[Evidence(source_id="S1", quote=q)] if q else []) for t, q in drafts]
    merge_claims(claims, found, "agent", registry, 10)
    return claims


@both_orders
def test_a_finding_in_other_words_without_evidence_is_one_claim(registry, order):
    claims = merged(registry, *[(DROPPED, ""), (QUANTIZED, "")][::order])
    assert len(claims) == 1 and claims[0].evidence == []


@both_orders
@pytest.mark.parametrize(
    ("limited_quote", "general_quote"),
    [
        (SAID, SAID),
        (f"Our results indicate that {SAID}", SAID),  # one sentence, cut in two ways
        (SAID, f"Our results indicate that {SAID}"),
    ],
)
def test_the_claim_with_the_limit_is_kept_on_its_own_quote(registry, order, limited_quote, general_quote):
    registry.add(make_source(content=PAPER))
    [claim] = merged(registry, *[(LIMITED, limited_quote), (GENERAL, general_quote)][::order])
    assert claim.text == LIMITED
    assert [e.quote for e in claim.evidence] == [limited_quote]


@both_orders
@pytest.mark.parametrize("limited_quote", ["", "We evaluate ten post-training quantization methods.", PAPER])
def test_a_limit_from_elsewhere_makes_another_claim(registry, order, limited_quote):
    """The methods may have been tested on something else, so the first quote may not stand behind them."""
    registry.add(make_source(content=PAPER))
    claims = merged(registry, *[(LIMITED, limited_quote), (GENERAL, SAID)][::order])
    assert {c.text: [e.quote for e in c.evidence] for c in claims} == {
        LIMITED: [limited_quote] if limited_quote else [],
        GENERAL: [SAID],
    }


LOOK_ALIKES = [
    # who or what it is about
    ("The drug lowered blood pressure by a tenth in mice on a salty diet", "mice", "rats"),
    ("Output went up sharply in the north of the country after the reform", "north", "south"),
    ("Quantization to 4 bits hurts small language models on reasoning tasks", "small", "large"),
    ("The GPTQ method can compress large models on consumer hardware", "GPTQ", "AWQ"),
    ("Medicare spending on older patients passed the budget in every state", "Medicare", "Medicaid"),
    ("Hepatitis A cases went up in every district of the city", "Hepatitis A", "Hepatitis"),
    ("GPTQ+ compresses large models on consumer hardware", "GPTQ+", "GPTQ"),
    ("The LLaMA3 model suffers most at low bit widths", "The LLaMA3 model suffers", "Both LLaMA3 models suffer"),
    ("LLaMA3 models suffer most at low bit widths", "LLaMA3 models suffer", "A LLaMA3 model suffers"),
    ("OpenAI models refuse to answer in most languages", "OpenAI models refuse", "The OpenAI model refuses"),
    # which way it went
    ("Output rose in every region of the country after the reform", "rose", "fell"),
    ("Models are quantized below 3 bits, after which accuracy drops", "drops", "rises"),
    ("Accuracy is dropped below 3 bits on average using Quanto", "Accuracy is dropped", "Models are quantized"),
    ("The US has higher cycling rates than the UK in every survey", "US has higher cycling rates than the UK", None),
    # how much
    ("Accuracy holds when models are quantized below 3 bits on average", "3 bits", "4 bits"),
    ("Accuracy holds when models are quantized below 3 bits on average", "below", "to"),
    ("Quantized models keep more than 90 percent of their accuracy", "more than", "less than"),
    ("The loss of accuracy is < 1% at 4 bits on every task", "<", ">"),
    ("Output changed by -5% in the year after the reform", "-5%", "5%"),
    ("GPTQ makes the file smaller by 4% on every model", "4%", "4\u00d7"),
    ("The file is 1/4 of its size on every disk", "1/4", "1-4"),
    ("The device costs $300 in every shop in the country", "$", "\u20ac"),
    ("The model needs 3,5 bits per weight on average", "3,5", "35"),
    # whether and when
    ("Quantized models with calibration data keep their accuracy", "with", "without"),
    ("Quantization to 4 bits may hurt language models on reasoning tasks", "may", "does"),
    ("Quantization to 4 bits may hurt language models on reasoning tasks", "may hurt", "hurts"),
    ("Patients slept longer before the drug was given in the evening", "before", "after"),
    ("The treatment works in patients over sixty years of age", "works", "never works"),
    # words at the end that do more than limit it
    ("The diet lowers iron", "iron", "iron deficiency"),
    ("The treatment works", "works", "works in no patients"),
    ("The treatment works", "works", "works in hardly any patients"),
    ("The study recruited men", "men", "men and women"),
    ("GPTQ compresses models", "models", "models with better accuracy"),
]
UK_FIRST = "UK has higher cycling rates than the US"


@both_orders
@pytest.mark.parametrize("quoted", ["nothing", "one passage", "own sentence"])
@pytest.mark.parametrize(("text", "part", "other"), LOOK_ALIKES)
def test_look_alikes_stay_apart(registry, text, part, other, quoted, order):
    changed = text.replace(part, other or UK_FIRST)
    assert changed != text
    registry.add(make_source(content=f"{text}. {changed}."))
    quotes = {"nothing": ("", ""), "one passage": (f"{text}. {changed}.",) * 2, "own sentence": (text, changed)}[quoted]
    drafts = list(zip((text, changed), quotes, strict=True))[::order]
    claims = merged(registry, *drafts)
    assert [(c.text, [e.quote for e in c.evidence]) for c in claims] == [(t, [q] if q else []) for t, q in drafts]


@pytest.mark.parametrize(
    ("ending", "kept"),
    [
        ("at 4 bits", 1),
        ("at 3 bits", 2),  # the quote says 4
        ("on consumer hardware", 1),
        ("on Android phones", 2),  # the quote names no such thing
        ("at 4 bits and speeds them up", 2),
    ],
)
def test_a_number_or_name_that_is_added_must_be_in_the_quote(registry, ending, kept):
    quote = "GPTQ compresses models at 4 bits on consumer hardware."
    registry.add(make_source(content=quote))
    claims = merged(registry, ("GPTQ compresses models", quote), (f"GPTQ compresses models {ending}", quote))
    assert len(claims) == kept and claims[-1].text.endswith(ending)


@both_orders
@pytest.mark.parametrize(
    ("text", "ending", "quote"),
    [
        ("Accuracy fell by 2 points", "at 2 bits", "Accuracy fell by 2 points at 4 bits and by 9 points at 2 bits."),
        (
            "Accuracy fell by 2 points",
            "at 2 bits",
            "Accuracy fell by 2 points at 4 bits and |by 9 or 2 points at 2 bits",
        ),
        (
            "The drug lowered blood pressure",
            "in mice",
            "The drug lowered blood pressure in rats. It did so in mice too.",
        ),
        ("The drug lowered blood pressure", "in mice", "The drug lowered blood pressure in rats and mice."),
        ("The drug lowered blood pressure", "in mice", "The drug lowered blood pressure in mice, but not at first."),
        ("Accuracy fell by 2 points", "at 2 bits", "Accuracy fell by 2 points for 4-bit models and by 9 at 2 bits."),
        ("GPTQ loses 2 points", "on LLaMA3", "GPTQ loses 2 points on LLaMA2 and 5 points on LLaMA3."),
    ],
)
def test_a_limit_is_not_added_if_the_passage_may_give_it_to_something_else(registry, order, text, ending, quote):
    whole = quote.replace("|", "")  # the limited claim quotes only what follows the mark
    registry.add(make_source(content=whole))
    drafts = [(text, whole), (f"{text} {ending}", quote.split("|")[-1])][::order]
    assert [c.text for c in merged(registry, *drafts)] == [t for t, _ in drafts]


@both_orders
def test_the_careful_wording_is_kept(registry, order):
    quote = "GPTQ is able to cause errors in long texts."
    registry.add(make_source(content=quote))
    texts = ["GPTQ can cause errors in long texts", "GPTQ causes errors in long texts"][::order]
    assert [c.text for c in merged(registry, *((t, quote) for t in texts))] == ["GPTQ can cause errors in long texts"]
    # Neither of these says all that the other does.
    texts = ["GPTQ can cause errors", "GPTQ causes errors in long texts"][::order]
    assert len(merged(registry, *((t, quote) for t in texts))) == 2


def test_a_checked_claim_keeps_its_words_and_a_limit_is_not_lost(registry):
    registry.add(make_source(content=PAPER))
    claims = merged(registry, (GENERAL, SAID))
    claims[0].checked = True
    assert [c.text for c in merged(registry, (LIMITED, SAID), claims=claims)] == [GENERAL, LIMITED]
    claims[1].checked = True
    assert len(merged(registry, (LIMITED, SAID), (GENERAL, SAID), claims=claims)) == 2


def test_support_from_a_second_source_is_not_lost(registry):
    registry.add(make_source("https://one.example/a", PAPER))
    registry.add(make_source("https://two.example/b", f"A survey agrees: {SAID}"))
    both = [Evidence(source_id=s, quote=SAID) for s in ("S1", "S2")]
    claims: list[Claim] = []
    drafts = [ClaimDraft(text=GENERAL, evidence=both), ClaimDraft(text=LIMITED, evidence=both[:1])]
    merge_claims(claims, drafts, "agent", registry, 10)
    assert [len(c.evidence) for c in claims] == [2, 1]


def test_a_limit_can_make_a_claim_sensitive(registry):
    quote = "The method finds more errors in patients with cancer."
    registry.add(make_source(content=quote))
    [claim] = merged(registry, ("The method finds more errors", quote), (quote, quote))
    assert claim.category == ClaimCategory.HEALTH


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("It keeps 95% of accuracy", "It keeps 95 percent of the accuracy"),
        ("It has 1,000 users", "It has 1000 users"),
        ("Weights are reduced to 4-bits", "The weights are quantised to 4 bits"),
    ],
)
def test_other_spellings_of_the_same_words(a, b):
    assert same_claim(a, b)
