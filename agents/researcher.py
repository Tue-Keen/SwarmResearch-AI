"""Agent 2: finds and extracts evidence. Also turns agents' claim drafts into checked claims."""

from __future__ import annotations

import re
from itertools import pairwise

from agents.base import AgentSpec
from models.claim import HIGH_STAKES, Claim, ClaimCategory, Evidence
from models.research import ClaimDraft, PrimaryFindings
from tools.citation_manager import SourceRegistry
from tools.numbers import values_in
from tools.passages import sentences, states_outcome, subject_of

SPEC = AgentSpec(
    key="primary",
    name="Primary-Research-Agent",
    description="You extract factual evidence from reputable online sources.",
    instructions="""
Work on the subtasks marked [primary]. State each finding as a single checkable claim with exact
supporting quotes, preferring original and official sources. Cover every source that bears on the
question: give at least one claim from each, above all from sources that point the other way or
limit the answer. Start with the findings that answer the question itself and that more than one
source shows, in words that fit all of them, and quote each of them. A result that only one paper
reports about its own method matters less. Leave out facts that do not help answer the question, such as how a
tool or method works. A study that found no effect is a finding. State each finding once.
Give at most 8 claims, or one for each source if there are more sources.
Under "unanswered", list at most 3 things the sources leave open. Under "outdated_sources", list only
sources that newer information in the pack replaces.
""",
    output=PrimaryFindings,
    shares_material=True,
)

# Backstop for a model that labels a sensitive claim "general".
_CATEGORY_WORDS = {
    ClaimCategory.HEALTH: r"\b(disease|patients?|mortality|vaccin\w+|cancer|clinical|symptoms?|dos(e|age)|treatment|drug)\b",
    ClaimCategory.LEGAL: r"\b(unlawful|illegal|statutes?|court|ruling|legislation|regulation requires)\b",
    ClaimCategory.FINANCIAL: r"\b(revenue|stock|shares|inflation|interest rates?|gdp|profits?|investment returns?)\b",
    ClaimCategory.POLITICAL_STATISTICS: r"\b(voters?|election|turnout|polls?|approval rating|unemployment rate|crime rate)\b",
    ClaimCategory.SCIENTIFIC: r"\b(study|studies|researchers|experiment|statistically|meta-analysis|trial)\b",
}


def classify_claim(text: str, given: ClaimCategory) -> ClaimCategory:
    if given in HIGH_STAKES:
        return given
    for category, pattern in _CATEGORY_WORDS.items():
        if re.search(pattern, text, re.IGNORECASE):
            return category
    return given


_CITATION = re.compile(r"\s*\[S\d+(?:\s*,\s*S\d+)*\]")
# Words that say how a fact is presented and never change what is claimed.
_PRESENTATION = {"a", "an", "the", "described", "as", "this", "that", "these", "those"}
# All signs but punctuation count as words: "< 1%" is not "> 1%", and "GPTQ+" is not "GPTQ".
_WORD = re.compile(
    r"""(?<![\w.])-(?=\d)|\.\d+|[^\W_]+(?:\.\d+)*(?:'[^\W_]+)?|[^\w\s.,;:!?'"\u2018\u201c\u201d()\[\]{}*`-]"""
)
# Both mean that the numbers in a model are stored in fewer bits.
_FEWER_BITS = re.compile(
    r"\b((?:models?|weights|networks?|LLMs?) (?:(?:is|are|was|were) )?)(?:dropped|reduced|quantised)"
    r"(?= (?:to|below|under) \d[\d.\s-]*bits?\b)",
    re.IGNORECASE,
)


def _words(text: str) -> list[str]:
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text.replace("\u2019", "'").replace("%", " percent "))
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    words = _WORD.findall(_FEWER_BITS.sub(r"\1quantized", text))
    # A capital A inside a sentence is a name, as in "hepatitis A".
    return [w for n, w in enumerate(words) if w.lower() not in _PRESENTATION or (w == "A" and n)]


def _wording(text: str) -> list[str]:
    return [w.lower() for w in _words(text)]


def same_claim(a: str, b: str) -> bool:
    """The same words in the same order, apart from articles and "described as".

    Deliberately strict. A repeated claim is harmless, but merging "rose" with "fell" would let
    evidence for one count as support for the other.
    """
    return bool(_wording(a)) and _wording(a) == _wording(b)


# Words that begin a limit, such as "in mice". Others may change what comes before ("iron" and "iron deficiency")
# or add a second finding ("and women").
_LIMITS = set(
    "in at on for among across within during under over above below between after before until since when whenever"
    " where if using with via through than compared only mainly mostly partly particularly especially often"
    " sometimes quickly slowly".split()
)
_NEGATION = re.compile(
    r"\b(?:no|not|never|none|neither|nor|without|cannot|nothing|nobody|hardly|barely|scarcely|rarely|seldom|few"
    r"|little|except|unless)\b|n't\b",
    re.IGNORECASE,
)
_PLURAL_VERB = {"is": "are", "was": "were", "has": "have", "does": "do"}


def _plain(text: str) -> list[str]:
    """The words, with a few forms made equal that mean the same when two claims rest on one passage.

    "The GPTQ method" is GPTQ, "the LLaMA3 model suffers" is "LLaMA3 models suffer", and "can cause" is "causes".
    """
    name = subject_of(text)
    if name:
        text = re.sub(rf"\b{name} method\b", name, text)
    if re.search(r"\d", name):  # One version, unlike "the OpenAI model", which may be any of several.
        text = re.sub(
            rf"^(?:The )?{name} model (\w+)",
            lambda m: f"{name} models {_PLURAL_VERB.get(m[1], m[1].removesuffix('s'))}",
            text,
        )
    words = _words(text)
    plain = []
    for before, word in pairwise(["", *words]):
        if before.lower() == "can":
            word += "es" if word.endswith(("s", "x", "z", "ch", "sh")) else "s"
        if word.lower() != "can":
            plain.append(word)
    return plain


def _only_limits(claim: list[str], start: int, own: list[Evidence], others: list[Evidence]) -> bool:
    """Whether the words of a claim from start on only narrow the rest, and its passage gives no reason for doubt.

    The passage is what the claim quotes itself, and what the others quote for the claim without those words.
    """
    ending = claim[start:]
    said, quotes = " ".join(ending), " ".join(e.quote for e in own)
    if ending[0].lower() not in _LIMITS or _NEGATION.search(said) or states_outcome(said):
        return False
    names = {w.lower() for w in ending if w != w.lower()}
    numbers = set(values_in(said))
    if not (names <= set(_wording(quotes)) and numbers <= set(values_in(quotes))):
        return False
    # In "by 2 points at 4 bits and by 9 at 2 bits", or "in rats but not in mice", the limit may be that of
    # another result.
    passage = " ".join(e.quote for e in [*own, *others])
    begun = [w.lower() for w in ending[:2]]
    return not (
        _NEGATION.search(passage)
        or any(word == begun[0] and [word, after] != begun for word, after in pairwise(_wording(passage)))
        or (numbers and set(values_in(passage)) - set(values_in(" ".join(claim))))
    )


def _quoted_within(some: list[Evidence], others: list[Evidence]) -> bool:
    """Whether every sentence quoted in some is also quoted in others, even if it was cut elsewhere."""

    def pieces(evidence: list[Evidence]) -> list[tuple[str, str, str]]:
        return [(e.source_id, e.stance, f" {' '.join(_wording(s))} ") for e in evidence for s in sentences(e.quote)]

    known = pieces(others)
    return bool(some) and all(
        any(source == s and stance == t and (text in k or k in text) for s, t, k in known)
        for source, stance, text in pieces(some)
    )


def reworded_claim(existing: Claim, text: str, evidence: list[Evidence]) -> bool | None:
    """Whether a new claim says the same as an existing one, on the same passage.

    None if not; else True if the new one says more. Then it should be kept, because dropping "in mice" or "can"
    would claim more than the source says. Any other difference in wording makes another claim: code cannot tell
    a synonym from "rats", "south" or "after".
    """
    old, new = _plain(existing.text), _plain(text)
    cautious = [_wording(t).count("can") for t in (existing.text, text)]
    fuller = (len(new), cautious[1]) > (len(old), cautious[0])
    short, long = (old, new) if fuller else (new, old)
    if not short or [w.lower() for w in long[: len(short)]] != [w.lower() for w in short]:
        return None
    if cautious[fuller] < cautious[not fuller]:
        return None
    less, more = (existing.evidence, evidence) if fuller else (evidence, existing.evidence)
    if not _quoted_within(less, more):
        return None
    # A limit from a sentence that only one of them quotes may belong to another finding.
    if len(long) > len(short) and not (_only_limits(long, len(short), more, less) and _quoted_within(more, less)):
        return None
    return fuller


_RANK = {"high": 0, "medium": 1, "low": 2}


def merge_claims(
    existing: list[Claim], drafts: list[ClaimDraft], found_by: str, registry: SourceRegistry, limit: int
) -> tuple[list[Claim], int, int]:
    """Add drafts to the claim list, keeping only quotes that are really in their source.

    When the list is full, a more important claim replaces an unchecked, less important one.
    Returns (new claims, quotes rejected, claims left out).
    """
    added: list[Claim] = []
    rejected = left_out = 0
    next_id = max((int(c.id[1:]) for c in existing), default=0) + 1
    for draft in drafts:
        text = _CITATION.sub("", draft.text).strip()  # the evidence already names the source
        if not text:
            continue
        evidence, bad = registry.check_evidence(draft.evidence)
        rejected += bad
        match = next((c for c in existing if same_claim(c.text, text)), None)
        if match:
            seen = {(e.source_id, e.quote) for e in match.evidence}
            match.evidence += [e for e in evidence if (e.source_id, e.quote) not in seen]
            continue
        # A checked claim was judged as it stands, so words that limit it make a new one.
        repeats = ((c, reworded_claim(c, text, evidence)) for c in existing)
        repeat = next(((c, fuller) for c, fuller in repeats if fuller is False or (fuller and not c.checked)), None)
        if repeat:
            claim, fuller = repeat
            if fuller:
                # With its own quotes only: those of the other claim need not show the limit.
                claim.text, claim.evidence = text, evidence
                given = claim.category if claim.category in HIGH_STAKES else draft.category
                claim.category = classify_claim(text, given)
            continue
        if len(existing) >= limit:
            left_out += 1
            weakest = max((c for c in existing if not c.checked), key=lambda c: _RANK[c.importance], default=None)
            if weakest is None or _RANK[weakest.importance] <= _RANK[draft.importance]:
                continue
            existing.remove(weakest)
            added = [c for c in added if c is not weakest]
        claim = Claim(
            id=f"C{next_id}",
            text=text,
            category=classify_claim(text, draft.category),
            importance=draft.importance,
            evidence=evidence,
            found_by=found_by,
        )
        next_id += 1
        existing.append(claim)
        added.append(claim)
    return added, rejected, left_out
