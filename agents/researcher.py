"""Agent 2: finds and extracts evidence. Also turns agents' claim drafts into checked claims."""

from __future__ import annotations

import re

from agents.base import AgentSpec
from models.claim import HIGH_STAKES, Claim, ClaimCategory, Evidence
from models.research import ClaimDraft, PrimaryFindings
from tools.citation_manager import SourceRegistry
from tools.numbers import values_in
from tools.passages import names_in, states_outcome, terms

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
tool or method works. A study that found no effect is a finding. State each finding once, at most 8 in all.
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


def _wording(text: str) -> list[str]:
    words = re.findall(r"[^\W_]+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d)", "", text.lower()))
    return [w for w in words if w not in _PRESENTATION]


def same_claim(a: str, b: str) -> bool:
    """The same words in the same order, apart from articles and "described as".

    Deliberately strict. A repeated claim is harmless, but merging "rose" with "fell" would let
    evidence for one count as support for the other.
    """
    return bool(_wording(a)) and _wording(a) == _wording(b)


def reworded_claim(existing: Claim, text: str, evidence: list[Evidence]) -> bool:
    """Whether a new claim says the same as an existing one, on the same quotes, in slightly other words.

    Strict, like same_claim: the numbers, names, negations and words for the result must all be the same.
    """
    quotes = {(e.source_id, e.quote) for e in existing.evidence}
    if not evidence or not all((e.source_id, e.quote) in quotes for e in evidence):
        return False
    if any(kind(text) != kind(existing.text) for kind in (names_in, _numbers, _negations)):
        return False
    old, new = set(terms(existing.text)), set(terms(text))
    # "Rose" and "fell" differ by one word too.
    return len(old & new) >= 0.75 * len(old | new) and not states_outcome(" ".join(old ^ new))


def _numbers(text: str) -> list[float]:
    return sorted(values_in(text))


def _negations(text: str) -> int:
    return len(re.findall(r"\b(?:no|not|never|none|neither|nor|without|cannot)\b|n't\b", text, re.IGNORECASE))


def shortened_claim(a: Claim, text: str, evidence: list[Evidence]) -> bool | None:
    """Whether two claims rest on the same quotes and one only adds detail to the end of the other.

    None if not; else True if ``text`` is the longer one. The longer is kept, because dropping "in
    mice" would claim more than the source says.
    """
    quotes = {(e.source_id, e.quote) for e in evidence}
    if not quotes or quotes != {(e.source_id, e.quote) for e in a.evidence}:
        return None
    old, new = _wording(a.text), _wording(text)
    shorter = min(len(old), len(new))
    return len(new) > len(old) if shorter and old[:shorter] == new[:shorter] else None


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
        same = next(((c, longer) for c in existing if (longer := shortened_claim(c, text, evidence)) is not None), None)
        if same:
            claim, longer = same
            if longer and not claim.checked:
                claim.text = text
            continue
        same = next((c for c in existing if reworded_claim(c, text, evidence)), None)
        if same:
            # Words that only the new claim has may limit it, such as "in mice".
            if set(terms(text)) > set(terms(same.text)) and not same.checked:
                same.text = text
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
