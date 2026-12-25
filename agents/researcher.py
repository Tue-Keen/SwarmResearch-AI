"""Agent 2: finds and extracts evidence. Also turns agents' claim drafts into checked claims."""

from __future__ import annotations

import re

from agents.base import AgentSpec
from models.claim import HIGH_STAKES, Claim, ClaimCategory
from models.research import ClaimDraft, PrimaryFindings
from tools.citation_manager import SourceRegistry

SPEC = AgentSpec(
    key="primary",
    name="Primary-Research-Agent",
    description="You extract factual evidence from reputable online sources.",
    instructions="""
Work on the subtasks marked [primary]. State each finding as a single checkable claim with exact
supporting quotes, preferring original and official sources. When sources disagree, report both
sides as separate claims. Summarise the useful sources briefly, and mark a source outdated if
newer information in the pack replaces it.
""",
    output=PrimaryFindings,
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


def _signature(text: str) -> tuple[frozenset[str], frozenset[str], bool]:
    words = frozenset(re.findall(r"[^\W\d_]{3,}", text.lower()))
    negated = bool(re.search(r"\b(not|no|never|without|fails?|lacks?)\b|n't\b", text.lower()))
    return words, frozenset(re.findall(r"\d+(?:\.\d+)?", text.replace(",", ""))), negated


def same_claim(a: str, b: str) -> bool:
    """Near-identical wording with the same numbers and the same polarity."""
    words_a, numbers_a, negated_a = _signature(a)
    words_b, numbers_b, negated_b = _signature(b)
    if numbers_a != numbers_b or negated_a != negated_b or not (words_a | words_b):
        return False
    return len(words_a & words_b) / len(words_a | words_b) >= 0.8


def merge_claims(
    existing: list[Claim], drafts: list[ClaimDraft], found_by: str, registry: SourceRegistry, limit: int
) -> tuple[list[Claim], int]:
    """Add drafts to the claim list, keeping only quotes that are really in their source.

    Returns the new claims and how many quotes were rejected.
    """
    added: list[Claim] = []
    rejected = 0
    for draft in drafts:
        text = draft.text.strip()
        if not text:
            continue
        evidence, bad = registry.check_evidence(draft.evidence)
        rejected += bad
        match = next((c for c in existing if same_claim(c.text, text)), None)
        if match:
            seen = {(e.source_id, e.quote) for e in match.evidence}
            match.evidence += [e for e in evidence if (e.source_id, e.quote) not in seen]
            continue
        if len(existing) >= limit:
            continue
        claim = Claim(
            id=f"C{len(existing) + 1}",
            text=text,
            category=classify_claim(text, draft.category),
            importance=draft.importance,
            evidence=evidence,
            found_by=found_by,
        )
        existing.append(claim)
        added.append(claim)
    return added, rejected
