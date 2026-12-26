"""Agent 4: verifies claims. The model judges; the rules below decide what a status requires."""

from __future__ import annotations

import re

from agents.base import AgentSpec
from models.claim import HIGH_STAKES, Claim, ClaimCategory, Evidence, VerificationStatus
from models.research import ClaimDraft, ComparisonOutput, FactCheckOutput, Verdict
from models.source import ContentStatus
from tools.citation_manager import SourceRegistry
from tools.numbers import amounts_in, matches, values_in
from tools.passages import mentions, subject_of
from tools.source_evaluator import is_published_review

SPEC = AgentSpec(
    key="fact_checker",
    name="Fact-Checking-Agent",
    description="You independently verify factual claims made by other agents.",
    instructions="""
Give a verdict on every claim listed. Read the sources yourself; do not trust the claim's own
wording. Check that the quoted passage supports the whole claim, including its numbers, dates and
scope. Then look in every other source for a passage that supports or contradicts the same
finding, even in different words, and quote each one you find. Passages headed "may bear on C2" were
picked for that claim by a word search: read them first, and judge for yourself whether they support it,
contradict it or neither. Statuses:
- VERIFIED: sources directly support the whole claim
- PARTIALLY_VERIFIED: part is supported, or the support is thin or indirect
- CONTRADICTED: credible evidence conflicts with it
- UNVERIFIED: nothing supplied supports it
- OUTDATED: it was true, but newer evidence supersedes it
Always explain the verdict and quote the evidence for it, with stance "supports" or "contradicts".
Use flags for unsupported statistics and misleading framing.
""",
    output=FactCheckOutput,
)


COMPARER = AgentSpec(
    key="fact_checker",
    name="Fact-Checking-Agent",
    description="You compare passages from different sources to find what they agree on.",
    instructions="""
You get numbered passages, each with its source. Find the findings that help answer the question and
that passages from at least two different sources show, even in different words. For each, write one
statement and list the numbers of the passages that show it.
- Word the statement so that each listed passage on its own supports all of it. When one source says
"3 bits" and another "below 4 bits", state only what both show.
- Leave out a passage that is merely about the same subject, or about another method than the
statement names.
- Do not add numbers or names that are not in the passages. At most 4 statements, the most useful first.
- If no two sources show the same thing, return an empty list. That is a normal result.
""",
    output=ComparisonOutput,
)
MOST_SHARED = 4


def numbered_passages(claims: list[Claim], found: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """(source id, passage) pairs to compare: what the claims quote, then what was found for them."""
    pairs = [(e.source_id, e.quote) for c in claims for e in c.evidence if e.located]
    pairs += [(heading[1:].partition("]")[0], text) for heading, text in found]
    kept: list[tuple[str, str]] = []
    for source, text in pairs:
        if not any(source == s and (text in t or t in text) for s, t in kept):
            kept.append((source, text))
    return kept


def shared_claims(
    output: ComparisonOutput, passages: list[tuple[str, str]], category: ClaimCategory, registry: SourceRegistry
) -> list[ClaimDraft]:
    """Statements that rest on passages from at least two independent sources, as claims still to be checked."""
    drafts = []
    for finding in output.shared[:MOST_SHARED]:
        numbers = {int(n) for p in finding.passages for n in re.findall(r"\d+", p)}
        chosen = [passages[n - 1] for n in sorted(numbers) if 0 < n <= len(passages)]
        evidence, _ = registry.check_evidence(Evidence(source_id=s, quote=t) for s, t in chosen)
        subject = subject_of(finding.statement)
        evidence = [e for e in evidence if mentions(registry.get(e.source_id).content, subject)]
        known = [v for e in evidence for v in values_in(e.quote)]
        invented = [a for a in amounts_in(finding.statement) if not matches(a, known)]
        if invented or len(registry.independent_origins(evidence)) < 2:
            continue
        drafts.append(ClaimDraft(text=finding.statement, category=category, importance="high", evidence=evidence))
    return drafts


def claims_task(claims: list[Claim]) -> str:
    lines = ["Claims to check:"]
    for claim in claims:
        lines.append(f"- {claim.id} ({claim.category}, {claim.importance} importance): {claim.text}")
        lines += [f'    offered evidence [{e.source_id}]: "{e.quote}"' for e in claim.evidence]
        if not claim.evidence:
            lines.append("    offered evidence: none that could be located")
    return "\n".join(lines)


def adjudicate(claim: Claim, verdict: Verdict | None, registry: SourceRegistry) -> Claim:
    """Apply a verdict, lowering any status the located evidence cannot carry.

    A status can only be lowered here, never raised above what the fact-checker gave.
    """
    if verdict is None:
        claim.status = VerificationStatus.UNVERIFIED
        claim.explanation = "The fact-checker returned no verdict on this claim."
        return claim

    evidence, rejected = registry.check_evidence(verdict.evidence)
    # The fact-checker's reading of a passage replaces that of the agent that made the claim.
    read_again = {(e.source_id, e.quote) for e in evidence}
    claim.evidence = [e for e in claim.evidence if (e.source_id, e.quote) not in read_again] + evidence
    claim.checked = True
    claim.flags = list(dict.fromkeys([*claim.flags, *verdict.flags]))
    if rejected:
        claim.flags.append(f"{rejected} quote(s) from the fact-checker were not in the source")

    status = verdict.status
    reasons: list[str] = []
    supports = claim.located_evidence("supports")
    against = claim.located_evidence("contradicts")
    solid = [
        e
        for e in supports
        if registry.get(e.source_id).content_status in (ContentStatus.FULL_TEXT, ContentStatus.ABSTRACT)
    ]
    subject = subject_of(claim.text)
    about = [e for e in solid if mentions(registry.get(e.source_id).content, subject)]
    unrelated = len(about) < len(solid)
    solid = about
    origins = registry.independent_origins(solid)
    primary = any(registry.get(e.source_id).is_primary for e in solid)
    S = VerificationStatus
    # A systematic review already weighs independent studies against each other.
    reviewed = claim.category in (ClaimCategory.SCIENTIFIC, ClaimCategory.HEALTH) and any(
        is_published_review(registry.get(e.source_id)) for e in solid
    )

    if status in (S.VERIFIED, S.PARTIALLY_VERIFIED) and not supports:
        status = S.UNVERIFIED
        reasons.append("no supporting quote could be located in a retrieved source")
    if status == S.VERIFIED and against:
        status = S.PARTIALLY_VERIFIED
        reasons.append("some located evidence contradicts it")
    if status == S.VERIFIED and claim.category in HIGH_STAKES and len(origins) < 2 and not reviewed:
        status = S.PARTIALLY_VERIFIED
        reasons.append(f"{claim.category.replace('_', ' ')} claims need two independent sources whose text was read")
        if unrelated:
            reasons.append(f"a source offered as support never mentions {subject}")
    elif status == S.VERIFIED and not primary and len(origins) < 2 and not reviewed:
        status = S.PARTIALLY_VERIFIED
        reasons.append("it rests on one secondary source or on search excerpts")
    if status == S.CONTRADICTED and not against:
        status = S.UNVERIFIED
        reasons.append("the contradicting evidence could not be located")
    if status == S.OUTDATED and not evidence:
        status = S.UNVERIFIED
        reasons.append("no located evidence shows that it has been superseded")

    if status == S.VERIFIED and len(origins) < 2 and reviewed:
        claim.flags = list(dict.fromkeys([*claim.flags, "Rests on one systematic review"]))
    claim.status = status
    claim.explanation = verdict.explanation.strip() or "No explanation given."
    if reasons:
        claim.explanation += f" Status lowered from {verdict.status}: {'; '.join(reasons)}."
    return claim


def adjudicate_all(claims: list[Claim], output: FactCheckOutput | None, registry: SourceRegistry) -> None:
    """Apply every verdict. A claim checked earlier keeps its status if it gets no new verdict."""
    verdicts = {v.claim_id.strip("[] "): v for v in output.verdicts} if output else {}
    for claim in claims:
        if claim.id in verdicts or not claim.checked:
            adjudicate(claim, verdicts.get(claim.id), registry)
