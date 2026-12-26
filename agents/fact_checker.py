"""Agent 4: verifies claims. The model judges; the rules below decide what a status requires."""

from __future__ import annotations

import re
from collections.abc import Sequence

from agents.base import AgentSpec
from models.claim import HIGH_STAKES, Claim, ClaimCategory, Evidence, VerificationStatus
from models.research import ComparisonOutput, FactCheckOutput, PairOutput, Verdict
from models.source import ContentStatus
from tools.citation_manager import SourceRegistry
from tools.numbers import amounts_in, matches, values_in
from tools.passages import best_passages, mentions, states_outcome, subject_of, terms
from tools.safety import wrap_untrusted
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
Explain each verdict in one sentence of at most 25 words. The offered evidence is already on record, so do
not copy it out again. Under "evidence", give only quotes that are not offered yet, with stance "supports"
or "contradicts", and any offered quote whose recorded stance is wrong, with the right one. For OUTDATED,
always give the newer quote, even if it was offered. CONTRADICTED needs a quote that contradicts the claim.
Use flags only for unsupported statistics and misleading framing.
""",
    output=FactCheckOutput,
    shares_material=True,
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
- Never state one finding twice in different words. One statement is often enough.
- If no two sources show the same thing, return an empty list.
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
) -> list[Claim]:
    """The statements as claims, with the listed passages as evidence. Not yet known to be shared."""
    claims: list[Claim] = []
    for number, finding in enumerate(output.shared[:MOST_SHARED], 1):
        listed = {int(n) for p in finding.passages for n in re.findall(r"\d+", p)}
        chosen = [passages[n - 1] for n in sorted(listed) if 0 < n <= len(passages)]
        evidence, _ = registry.check_evidence(Evidence(source_id=s, quote=t) for s, t in chosen)
        evidence = [e for e in evidence if mentions(registry.get(e.source_id).content, subject_of(finding.statement))]
        if any(_reworded(finding.statement, evidence, c) for c in claims):
            continue
        if evidence and numbers_shown(finding.statement, " ".join(e.quote for e in evidence)):
            text = finding.statement
            claims.append(Claim(id=f"N{number}", text=text, category=category, importance="high", evidence=evidence))
    return claims


def _reworded(statement: str, evidence: list[Evidence], earlier: Claim) -> bool:
    """Whether a statement repeats an earlier one: mostly the same passages, alike words, the same numbers.

    Otherwise one finding in four wordings would count as four verified claims.
    """
    before = {(e.source_id, e.quote) for e in earlier.evidence}
    if sum((e.source_id, e.quote) in before for e in evidence) < 0.75 * len(evidence):
        return False
    if sorted(values_in(statement)) != sorted(values_in(earlier.text)):
        return False
    a, b = set(terms(statement)), set(terms(earlier.text))
    return len(a & b) >= 0.4 * len(a | b)


def outcome_shown(claim: str, passage: str) -> bool:
    """A passage that never says how something turned out cannot confirm a claim that does.

    "We study 3-bit methods" does not show that they lose little accuracy, though small models say so.
    """
    return not states_outcome(claim) or states_outcome(passage)


def numbers_shown(claim: str, passage: str) -> bool:
    """Whether every number in a claim is in the passage.

    Years do not count, because a passage often leaves them to the text around it.
    """
    known = values_in(passage)
    return all(matches(a, known) for a in amounts_in(re.sub(r"\b(?:19|20)\d{2}\b(?![.,]?\d|%)", "", claim)))


PAIR_JUDGE = AgentSpec(
    key="fact_checker",
    name="Fact-Checking-Agent",
    description="You decide whether a passage shows what a claim says.",
    instructions="""
You get numbered pairs of a claim and a passage from a source. Judge every pair by itself and give one
answer for each:
- all: the passage alone shows everything the claim says, even in other words. A passage that says
"3 bits or fewer" shows a claim about 3 bits.
- part: it shows only part of the claim, or something more general or more limited.
- contradicts: it says the opposite about the same thing.
- nothing: it is about something else, even if it uses the same words.
When in doubt between all and part, answer part.
""",
    output=PairOutput,
)
MOST_PAIRS = 16

Pair = tuple[Claim, str, str]


def split_unjudged(shared: list[Claim], claims: list[Claim]) -> tuple[list[Claim], list[Pair]]:
    """Take the comparer at its word for one source only. Its other passages are still to be judged.

    A statement that repeats an existing claim is dropped, and its passages are judged for that claim.
    """
    new, pairs = [], []
    for statement in shared:
        wanted = set(terms(statement.text))
        closest = max(statement.evidence, key=lambda e: len(wanted & set(terms(e.quote)))).source_id
        others = [e for e in statement.evidence if e.source_id != closest]
        statement.evidence = [e for e in statement.evidence if e.source_id == closest]
        same = next((c for c in claims if _reworded(statement.text, statement.evidence, c)), None)
        target = same or statement
        cited = {e.source_id for e in target.evidence}
        pairs += [(target, e.source_id, e.quote) for e in others if e.source_id not in cited]
        if not same:
            new.append(statement)
    return new, pairs


def pairs_to_judge(claims: list[Claim], registry: SourceRegistry, listed: Sequence[Pair] = ()) -> list[Pair]:
    """The passages listed for a claim, then the likeliest passage of up to two other sources for each."""
    likely = [*listed, *best_passages(claims, registry.all(), per_claim=2, per_source=1)]
    unique = {(id(claim), source, text): (claim, source, text) for claim, source, text in likely}
    return [p for p in unique.values() if numbers_shown(p[0].text, p[2]) and outcome_shown(p[0].text, p[2])][
        :MOST_PAIRS
    ]


def pairs_task(pairs: list[Pair]) -> str:
    return wrap_untrusted(
        [(f"Pair {n}. Claim: {claim.text}", f"Passage: {text}") for n, (claim, _, text) in enumerate(pairs, 1)]
    )


def apply_pairs(output: PairOutput, pairs: list[Pair], registry: SourceRegistry) -> None:
    """Add the passages that show a whole claim, or contradict it, to that claim's evidence."""
    stances = {"all": "supports", "contradicts": "contradicts"}
    for number, answer in {a.pair: a.shows for a in output.answers}.items():
        if not 0 < number <= len(pairs) or answer not in stances:
            continue
        claim, source_id, text = pairs[number - 1]
        evidence, _ = registry.check_evidence([Evidence(source_id=source_id, quote=text, stance=stances[answer])])
        claim.evidence += evidence


def claims_task(claims: list[Claim]) -> str:
    lines = ["Claims to check:"]
    for claim in claims:
        lines.append(f"- {claim.id} ({claim.category}, {claim.importance} importance): {claim.text}")
        lines += [f'    offered evidence [{e.source_id}], recorded as {e.stance}: "{e.quote}"' for e in claim.evidence]
        if not claim.evidence:
            lines.append("    offered evidence: none that could be located")
    return "\n".join(lines)


def confirming_evidence(claim: Claim, registry: SourceRegistry) -> tuple[list[Evidence], list[str]]:
    """The supporting quotes that can confirm the whole claim, and why others were left out."""
    readable = (ContentStatus.FULL_TEXT, ContentStatus.ABSTRACT)
    solid = [e for e in claim.located_evidence("supports") if registry.get(e.source_id).content_status in readable]
    subject = subject_of(claim.text)
    about = [e for e in solid if mentions(registry.get(e.source_id).content, subject)]
    # "It fell" does not confirm "it fell by 15%". All of a source's quotes are taken together.
    quoted: dict[str, str] = {}
    for item in about:
        quoted[item.source_id] = f"{quoted.get(item.source_id, '')} {item.quote}"
    exact = [e for e in about if numbers_shown(claim.text, quoted[e.source_id])]
    telling = [e for e in exact if outcome_shown(claim.text, quoted[e.source_id])]
    doubts = []
    if len(about) < len(solid):
        doubts.append(f"a source offered as support never mentions {subject}")
    if len(exact) < len(about):
        doubts.append("a source offered as support does not give the claim's numbers")
    if len(telling) < len(exact):
        doubts.append("a source offered as support only touches the subject and gives no result")
    return telling, doubts


def adjudicate(claim: Claim, verdict: Verdict | None, registry: SourceRegistry) -> Claim:
    """Apply a verdict, lowering any status the located evidence cannot carry.

    A status can only be lowered here, never raised above what the fact-checker gave.
    """
    if verdict is None:
        claim.status = VerificationStatus.UNVERIFIED
        claim.explanation = "The fact-checker returned no verdict on this claim."
        return claim

    before = claim.status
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
    solid, doubts = confirming_evidence(claim, registry)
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
        reasons += doubts
    elif status == S.VERIFIED and not primary and len(origins) < 2 and not reviewed:
        status = S.PARTIALLY_VERIFIED
        reasons.append("it rests on one secondary source or on search excerpts")
    if status == S.CONTRADICTED and not against:
        status = S.UNVERIFIED
        reasons.append("the contradicting evidence could not be located")
    # On a second check the quote that shows it is on record already, and is not asked for again.
    if status == S.OUTDATED and not (evidence or against or before == S.OUTDATED):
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
