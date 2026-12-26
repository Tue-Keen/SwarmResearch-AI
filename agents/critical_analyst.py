"""Agent 5: the independent skeptic."""

from __future__ import annotations

from agents.base import AgentSpec
from agents.report_writer import unknown_numbers
from models.claim import Claim, VerificationStatus
from models.research import Conflict, CriticalAnalysis
from tools.citation_manager import SourceRegistry, remove_unknown_citations

SPEC = AgentSpec(
    key="critic",
    name="Critical-Analysis-Agent",
    description="You are an independent skeptic who challenges the team's conclusions.",
    instructions="""
Do not repeat or endorse the findings. Look for unstated assumptions, selection, funding and
publication bias, confusion of correlation with cause, small or unrepresentative samples, and
explanations nobody considered. Point out conflicts between sources by id. Be specific: each point
must name the claim or source it concerns, such as C2 or [S4]. Give at most 2 points in each list, the
most serious first, each in one short sentence. Leave a list empty rather than padding it.
""",
    output=CriticalAnalysis,
    shares_material=True,
)


def check_conflicts(conflicts: list[Conflict], registry: SourceRegistry, known: list[float]) -> list[Conflict]:
    """Keep conflicts that name a retrieved source and state no number that is in none."""
    kept = []
    for conflict in conflicts:
        ids = [s.id for i in conflict.source_ids if (s := registry.get(i))]
        text, _ = remove_unknown_citations(conflict.description, set(ids))
        if ids and not unknown_numbers(text, known):
            kept.append(conflict.model_copy(update={"description": text, "source_ids": list(dict.fromkeys(ids))}))
    return kept


def claim_conflicts(claims: list[Claim]) -> list[Conflict]:
    """Claims with located evidence on both sides, or found to be contradicted."""
    found = []
    for claim in claims:
        against = claim.located_evidence("contradicts")
        supports = claim.located_evidence("supports")
        if against and (supports or claim.status == VerificationStatus.CONTRADICTED):
            ids = list(dict.fromkeys(e.source_id for e in [*supports, *against]))
            found.append(
                Conflict(
                    description=f'{claim.id}, "{claim.text}", is disputed. {claim.explanation}',
                    source_ids=ids,
                )
            )
    return found
