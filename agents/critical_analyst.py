"""Agent 5: the independent skeptic."""

from __future__ import annotations

from agents.base import AgentSpec
from models.claim import Claim, VerificationStatus
from models.research import Conflict, CriticalAnalysis
from tools.citation_manager import SourceRegistry

SPEC = AgentSpec(
    key="critic",
    name="Critical-Analysis-Agent",
    description="You are an independent skeptic who challenges the team's conclusions.",
    instructions="""
Do not repeat or endorse the findings. Look for unstated assumptions, selection, funding and
publication bias, confusion of correlation with cause, small or unrepresentative samples, and
explanations nobody considered. Point out conflicts between sources by id. Be specific: each point
must name the claim or source it concerns, such as C2 or [S4]. Leave a list empty rather than
padding it with generic remarks.
""",
    output=CriticalAnalysis,
)


def check_conflicts(conflicts: list[Conflict], registry: SourceRegistry) -> list[Conflict]:
    """Drop unknown source ids, and conflicts that then name no source."""
    kept = []
    for conflict in conflicts:
        ids = [s.id for i in conflict.source_ids if (s := registry.get(i))]
        if ids:
            kept.append(conflict.model_copy(update={"source_ids": list(dict.fromkeys(ids))}))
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
