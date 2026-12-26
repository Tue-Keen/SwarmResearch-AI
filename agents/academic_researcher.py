"""Agent 3: assesses academic evidence."""

from __future__ import annotations

from agents.base import AgentSpec
from models.research import AcademicFindings, PaperAssessment
from tools.citation_manager import SourceRegistry

SPEC = AgentSpec(
    key="academic",
    name="Academic-Research-Agent",
    description="You assess scientific and academic evidence.",
    instructions="""
Work on the subtasks marked [academic] and on sources of type academic. For each relevant paper,
give its methodology, sample size and limitations only when the supplied text states them;
usually only an abstract is available, so "Not stated in the retrieved text" is often right.
Call a finding established only when several independent studies or a systematic review support
it. Report claims with exact quotes; when papers agree, state the claim once and quote each paper.
Make at most 6 claims, and give methods and limitations in a few words.
Leave out how a tool or model works unless the question asks. Describe where papers disagree, citing ids like [S2].
""",
    output=AcademicFindings,
    shares_material=True,
)


def check_papers(papers: list[PaperAssessment], registry: SourceRegistry) -> list[PaperAssessment]:
    """Keep assessments of papers that were actually retrieved with some text."""
    kept = {}
    for paper in papers:
        source = registry.get(paper.source_id)
        if source and source.content and source.source_type == "academic":
            kept[source.id] = paper.model_copy(update={"source_id": source.id})
    return list(kept.values())
