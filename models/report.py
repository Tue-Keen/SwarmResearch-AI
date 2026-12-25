"""Report drafts, the automatic audit, quality reviews and finished versions."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from models.claim import Claim
from models.research import (
    AcademicFindings,
    AgentOutput,
    CalculationResult,
    Conflict,
    CriticalAnalysis,
    DataPoint,
    ResearchPlan,
    ResearchRequest,
)
from models.source import Source


class EpistemicLabel(StrEnum):
    VERIFIED_FACT = "verified_fact"
    INTERPRETATION = "interpretation"
    UNCERTAIN = "uncertain"
    UNSUPPORTED = "unsupported"


class KeyFinding(AgentOutput):
    statement: str = Field(description="The finding, with [S#] citations")
    label: EpistemicLabel = EpistemicLabel.UNCERTAIN
    claim_ids: list[str] = Field(default_factory=list)


class ReportDraft(AgentOutput):
    """The prose the writer supplies. Tables and references are generated from stored data."""

    title: str
    executive_summary: str
    key_findings: list[KeyFinding] = Field(min_length=1)
    supporting_evidence: str
    statistical_analysis: str = ""
    conflicting_evidence: str = ""
    critical_analysis: str
    limitations: str
    conclusions: str


class AuditResult(BaseModel):
    """Checks made by code on a draft, before the reviewer sees it."""

    unknown_citations: list[str] = Field(default_factory=list)
    uncited_findings: list[str] = Field(default_factory=list)
    unsupported_numbers: list[str] = Field(default_factory=list)
    relabelled_findings: list[str] = Field(default_factory=list)
    nothing_verified: bool = False
    score_cap: int = 100

    @property
    def clean(self) -> bool:
        return not (self.unknown_citations or self.uncited_findings or self.unsupported_numbers)


class QualityScores(AgentOutput):
    factual_accuracy: int = Field(ge=0, le=100)
    citation_validity: int = Field(ge=0, le=100)
    source_credibility: int = Field(ge=0, le=100)
    completeness: int = Field(ge=0, le=100)
    logical_consistency: int = Field(ge=0, le=100)
    supported_conclusions: int = Field(ge=0, le=100)
    handling_of_contradictions: int = Field(ge=0, le=100)
    clarity: int = Field(ge=0, le=100)


class ReviewIssue(AgentOutput):
    severity: Literal["critical", "major", "minor"] = "minor"
    responsible: Literal["primary", "academic", "data", "fact_checker", "writer"] = "writer"
    description: str
    suggested_fix: str = ""
    search_queries: list[str] = Field(default_factory=list, description="Only when new evidence is needed")


class QualityReview(AgentOutput):
    scores: QualityScores
    overall_score: int = Field(ge=0, le=100)
    issues: list[ReviewIssue] = Field(default_factory=list)
    summary: str = ""


class ReportVersion(BaseModel):
    version: int
    draft: ReportDraft
    audit: AuditResult
    review: QualityReview | None = None
    quality_score: int | None = None
    approved: bool = False
    markdown: str = ""


class ResearchResult(BaseModel):
    """Everything a run has established so far."""

    request: ResearchRequest
    plan: ResearchPlan | None = None
    sources: list[Source] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    academic: AcademicFindings = Field(default_factory=AcademicFindings)
    data_points: list[DataPoint] = Field(default_factory=list)
    calculations: list[CalculationResult] = Field(default_factory=list)
    trends: list[str] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)
    critique: CriticalAnalysis = Field(default_factory=CriticalAnalysis)
    open_questions: list[str] = Field(default_factory=list)
    versions: list[ReportVersion] = Field(default_factory=list)
    queries: list[str] = Field(default_factory=list)
    # Finished steps, so that an interrupted run can continue after them.
    completed: list[str] = Field(default_factory=list)

    @property
    def final(self) -> ReportVersion | None:
        """The best version: approved first, then the highest score, then the latest."""
        if not self.versions:
            return None
        return max(self.versions, key=lambda v: (v.approved, v.quality_score or 0, v.version))
