"""Research requests, run state, and the structured output each agent must return."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator

from models.claim import ClaimCategory, Evidence, VerificationStatus
from models.source import SourceType


class Depth(StrEnum):
    QUICK = "quick"
    STANDARD = "standard"
    DEEP = "deep"


class DepthProfile(BaseModel):
    max_subtasks: int
    queries_per_subtask: int
    results_per_query: int
    gap_rounds: int
    verification_queries: int


DEPTH_PROFILES = {
    Depth.QUICK: DepthProfile(
        max_subtasks=3, queries_per_subtask=1, results_per_query=4, gap_rounds=0, verification_queries=2
    ),
    Depth.STANDARD: DepthProfile(
        max_subtasks=5, queries_per_subtask=2, results_per_query=5, gap_rounds=1, verification_queries=4
    ),
    Depth.DEEP: DepthProfile(
        max_subtasks=8, queries_per_subtask=3, results_per_query=6, gap_rounds=2, verification_queries=8
    ),
}


class ResearchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    topic: str = Field(min_length=3, max_length=200)
    question: str = Field(min_length=10, max_length=2000)
    depth: Depth = Depth.STANDARD
    preferred_source_types: list[SourceType] = Field(default_factory=list, max_length=5)
    max_sources: int = Field(12, ge=1, le=100)
    report_length: Literal["short", "medium", "long"] = "medium"


class RunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def finished(self) -> bool:
        return self in (RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED)


class Stage(StrEnum):
    QUEUED = "queued"
    PLANNING = "planning"
    GATHERING = "gathering"
    RESEARCHING = "researching"
    COORDINATOR_REVIEW = "coordinator_review"
    VERIFYING = "verifying"
    WRITING_AND_REVIEW = "writing_and_review"
    REVISING = "revising"
    DONE = "done"


class AgentState(StrEnum):
    IDLE = "idle"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class AgentUse(BaseModel):
    """What one agent's model calls took. Tokens stay None until the model server reports them."""

    calls: int = 0
    seconds: float = 0
    input_tokens: int | None = None
    output_tokens: int | None = None


class RunProgress(BaseModel):
    """Live state. Every field is written by the workflow as things happen."""

    status: RunStatus = RunStatus.QUEUED
    stage: Stage = Stage.QUEUED
    agents: dict[str, AgentState] = Field(default_factory=dict)
    sources_found: int = 0
    claims_total: int = 0
    claims_checked: int = 0
    claims_verified: int = 0
    revision: int = 0
    started_at: datetime | None = None
    stage_started_at: datetime | None = None
    # Finished stages only. Both are empty for runs from before these times were recorded.
    stage_seconds: dict[Stage, float] = Field(default_factory=dict)
    agent_use: dict[str, AgentUse] = Field(default_factory=dict)
    llm_calls: int = 0
    tokens_used: int = 0
    cost_usd: float = 0
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


# --- Agent output schemas -------------------------------------------------------------------


class AgentOutput(BaseModel):
    """Base for model replies: unknown keys are ignored, nulls fall back to defaults."""

    model_config = ConfigDict(extra="ignore")

    @field_validator("*", mode="before")
    @classmethod
    def _null_to_default(cls, value, info):
        if value is None:
            field = cls.model_fields[info.field_name]
            if not field.is_required():
                return field.get_default(call_default_factory=True)
        return value


ResearchAgentKey = Literal["primary", "academic", "data"]


class Subtask(AgentOutput):
    agent: ResearchAgentKey = "primary"
    question: str
    search_queries: list[str] = Field(default_factory=list)


def _known_category(value):
    """A label the model made up means only that no special category was chosen."""
    return value if value in set(ClaimCategory) else ClaimCategory.GENERAL


Category = Annotated[ClaimCategory, BeforeValidator(_known_category)]


class ResearchPlan(AgentOutput):
    interpretation: str
    category: Category = ClaimCategory.GENERAL
    complexity: Literal["simple", "moderate", "complex"] = "moderate"
    research_areas: list[str] = Field(default_factory=list)
    subtasks: list[Subtask] = Field(min_length=1)


class CoordinatorReview(AgentOutput):
    sufficient: bool = Field(description="True only if the findings can answer the question")
    concerns: list[str] = Field(default_factory=list, description="Doubts about agents' conclusions")
    missing_information: list[str] = Field(default_factory=list)
    follow_up_subtasks: list[Subtask] = Field(default_factory=list)


class ClaimDraft(AgentOutput):
    text: str = Field(description="One checkable factual statement")
    category: Category = ClaimCategory.GENERAL
    importance: Literal["high", "medium", "low"] = "medium"
    evidence: list[Evidence] = Field(default_factory=list)


def _source_id(value: object) -> object:
    """Small models sometimes give the whole source instead of its id."""
    return value.get("source_id") or value.get("id") or "" if isinstance(value, dict) else value


class PrimaryFindings(AgentOutput):
    claims: list[ClaimDraft] = Field(default_factory=list)
    outdated_sources: list[Annotated[str, BeforeValidator(_source_id)]] = Field(
        default_factory=list, description="Ids of sources that newer ones replace"
    )
    unanswered: list[str] = Field(default_factory=list)


class PaperAssessment(AgentOutput):
    source_id: str
    methodology: str = "Not stated in the retrieved text"
    sample_size: str = "Not stated in the retrieved text"
    limitations: list[str] = Field(default_factory=list)
    maturity: Literal["established", "preliminary", "unclear"] = "unclear"


class AcademicFindings(AgentOutput):
    claims: list[ClaimDraft] = Field(default_factory=list)
    papers: list[PaperAssessment] = Field(default_factory=list)
    disagreements: list[str] = Field(default_factory=list)


class DataPoint(AgentOutput):
    id: str = Field(description="D1, D2, ...")
    metric: str
    entity: str = ""
    period: str = ""
    value: Annotated[float, BeforeValidator(lambda v: v.replace(",", "").strip(" %$") if isinstance(v, str) else v)]
    unit: str = ""
    source_id: str
    quote: str = Field(description="Exact words from the source that contain the number")


class Calculation(AgentOutput):
    label: str
    operation: Literal["difference", "percent_change", "ratio", "sum", "mean"]
    inputs: list[str] = Field(description="Data point ids; for a change, earlier value first")


class CalculationResult(BaseModel):
    label: str
    operation: str
    inputs: list[str]
    result: float
    unit: str


class DataFindings(AgentOutput):
    data_points: list[DataPoint] = Field(default_factory=list)
    calculations: list[Calculation] = Field(default_factory=list)
    trends: list[str] = Field(default_factory=list, description="Each must cite [S#]")


class Verdict(AgentOutput):
    claim_id: str
    status: VerificationStatus
    explanation: str
    evidence: list[Evidence] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)


class SharedFinding(AgentOutput):
    statement: str = Field(description="One finding, worded so that every listed passage supports all of it")
    passages: list[str] = Field(default_factory=list, description='Numbers of the passages, such as "P2"')


class ComparisonOutput(AgentOutput):
    shared: list[SharedFinding] = Field(default_factory=list)


class PairAnswer(AgentOutput):
    pair: int
    shows: Literal["all", "part", "contradicts", "nothing"]


class PairOutput(AgentOutput):
    answers: list[PairAnswer] = Field(default_factory=list)


class FactCheckOutput(AgentOutput):
    verdicts: list[Verdict] = Field(default_factory=list)


class Conflict(AgentOutput):
    description: str
    source_ids: list[str] = Field(default_factory=list)


class CriticalAnalysis(AgentOutput):
    assumptions: list[str] = Field(default_factory=list)
    potential_biases: list[str] = Field(default_factory=list)
    alternative_explanations: list[str] = Field(default_factory=list)
    weak_arguments: list[str] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    further_research: list[str] = Field(default_factory=list)
