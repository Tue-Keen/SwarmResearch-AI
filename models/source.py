"""Source records and credibility scores."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class SourceType(StrEnum):
    OFFICIAL = "official"
    ACADEMIC = "academic"
    NEWS = "news"
    REFERENCE = "reference"
    OTHER = "other"


class ContentStatus(StrEnum):
    """What was actually retrieved. Reports never claim more than this."""

    FULL_TEXT = "full_text"
    ABSTRACT = "abstract"
    SNIPPET = "snippet"
    NONE = "none"


class SourceScore(BaseModel):
    """0-100 per dimension. A guide to the source, never proof that a claim is true."""

    authority: int = Field(ge=0, le=100)
    relevance: int = Field(ge=0, le=100)
    recency: int = Field(ge=0, le=100)
    evidence_quality: int = Field(ge=0, le=100)
    transparency: int = Field(ge=0, le=100)
    independence: int = Field(ge=0, le=100)
    overall: int = Field(ge=0, le=100)


class Source(BaseModel):
    id: str = ""
    title: str
    url: str
    publisher: str = ""
    author: str | None = None
    published_at: str | None = None
    retrieved_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    source_type: SourceType = SourceType.OTHER
    is_primary: bool = False
    content: str = ""
    content_status: ContentStatus = ContentStatus.NONE
    retrieval_error: str | None = None
    doi: str | None = None
    full_text_url: str | None = None
    citation_count: int | None = None
    found_by: str = ""
    for_verification: bool = False
    score: SourceScore | None = None
    credibility_notes: list[str] = Field(default_factory=list)
    injection_flags: list[str] = Field(default_factory=list)
