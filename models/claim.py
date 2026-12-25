"""Claims, evidence and verification results."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class VerificationStatus(StrEnum):
    VERIFIED = "VERIFIED"
    PARTIALLY_VERIFIED = "PARTIALLY_VERIFIED"
    CONTRADICTED = "CONTRADICTED"
    UNVERIFIED = "UNVERIFIED"
    OUTDATED = "OUTDATED"


class ClaimCategory(StrEnum):
    GENERAL = "general"
    HEALTH = "health"
    FINANCIAL = "financial"
    SCIENTIFIC = "scientific"
    POLITICAL_STATISTICS = "political_statistics"
    LEGAL = "legal"
    BREAKING_NEWS = "breaking_news"


HIGH_STAKES = frozenset(ClaimCategory) - {ClaimCategory.GENERAL}


class Evidence(BaseModel):
    """A passage quoted from a source. ``located`` is set by code, never by a model."""

    source_id: str
    quote: str = Field(description="Exact words copied from the source, at least a full clause")
    stance: Literal["supports", "contradicts"] = "supports"
    located: bool = False


class Claim(BaseModel):
    id: str = ""
    text: str
    category: ClaimCategory = ClaimCategory.GENERAL
    importance: Literal["high", "medium", "low"] = "medium"
    evidence: list[Evidence] = Field(default_factory=list)
    found_by: str = ""
    status: VerificationStatus = VerificationStatus.UNVERIFIED
    explanation: str = "Not yet checked."
    flags: list[str] = Field(default_factory=list)

    def located_evidence(self, stance: str = "supports") -> list[Evidence]:
        return [e for e in self.evidence if e.located and e.stance == stance]
