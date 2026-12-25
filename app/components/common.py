"""Labels and formatting shared by the dashboard."""

from __future__ import annotations

from datetime import UTC, datetime

from database.repository import RunSummary
from models.claim import VerificationStatus
from models.research import AgentState, RunStatus, Stage

STATUS_TEXT = {
    RunStatus.QUEUED: "Queued",
    RunStatus.RUNNING: "Running",
    RunStatus.COMPLETED: "Completed",
    RunStatus.FAILED: "Failed",
    RunStatus.CANCELLED: "Cancelled",
}
STAGE_TEXT = {
    Stage.QUEUED: "Waiting to start",
    Stage.PLANNING: "Planning the research",
    Stage.GATHERING: "Searching and reading sources",
    Stage.RESEARCHING: "Research agents are extracting evidence",
    Stage.COORDINATOR_REVIEW: "The coordinator is checking for gaps",
    Stage.VERIFYING: "Fact-checking and critical analysis",
    Stage.WRITING_AND_REVIEW: "Writing and reviewing the report",
    Stage.REVISING: "Revising the report",
    Stage.DONE: "Done",
}
AGENT_TEXT = {
    AgentState.IDLE: "Not started",
    AgentState.RUNNING: ":blue[:material/progress_activity: Working]",
    AgentState.DONE: ":green[:material/check: Last step finished]",
    AgentState.FAILED: ":red[:material/error: Last step failed]",
}
CLAIM_COLOUR = {
    VerificationStatus.VERIFIED: "green",
    VerificationStatus.PARTIALLY_VERIFIED: "orange",
    VerificationStatus.CONTRADICTED: "red",
    VerificationStatus.UNVERIFIED: "gray",
    VerificationStatus.OUTDATED: "violet",
}


def status_badge(status: VerificationStatus) -> str:
    return f":{CLAIM_COLOUR[status]}-badge[{status.replace('_', ' ').capitalize()}]"


def when(value: datetime) -> str:
    """Stored times are UTC; show them in this computer's time zone."""
    return value.replace(tzinfo=UTC).astimezone().strftime("%d %b %Y, %H:%M")


def status_text(run: RunSummary) -> str:
    return "Cancelling" if run.cancelling else STATUS_TEXT[run.status]


def duration_since(moment: datetime | None) -> str:
    if moment is None:
        return "0 s"
    seconds = max(0, int((datetime.now(UTC) - moment).total_seconds()))
    if seconds < 60:
        return f"{seconds} s"
    hours, minutes = divmod(seconds // 60, 60)
    return f"{hours} h {minutes} min" if hours else f"{minutes} min"
