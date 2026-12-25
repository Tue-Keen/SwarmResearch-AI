"""Research run endpoints."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel

from api.auth import Service
from database.repository import AgentRecord, RunSummary
from models.claim import Claim, VerificationStatus
from models.report import ReportVersion
from models.research import ResearchRequest
from models.source import Source
from services.research_service import Comparison

router = APIRouter(prefix="/research", tags=["research"])


class Started(BaseModel):
    id: str


class ExportFormat(StrEnum):
    MARKDOWN = "md"
    PDF = "pdf"
    JSON = "json"


@router.post("", status_code=202)
def start(request: ResearchRequest, service: Service) -> Started:
    """Start a run. Poll GET /research/{id} for progress."""
    return Started(id=service.start(request))


@router.get("")
def list_runs(
    service: Service,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    search: Annotated[str, Query(max_length=200)] = "",
) -> list[RunSummary]:
    return service.repository.list_runs(limit, offset, search)


@router.get("/compare")
def compare(left: str, right: str, service: Service) -> Comparison:
    return service.compare(left, right)


@router.get("/{run_id}")
def get_run(run_id: str, service: Service) -> RunSummary:
    return service.repository.summary(run_id)


@router.delete("/{run_id}", status_code=204)
def delete_run(run_id: str, service: Service) -> None:
    service.repository.delete(run_id)


@router.post("/{run_id}/cancel", status_code=202)
def cancel(run_id: str, service: Service) -> dict[str, str]:
    if not service.cancel(run_id):
        raise HTTPException(409, "This run has already finished")
    return {"detail": "The run will stop before its next step"}


@router.post("/{run_id}/resume", status_code=202)
def resume(run_id: str, service: Service) -> Started:
    """Continue a failed or cancelled run after its last finished step."""
    service.resume(run_id)
    return Started(id=run_id)


@router.get("/{run_id}/sources")
def sources(run_id: str, service: Service) -> list[Source]:
    return service.repository.load_result(run_id).sources


@router.get("/{run_id}/claims")
def claims(run_id: str, service: Service, status: VerificationStatus | None = None) -> list[Claim]:
    found = service.repository.load_result(run_id).claims
    return [c for c in found if status is None or c.status == status]


@router.get("/{run_id}/agents")
def agent_outputs(run_id: str, service: Service) -> list[AgentRecord]:
    return service.repository.agent_outputs(run_id)


@router.get("/{run_id}/versions")
def versions(run_id: str, service: Service) -> list[ReportVersion]:
    return service.repository.load_result(run_id).versions


@router.get("/{run_id}/report")
def report(
    run_id: str,
    service: Service,
    format: ExportFormat = ExportFormat.MARKDOWN,
    version: Annotated[int | None, Query(ge=1)] = None,
) -> Response:
    """Download the best version, or a chosen one, as Markdown, PDF or JSON."""
    content, media_type = service.export(run_id, format, version)
    name = f"research-{run_id[:8]}.{format}"
    return Response(content, media_type=media_type, headers={"Content-Disposition": f'attachment; filename="{name}"'})
