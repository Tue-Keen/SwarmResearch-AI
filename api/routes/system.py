"""Health and configuration status."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Response
from pydantic import BaseModel

from api.auth import Service
from config.metrics import METRICS
from models.research import RunStatus
from services.research_service import ModelCheck

log = logging.getLogger("tueswarm.api")
public = APIRouter(tags=["system"])
router = APIRouter(tags=["system"])


class SystemStatus(BaseModel):
    ready: bool
    problems: list[str]
    notices: list[str]
    model: str
    search_provider: str
    academic_providers: list[str]
    runs_active: int
    runs_waiting: int
    places: int


@public.get("/health")
def health() -> dict[str, str]:
    """The process answers. For checks by Docker or a load balancer."""
    return {"status": "ok"}


@public.get("/health/ready", responses={503: {"description": "The database cannot be read"}})
def ready(service: Service, response: Response) -> dict[str, str]:
    """The database can be read too. Says nothing about why it cannot; the log does."""
    try:
        service.repository.count(RunStatus.RUNNING)
    except Exception:
        log.exception("The database could not be read")
        response.status_code = 503
        return {"status": "unavailable"}
    return {"status": "ok"}


@router.get("/metrics")
def metrics() -> Response:
    """This process's counters since it started, in Prometheus' text format."""
    return Response(METRICS.render(), media_type="text/plain; version=0.0.4")


@router.get("/system")
def system_status(service: Service) -> SystemStatus:
    settings = service.settings
    problems = settings.problems()
    return SystemStatus(
        ready=not problems,
        problems=problems,
        notices=settings.notices(),
        model=settings.openai_model,
        search_provider=settings.search_provider if settings.web_search_ready else "none",
        academic_providers=settings.academic_provider_list,
        runs_active=service.repository.count(RunStatus.RUNNING),
        runs_waiting=service.repository.count(RunStatus.QUEUED),
        places=settings.max_concurrent_runs,
    )


@router.post("/system/check-model")
def check_model(service: Service) -> ModelCheck:
    """Send the model one tiny question. Costs a few tokens."""
    return service.check_model()
