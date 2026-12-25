"""Health and configuration status."""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from api.auth import Service
from services.research_service import ModelCheck

public = APIRouter(tags=["system"])
router = APIRouter(tags=["system"])


class SystemStatus(BaseModel):
    ready: bool
    problems: list[str]
    notices: list[str]
    model: str
    search_provider: str
    academic_providers: list[str]


@public.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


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
    )


@router.post("/system/check-model")
def check_model(service: Service) -> ModelCheck:
    """Send the model one tiny question. Costs a few tokens."""
    return service.check_model()
