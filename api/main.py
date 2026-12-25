"""FastAPI application. Run with: uvicorn api.main:app"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from api.auth import require_token
from api.routes import research, system
from database.repository import RunNotFound
from services.research_service import NotConfigured, NotResumable, ReportNotReady, get_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    if get_service.cache_info().currsize:
        get_service().close()


app = FastAPI(
    title="SwarmResearch AI",
    version="1.0.0",
    description="Multi-agent research and fact-checking, orchestrated with Swarms.",
    lifespan=lifespan,
)
app.include_router(system.public)
app.include_router(system.router, prefix="/api/v1", dependencies=[Depends(require_token)])
app.include_router(research.router, prefix="/api/v1", dependencies=[Depends(require_token)])


def _handler(status: int):
    async def handle(_: Request, error: Exception) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=status)

    return handle


app.add_exception_handler(RunNotFound, _handler(404))
app.add_exception_handler(ReportNotReady, _handler(404))
app.add_exception_handler(NotResumable, _handler(409))
app.add_exception_handler(NotConfigured, _handler(503))
