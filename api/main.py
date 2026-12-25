"""FastAPI application. Run with: uvicorn api.main:app"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.auth import require_token
from api.protection import Protection
from api.routes import research, system
from config.settings import Settings, get_settings
from database.repository import RunNotFound
from services.research_service import NotConfigured, NotResumable, QueueFull, ReportNotReady, get_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    if get_service.cache_info().currsize:
        get_service().close()


def _handler(status: int, **headers: str):
    async def handle(_: Request, error: Exception) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=status, headers=headers)

    return handle


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(
        title="tueswarm",
        version="1.0.0",
        description="Multi-agent research and fact-checking, orchestrated with Swarms.",
        lifespan=lifespan,
    )
    app.include_router(system.public)
    app.include_router(system.router, prefix="/api/v1", dependencies=[Depends(require_token)])
    app.include_router(research.router, prefix="/api/v1", dependencies=[Depends(require_token)])
    app.add_exception_handler(RunNotFound, _handler(404))
    app.add_exception_handler(ReportNotReady, _handler(404))
    app.add_exception_handler(NotResumable, _handler(409))
    app.add_exception_handler(QueueFull, _handler(429, **{"Retry-After": "60"}))
    app.add_exception_handler(NotConfigured, _handler(503))
    app.add_middleware(Protection, settings=settings)
    if origins := [o.strip() for o in settings.api_cors_origins.split(",") if o.strip()]:
        # Added last, so it runs first and refusals carry its headers too.
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Authorization", "Content-Type"],
        )
    return app


app = create_app()
