"""Optional bearer-token protection, on when API_AUTH_TOKEN is set."""

from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from services.research_service import ResearchService, get_service

Service = Annotated[ResearchService, Depends(get_service)]
_bearer = HTTPBearer(auto_error=False, description="The value of API_AUTH_TOKEN, if one is set")


def require_token(service: Service, given: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)]) -> None:
    expected = service.settings.api_auth_token.get_secret_value()
    if not expected:
        return
    if given is None or not secrets.compare_digest(given.credentials.encode(), expected.encode()):
        raise HTTPException(401, "Invalid or missing token", headers={"WWW-Authenticate": "Bearer"})
