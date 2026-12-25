from __future__ import annotations

import os

import httpx
import pytest

# Set before Swarms is imported, so a developer's own environment cannot affect the tests.
os.environ["SWARMS_TELEMETRY_ON"] = "false"
os.environ["SWARMS_GLOBAL_LOGGER_ON"] = "false"

from swarms.utils import litellm_wrapper

from config.settings import Settings
from database.connection import connect
from database.repository import Repository
from models.research import ResearchRequest
from models.source import ContentStatus, Source, SourceType
from services.research_service import ResearchService, default_collector_factory
from tests.fakes import FakeModel, FakeWeb
from tools.citation_manager import SourceRegistry
from tools.http_client import HttpClient


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path, request):
    if request.node.get_closest_marker("integration"):
        return
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path / "workspace"))


@pytest.fixture
def make_settings(tmp_path):
    def build(**changes) -> Settings:
        values = {
            "openai_api_key": "sk-test-not-a-real-key",
            "openai_model": "test-model",
            "search_api_key": "tvly-test-not-a-real-key",
            "academic_providers": "openalex",
            "database_url": f"sqlite:///{tmp_path / 'test.db'}",
        }
        return Settings(_env_file=None, **(values | changes))

    return build


@pytest.fixture
def web() -> FakeWeb:
    return FakeWeb()


@pytest.fixture
def model(monkeypatch) -> FakeModel:
    fake = FakeModel()
    monkeypatch.setattr(litellm_wrapper, "completion", fake.completion)
    monkeypatch.setattr(litellm_wrapper, "acompletion", fake.acompletion)
    return fake


@pytest.fixture
def make_http(web):
    def build(transport=None, **options) -> HttpClient:
        return HttpClient(
            transport=httpx.MockTransport(transport or web),
            resolver=options.pop("resolver", lambda host: ["93.184.216.34"]),
            sleep=options.pop("sleep", lambda seconds: None),
            **options,
        )

    return build


@pytest.fixture
def make_service(make_settings, make_http, model):
    services = []

    def build(**changes) -> ResearchService:
        settings = make_settings(**changes)
        service = ResearchService(
            settings,
            Repository(connect(settings.database_url)),
            collector_factory=default_collector_factory(settings, make_http()),
        )
        services.append(service)
        return service

    yield build
    for service in services:
        service.close()


@pytest.fixture
def request_() -> ResearchRequest:
    return ResearchRequest(topic="Norland cycling", question="How many commuters in Norland cycle to work?")


def make_source(url: str = "https://stats.norland.gov/a", content: str = "", **fields) -> Source:
    fields.setdefault("title", f"Title of {url}")
    fields.setdefault("content_status", ContentStatus.FULL_TEXT)
    fields.setdefault("source_type", SourceType.OTHER)
    return Source(url=url, content=content, **fields)


@pytest.fixture
def registry() -> SourceRegistry:
    return SourceRegistry(limit=20)
