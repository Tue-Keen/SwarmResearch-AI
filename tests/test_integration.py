"""One real run with real APIs. It costs money, so it runs only when asked for:

pytest -m integration

It reads the same .env file as the application.
"""

from __future__ import annotations

import pytest

from config.settings import Settings
from models.research import Depth, ResearchRequest, RunStatus
from services.research_service import ResearchService
from tools.citation_manager import quote_in_text


@pytest.mark.integration
def test_real_research_run(tmp_path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'integration.db'}", max_revision_loops=0, max_llm_calls_per_run=20
    )
    if problems := settings.problems():
        pytest.skip(" ".join(problems))
    service = ResearchService(settings)
    try:
        run_id = service.run_now(
            ResearchRequest(
                topic="Speed of light",
                question="What is the defined speed of light in a vacuum, and when was it fixed?",
                depth=Depth.QUICK,
                max_sources=6,
                report_length="short",
            )
        )
        run = service.repository.summary(run_id)
        result = service.repository.load_result(run_id)
    finally:
        service.close()
    assert run.status == RunStatus.COMPLETED, run.progress.error
    assert result.final and result.sources
    contents = {s.id: s.content for s in result.sources}
    for claim in result.claims:
        for evidence in claim.evidence:
            assert quote_in_text(evidence.quote, contents[evidence.source_id])
