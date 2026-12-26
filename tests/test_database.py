"""Persistence, isolation, versions, deletion and comparison."""

from __future__ import annotations

import pytest
from sqlalchemy import func, select

from database.connection import AgentOutputRow, ClaimRow, ReportRow, RunRow, SourceRow, connect
from database.repository import Repository, RunNotFound
from models.research import RunStatus
from tests import fakes


def test_everything_survives_a_restart(make_service, request_, make_settings):
    service = make_service()
    run_id = service.run_now(request_)
    before = service.repository.load_result(run_id)
    reopened = Repository(connect(make_settings().database_url))
    assert reopened.load_result(run_id) == before
    assert before.final.markdown and before.plan and before.conflicts
    outputs = reopened.agent_outputs(run_id)
    assert len(outputs) == 10 and outputs[0].agent == "Lead-Research-Coordinator"


def test_every_report_version_is_kept(make_service, request_, model):
    model.replies["Final Quality Reviewer"] = lambda p, n: fakes.scores(50 + n)
    service = make_service(max_revision_loops=1)
    run_id = service.run_now(request_)
    assert [v.version for v in service.repository.load_result(run_id).versions] == [1, 2]
    assert service.report(run_id, 1).quality_score == 51
    assert service.report(run_id).version == 2


def test_delete_removes_one_run_and_all_its_data(make_service, request_):
    service = make_service()
    keep, remove = service.run_now(request_), service.run_now(request_)
    service.repository.delete(remove)
    with pytest.raises(RunNotFound):
        service.repository.load_result(remove)
    with pytest.raises(RunNotFound):
        service.repository.delete(remove)
    with service.repository._sessions() as db:
        for table in (SourceRow, ClaimRow, AgentOutputRow, ReportRow):
            assert db.scalar(select(func.count()).where(table.run_id == remove)) == 0
            assert db.scalar(select(func.count()).where(table.run_id == keep)) > 0


def test_runs_left_by_a_crash_are_marked_failed(make_service, request_):
    repository = make_service().repository
    dead, alive = repository.create(request_), repository.create(request_)
    with repository._sessions.begin() as db:
        row = db.get(RunRow, dead)
        row.heartbeat_at = row.heartbeat_at.replace(year=2020)
    assert repository.fail_abandoned() == 1
    assert repository.summary(dead).status == RunStatus.FAILED
    assert "stopped while" in repository.summary(dead).progress.error
    assert repository.summary(alive).status == RunStatus.QUEUED


def test_compare(make_service, request_, model, web):
    service = make_service()
    left = service.run_now(request_)
    web.hits = web.hits[:2]
    model.replies["Fact Checking Agent"] = lambda p, n: {"verdicts": []}
    right = service.run_now(request_)
    result = service.compare(left, right)
    assert len(result.shared_sources) == 3
    assert len(result.left_only_sources) == 2 and not result.right_only_sources
    change = next(c for c in result.shared_claims if c.text.startswith("42%"))
    assert (change.left_status, change.right_status) == ("VERIFIED", "UNVERIFIED")
