"""Saving and loading research runs. Every query is scoped to one run id."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta

from pydantic import BaseModel
from sqlalchemy import delete, exists, func, or_, select, update
from sqlalchemy.orm import Session, sessionmaker

from database.connection import AgentOutputRow, ClaimRow, ReportRow, RunRow, SourceRow, now
from models.claim import Claim
from models.report import ReportVersion, ResearchResult
from models.research import ResearchRequest, RunProgress, RunStatus
from models.source import Source

_UNFINISHED = (RunStatus.QUEUED, RunStatus.RUNNING)
_SEPARATE = {"request", "sources", "claims", "versions"}


class RunNotFound(LookupError):
    def __init__(self, run_id: str):
        super().__init__(f"No research run has the id {run_id}")


class RunSummary(BaseModel):
    id: str
    topic: str
    question: str
    depth: str
    status: RunStatus
    created_at: datetime
    finished_at: datetime | None
    quality_score: int | None
    approved: bool
    cancelling: bool
    # How many runs were waiting before this one. Only set while it waits.
    runs_ahead: int | None = None
    progress: RunProgress


class AgentRecord(BaseModel):
    agent: str
    stage: str
    created_at: datetime
    output: str


class Repository:
    def __init__(self, sessions: sessionmaker):
        self._sessions = sessions

    # --- Runs --------------------------------------------------------------------------------

    def create(self, request: ResearchRequest) -> str:
        run_id = uuid.uuid4().hex
        with self._sessions.begin() as db:
            db.add(
                RunRow(
                    id=run_id,
                    topic=request.topic,
                    status=RunStatus.QUEUED,
                    request=request.model_dump(mode="json"),
                    progress=RunProgress().model_dump(mode="json"),
                    findings={},
                )
            )
        return run_id

    def summary(self, run_id: str) -> RunSummary:
        with self._sessions() as db:
            row = self._run(db, run_id)
            summary = _summary(row)
            if row.status == RunStatus.QUEUED:
                earlier = select(func.count()).where(
                    RunRow.status == RunStatus.QUEUED, RunRow.created_at < row.created_at
                )
                summary.runs_ahead = db.scalar(earlier)
            return summary

    def count(self, status: RunStatus) -> int:
        with self._sessions() as db:
            return db.scalar(select(func.count()).where(RunRow.status == status)) or 0

    def list_runs(
        self, limit: int = 50, offset: int = 0, search: str = "", reports_only: bool = False
    ) -> list[RunSummary]:
        """Newest first. ``search`` looks in the topic and the question."""
        query = select(RunRow).order_by(RunRow.created_at.desc(), RunRow.id).limit(limit).offset(offset)
        if search.strip():
            question = RunRow.request["question"].as_string()
            term = search.strip()
            query = query.where(
                or_(RunRow.topic.icontains(term, autoescape=True), question.icontains(term, autoescape=True))
            )
        if reports_only:
            query = query.where(exists().where(ReportRow.run_id == RunRow.id))
        with self._sessions() as db:
            return [_summary(row) for row in db.scalars(query)]

    def delete(self, run_id: str) -> None:
        with self._sessions.begin() as db:
            if not db.execute(delete(RunRow).where(RunRow.id == run_id)).rowcount:
                raise RunNotFound(run_id)

    def save_progress(self, run_id: str, progress: RunProgress) -> None:
        self._update(run_id, status=progress.status, progress=progress.model_dump(mode="json"))

    def finish(self, run_id: str, progress: RunProgress, version: ReportVersion | None) -> None:
        self._update(
            run_id,
            status=progress.status,
            progress=progress.model_dump(mode="json"),
            finished_at=now(),
            quality_score=version.quality_score if version else None,
            approved=version.approved if version else False,
        )

    def reopen(self, run_id: str) -> bool:
        """Put an unsuccessful run back in the queue. Returns False if it is active or completed."""
        with self._sessions.begin() as db:
            row = self._run(db, run_id)
            if RunStatus(row.status) not in (RunStatus.FAILED, RunStatus.CANCELLED):
                return False
            row.status, row.cancel_requested, row.finished_at = RunStatus.QUEUED, False, None
            row.heartbeat_at = now()
            row.progress = RunProgress().model_dump(mode="json")
            return True

    def heartbeat(self, run_id: str) -> None:
        self._update(run_id)

    def request_cancel(self, run_id: str) -> bool:
        """Ask a run to stop. Returns False if it has already finished."""
        with self._sessions.begin() as db:
            row = self._run(db, run_id)
            if RunStatus(row.status).finished:
                return False
            row.cancel_requested = True
            return True

    def cancel_requested(self, run_id: str) -> bool:
        with self._sessions() as db:
            # A deleted run should stop too.
            found = db.scalar(select(RunRow.cancel_requested).where(RunRow.id == run_id))
            return found is None or found

    def fail_abandoned(self, older_than_seconds: int = 90) -> int:
        """Mark runs whose process died, judged by a heartbeat that has stopped."""
        cutoff = now() - timedelta(seconds=older_than_seconds)
        with self._sessions.begin() as db:
            rows = db.scalars(select(RunRow).where(RunRow.status.in_(_UNFINISHED), RunRow.heartbeat_at < cutoff)).all()
            for row in rows:
                row.status = RunStatus.FAILED
                row.finished_at = now()
                row.progress = {
                    **row.progress,
                    "status": RunStatus.FAILED.value,
                    "error": "The application stopped while this run was in progress.",
                }
            return len(rows)

    # --- Results -----------------------------------------------------------------------------

    def save_result(self, run_id: str, result: ResearchResult) -> None:
        with self._sessions.begin() as db:
            row = db.get(RunRow, run_id)
            if row is None:  # Deleted while running.
                return
            # The workflow may have lowered the depth, so keep the request that was really used.
            row.request = result.request.model_dump(mode="json")
            row.findings = result.model_dump(mode="json", exclude=_SEPARATE)
            for table in (SourceRow, ClaimRow, ReportRow):
                db.execute(delete(table).where(table.run_id == run_id))
            db.add_all(
                SourceRow(run_id=run_id, key=s.id, url=s.url, data=s.model_dump(mode="json")) for s in result.sources
            )
            db.add_all(
                ClaimRow(run_id=run_id, key=c.id, status=c.status, data=c.model_dump(mode="json"))
                for c in result.claims
            )
            db.add_all(
                ReportRow(
                    run_id=run_id,
                    version=v.version,
                    quality_score=v.quality_score,
                    approved=v.approved,
                    data=v.model_dump(mode="json"),
                )
                for v in result.versions
            )

    def save_agent_output(self, run_id: str, agent: str, stage: str, output: str) -> None:
        with self._sessions.begin() as db:
            if db.get(RunRow, run_id):
                db.add(AgentOutputRow(run_id=run_id, agent=agent, stage=stage, output=output))

    def load_result(self, run_id: str) -> ResearchResult:
        with self._sessions() as db:
            row = self._run(db, run_id)

            def data(table):
                return db.scalars(select(table.data).where(table.run_id == run_id).order_by(table.pk))

            return ResearchResult(
                **row.findings,
                request=ResearchRequest(**row.request),
                sources=[Source(**d) for d in data(SourceRow)],
                claims=[Claim(**d) for d in data(ClaimRow)],
                versions=[ReportVersion(**d) for d in data(ReportRow)],
            )

    def agent_outputs(self, run_id: str) -> list[AgentRecord]:
        with self._sessions() as db:
            self._run(db, run_id)
            rows = db.scalars(select(AgentOutputRow).where(AgentOutputRow.run_id == run_id).order_by(AgentOutputRow.pk))
            return [AgentRecord(agent=r.agent, stage=r.stage, created_at=r.created_at, output=r.output) for r in rows]

    # --- Helpers -----------------------------------------------------------------------------

    def _update(self, run_id: str, **values) -> None:
        with self._sessions.begin() as db:
            db.execute(update(RunRow).where(RunRow.id == run_id).values(heartbeat_at=now(), **values))

    @staticmethod
    def _run(db: Session, run_id: str) -> RunRow:
        row = db.get(RunRow, run_id)
        if row is None:
            raise RunNotFound(run_id)
        return row


def _summary(row: RunRow) -> RunSummary:
    return RunSummary(
        id=row.id,
        topic=row.topic,
        question=row.request["question"],
        depth=row.request["depth"],
        status=RunStatus(row.status),
        created_at=row.created_at,
        finished_at=row.finished_at,
        quality_score=row.quality_score,
        approved=row.approved,
        cancelling=row.cancel_requested and not RunStatus(row.status).finished,
        progress=RunProgress(**row.progress),
    )
