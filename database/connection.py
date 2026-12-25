"""Database engine, session factory and tables."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, ForeignKey, Text, UniqueConstraint, create_engine, event
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool

from database.migrations import prepare


def now() -> datetime:
    """UTC without tzinfo: SQLite does not store time zones."""
    return datetime.now(UTC).replace(tzinfo=None)


class Base(DeclarativeBase):
    type_annotation_map = {dict[str, Any]: JSON}


class RunRow(Base):
    __tablename__ = "research_runs"

    id: Mapped[str] = mapped_column(primary_key=True)
    topic: Mapped[str]
    status: Mapped[str] = mapped_column(index=True)
    created_at: Mapped[datetime] = mapped_column(default=now, index=True)
    heartbeat_at: Mapped[datetime] = mapped_column(default=now)
    finished_at: Mapped[datetime | None]
    cancel_requested: Mapped[bool] = mapped_column(default=False)
    quality_score: Mapped[int | None]
    approved: Mapped[bool] = mapped_column(default=False)
    request: Mapped[dict[str, Any]]
    progress: Mapped[dict[str, Any]]
    # The plan, data points, critique and other findings that belong to the run as a whole.
    findings: Mapped[dict[str, Any]] = mapped_column(default=dict)


def _run_id() -> Mapped[str]:
    return mapped_column(ForeignKey("research_runs.id", ondelete="CASCADE"), index=True)


class SourceRow(Base):
    __tablename__ = "sources"
    __table_args__ = (UniqueConstraint("run_id", "key"),)

    pk: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[str] = _run_id()
    key: Mapped[str]
    url: Mapped[str]
    data: Mapped[dict[str, Any]]


class ClaimRow(Base):
    __tablename__ = "claims"
    __table_args__ = (UniqueConstraint("run_id", "key"),)

    pk: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[str] = _run_id()
    key: Mapped[str]
    status: Mapped[str]
    data: Mapped[dict[str, Any]]


class AgentOutputRow(Base):
    __tablename__ = "agent_outputs"

    pk: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[str] = _run_id()
    agent: Mapped[str]
    stage: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(default=now)
    output: Mapped[str] = mapped_column(Text)


class ReportRow(Base):
    __tablename__ = "report_versions"
    __table_args__ = (UniqueConstraint("run_id", "version"),)

    pk: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[str] = _run_id()
    version: Mapped[int]
    quality_score: Mapped[int | None]
    approved: Mapped[bool]
    data: Mapped[dict[str, Any]]


def connect(url: str) -> sessionmaker:
    options: dict[str, Any] = {}
    parsed = make_url(url)
    sqlite = parsed.get_backend_name() == "sqlite"
    if sqlite:
        options["connect_args"] = {"check_same_thread": False, "timeout": 30}
        if parsed.database in (None, "", ":memory:"):
            options["poolclass"] = StaticPool
    in_file = sqlite and "poolclass" not in options
    if in_file:
        prepare(parsed.database, Base.metadata)
    engine: Engine = create_engine(url, **options)
    if sqlite:

        @event.listens_for(engine, "connect")
        def _pragmas(connection, _record) -> None:
            cursor = connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    if not in_file:
        Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)
