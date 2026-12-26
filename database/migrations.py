"""Creates the SQLite database, checks it, and brings an older one up to date.

The version is stored in the file itself (``PRAGMA user_version``). To change the tables: edit
``database/connection.py``, add 1 to ``SCHEMA_VERSION``, and add the SQL that turns the previous
version into the new one to ``MIGRATIONS``.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from sqlalchemy import MetaData
from sqlalchemy.dialects import sqlite
from sqlalchemy.schema import CreateIndex, CreateTable

log = logging.getLogger("tueswarm.database")

SCHEMA_VERSION = 1
# {version: statements that turn version - 1 into it}
MIGRATIONS: dict[int, list[str]] = {}


class DatabaseUnusable(RuntimeError):
    """The database file cannot be used. The message says why and what to do."""


def open_file(path: str | Path) -> sqlite3.Connection:
    """A plain connection on which transactions are started by hand."""
    return sqlite3.connect(path, timeout=30, isolation_level=None)


def check_file(connection: sqlite3.Connection, path: str | Path) -> None:
    try:
        result = connection.execute("PRAGMA quick_check(1)").fetchone()[0]
    except sqlite3.DatabaseError as error:
        if "locked" in str(error) or "unable to open" in str(error):
            raise DatabaseUnusable(f"The database {path} could not be opened: {error}") from error
        result = str(error)
    result = result.splitlines()[-1]
    if result != "ok":
        raise DatabaseUnusable(
            f"The database {path} is damaged ({result}). Restore a backup with "
            f"'python -m database.backup restore FILE', or move the file away to start with an empty one."
        )


def prepare(
    path: str | Path,
    metadata: MetaData,
    target: int = SCHEMA_VERSION,
    migrations: dict[int, list[str]] | None = None,
) -> None:
    """Check, create or upgrade a database file. Safe when several processes start together."""
    migrations = MIGRATIONS if migrations is None else migrations
    try:
        connection = open_file(path)
    except sqlite3.OperationalError as error:
        raise DatabaseUnusable(f"The database {path} could not be opened: {error}") from error
    with closing(connection):
        check_file(connection, path)
        # Lets the dashboard and API read while a run writes. Stored in the file.
        _use_wal(connection)
        version, exists = _state(connection)
        if version > target:
            raise DatabaseUnusable(
                f"The database {path} was made by a newer version of tueswarm (format {version}, this one "
                f"reads up to {target}). Update tueswarm, or use another DATABASE_URL."
            )
        if exists and version == target:
            return
        if exists:
            _keep_copy(connection, Path(path), version)
        connection.execute("BEGIN IMMEDIATE")
        try:
            version, exists = _state(connection)  # Another process may have got here first.
            if not exists:
                for statement in _create(metadata):
                    connection.execute(statement)
            else:
                for step in range(version + 1, target + 1):
                    log.info("Upgrading the database to format %d", step)
                    for statement in migrations[step]:
                        connection.execute(statement)
            connection.execute(f"PRAGMA user_version={target:d}")
            connection.execute("COMMIT")
        except BaseException:
            connection.execute("ROLLBACK")
            raise


def _use_wal(connection: sqlite3.Connection, seconds: float = 30) -> None:
    """SQLite does not wait for other processes in this one command, so wait here."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError as error:
            if "locked" not in str(error) or time.monotonic() > deadline:
                raise
            time.sleep(0.05)


def _state(connection: sqlite3.Connection) -> tuple[int, bool]:
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    exists = connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'research_runs'").fetchone() is not None
    # Databases made before versions were recorded have the tables of version 1.
    return (max(version, 1) if exists else version), exists


def _create(metadata: MetaData) -> list[str]:
    dialect = sqlite.dialect()
    tables = metadata.sorted_tables
    statements = [CreateTable(t) for t in tables] + [CreateIndex(i) for t in tables for i in t.indexes]
    return [str(s.compile(dialect=dialect)) for s in statements]


def _keep_copy(connection: sqlite3.Connection, path: Path, version: int) -> None:
    copy = path.with_name(f"{path.name}.format-{version}.bak")
    if not copy.exists():
        with closing(sqlite3.connect(copy)) as target:
            connection.backup(target)
        log.info("Saved a copy of the database as %s before upgrading it", copy)
