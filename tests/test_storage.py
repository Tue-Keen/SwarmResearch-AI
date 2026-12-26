"""Database versions, damage, several processes, backup and restore."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import threading
from contextlib import closing
from pathlib import Path

import pytest

from database import backup
from database.connection import Base, connect
from database.migrations import SCHEMA_VERSION, DatabaseUnusable, prepare
from database.repository import Repository

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def path(tmp_path) -> Path:
    return tmp_path / "research.db"


def query(path: Path, sql: str) -> list:
    with closing(sqlite3.connect(path)) as connection, connection:
        return connection.execute(sql).fetchall()


def test_new_databases_record_their_version(path):
    connect(f"sqlite:///{path}")
    assert query(path, "PRAGMA user_version") == [(SCHEMA_VERSION,)]
    assert query(path, "PRAGMA journal_mode") == [("wal",)]


def test_the_tables_are_those_the_code_describes(path):
    """The file is created from statements, so compare it with what SQLAlchemy itself would make."""
    connect(f"sqlite:///{path}")
    other = path.with_name("other.db")
    from sqlalchemy import create_engine

    Base.metadata.create_all(create_engine(f"sqlite:///{other}"))
    schema = "SELECT type, name, sql FROM sqlite_master ORDER BY name"
    assert query(path, schema) == query(other, schema)


def test_databases_from_before_versions_keep_their_runs(path, request_):
    run_id = Repository(connect(f"sqlite:///{path}")).create(request_)
    query(path, "PRAGMA user_version=0")
    assert Repository(connect(f"sqlite:///{path}")).summary(run_id).topic == request_.topic
    assert not list(path.parent.glob("*.bak"))


def test_an_upgrade_changes_the_tables_and_keeps_a_copy(path, request_):
    run_id = Repository(connect(f"sqlite:///{path}")).create(request_)
    steps = {
        2: ["ALTER TABLE research_runs ADD COLUMN note TEXT DEFAULT 'none'"],
        3: ["UPDATE research_runs SET note = 'third'"],
    }
    prepare(path, Base.metadata, target=3, migrations=steps)
    assert query(path, "SELECT id, note FROM research_runs") == [(run_id, "third")]
    assert query(path, "PRAGMA user_version") == [(3,)]
    copy = path.with_name("research.db.format-1.bak")
    assert query(copy, "SELECT id FROM research_runs") == [(run_id,)]
    with pytest.raises(DatabaseUnusable, match="newer version"):
        connect(f"sqlite:///{path}")


def test_a_failed_upgrade_changes_nothing(path):
    connect(f"sqlite:///{path}")
    steps = {2: ["ALTER TABLE research_runs ADD COLUMN note TEXT", "NOT SQL"]}
    with pytest.raises(sqlite3.OperationalError):
        prepare(path, Base.metadata, target=2, migrations=steps)
    assert query(path, "PRAGMA user_version") == [(1,)]
    assert "note" not in [row[1] for row in query(path, "PRAGMA table_info(research_runs)")]


@pytest.mark.parametrize("damage", ["not a database", "broken page"])
def test_damaged_files_are_reported_and_left_alone(path, request_, damage):
    if damage == "not a database":
        path.write_bytes(b"This is not a database. " * 100)
    else:
        repository = Repository(connect(f"sqlite:///{path}"))
        for _ in range(50):
            repository.create(request_)
        backup.copy(path, path.with_name("one-file.db"))  # Without a write-ahead log to heal it.
        content = bytearray(path.with_name("one-file.db").read_bytes())
        content[4096 * 3 : 4096 * 6] = b"\xff" * 4096 * 3
        path = path.with_name("damaged.db")
        path.write_bytes(content)
    before = path.read_bytes()
    with pytest.raises(DatabaseUnusable, match=r"damaged.*Restore a backup"):
        connect(f"sqlite:///{path}")
    assert path.read_bytes() == before


def test_starting_waits_for_another_process_that_is_creating_the_file(path):
    other = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
    other.execute("BEGIN EXCLUSIVE")
    release = threading.Timer(0.5, lambda: (other.execute("COMMIT"), other.close()))
    release.start()
    connect(f"sqlite:///{path}")
    release.join()
    assert query(path, "PRAGMA user_version") == [(SCHEMA_VERSION,)]


WRITER = """
import sys
from database.connection import connect
from database.repository import Repository
from models.research import ResearchRequest, RunProgress
repository = Repository(connect(sys.argv[1]))
for number in range(20):
    run_id = repository.create(ResearchRequest(topic=sys.argv[2], question="How many people cycle to work?"))
    repository.save_progress(run_id, RunProgress(sources_found=number))
    repository.heartbeat(run_id)
    repository.fail_abandoned()
"""


def test_several_processes_can_start_and_write_together(path):
    """They race to create the file, then write at the same time."""
    url = f"sqlite:///{path}"
    environment = os.environ | {"PYTHONPATH": str(ROOT)}
    command = [sys.executable, "-c", WRITER, url]
    workers = [
        subprocess.Popen([*command, f"worker {n}"], cwd=ROOT, env=environment, stderr=subprocess.PIPE) for n in range(4)
    ]
    errors = [w.communicate(timeout=120)[1].decode() for w in workers]
    assert [w.returncode for w in workers] == [0] * 4, "\n".join(errors)
    assert query(path, "SELECT topic, count(*) FROM research_runs GROUP BY topic ORDER BY topic") == [
        (f"worker {n}", 20) for n in range(4)
    ]
    assert query(path, "PRAGMA integrity_check") == [("ok",)]


# --- Backup and restore ---------------------------------------------------------------------


@pytest.fixture
def command(monkeypatch, make_settings, path):
    monkeypatch.setattr(backup, "get_settings", lambda: make_settings(database_url=f"sqlite:///{path}"))
    return lambda *arguments: backup.main([str(a) for a in arguments])


def test_backup_and_restore(path, request_, command, tmp_path):
    repository = Repository(connect(f"sqlite:///{path}"))
    kept = repository.create(request_)
    saved = tmp_path / "saved.db"
    assert command("create", saved) == 0  # While the database is open.
    later = repository.create(request_)
    repository._sessions.kw["bind"].dispose()
    assert command("restore", saved) == 0
    assert [r.id for r in Repository(connect(f"sqlite:///{path}")).list_runs(10)] == [kept]
    old = next(p for p in tmp_path.glob("research.db.replaced-*") if not p.name.endswith(("-wal", "-shm")))
    assert (later,) in query(old, "SELECT id FROM research_runs")


def test_a_damaged_database_can_be_replaced(path, request_, command, tmp_path):
    engine = connect(f"sqlite:///{path}")
    run_id = Repository(engine).create(request_)
    saved = tmp_path / "saved.db"
    assert command("create", saved) == 0
    engine.kw["bind"].dispose()
    for file in tmp_path.glob("research.db*"):
        file.unlink()
    path.write_bytes(b"rubbish" * 500)
    assert command("restore", saved) == 0
    assert Repository(connect(f"sqlite:///{path}")).summary(run_id)


def test_backup_refuses_what_would_lose_data(path, request_, command, tmp_path, capsys):
    assert command("create", tmp_path / "a.db") == 1  # Nothing to back up.
    Repository(connect(f"sqlite:///{path}")).create(request_)
    (tmp_path / "there.db").write_text("something else")
    assert command("create", tmp_path / "there.db") == 1
    assert command("restore", tmp_path / "there.db") == 1
    assert command("restore", tmp_path / "missing.db") == 1
    sqlite3.connect(tmp_path / "empty.db").close()
    assert command("restore", tmp_path / "empty.db") == 1
    assert "not a tueswarm database" in capsys.readouterr().err
    assert len(query(path, "SELECT id FROM research_runs")) == 1
