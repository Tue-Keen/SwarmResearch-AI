"""Back up or restore the research database. Works while tueswarm is running, except to restore.

python -m database.backup create backup.db
python -m database.backup restore backup.db
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path

from sqlalchemy.engine import make_url

from config.settings import get_settings
from database.migrations import DatabaseUnusable, check_file


def database_file(url: str) -> Path:
    parsed = make_url(url)
    if parsed.get_backend_name() != "sqlite" or parsed.database in (None, "", ":memory:"):
        raise DatabaseUnusable("Only an SQLite database file can be backed up here. Use your database's own tools.")
    return Path(parsed.database)


def copy(source: Path, target: Path) -> None:
    """Copy a database, including changes that are still in its write-ahead log."""
    with closing(sqlite3.connect(source, timeout=30)) as reader, closing(sqlite3.connect(target, timeout=30)) as writer:
        check_file(reader, source)
        reader.backup(writer)


def create(database: Path, backup: Path) -> None:
    if not database.is_file():
        raise DatabaseUnusable(f"There is no database at {database}.")
    if backup.exists():
        raise DatabaseUnusable(f"{backup} already exists. Choose another name.")
    copy(database, backup)


def restore(database: Path, backup: Path) -> Path | None:
    """Replace the database with a backup. Returns where the replaced one was kept, if there was one."""
    if not backup.is_file():
        raise DatabaseUnusable(f"There is no backup at {backup}.")
    with closing(sqlite3.connect(backup)) as connection:
        check_file(connection, backup)
        if not connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'research_runs'").fetchone():
            raise DatabaseUnusable(f"{backup} is not a tueswarm database.")
    kept = None
    if database.exists():
        kept = database.with_name(f"{database.name}.replaced-{datetime.now():%Y%m%d-%H%M%S}")
        # Moved, not copied: the old file may be damaged. Windows refuses while tueswarm has it open,
        # so it goes first, before anything has changed. Its log files belong with it.
        database.rename(kept)
        for suffix in ("-wal", "-shm"):
            log_file = database.with_name(database.name + suffix)
            if log_file.exists():
                log_file.rename(kept.with_name(kept.name + suffix))
    copy(backup, database)
    return kept


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m database.backup", description="Back up or restore your research.")
    parser.add_argument("action", choices=["create", "restore"])
    parser.add_argument("file", type=Path, help="the backup file")
    options = parser.parse_args(arguments)
    try:
        database = database_file(get_settings().database_url)
        if options.action == "create":
            create(database, options.file)
            print(f"Saved a backup of {database} as {options.file}")
        else:
            kept = restore(database, options.file)
            print(f"Restored {database} from {options.file}." + (f" The old one is kept as {kept}." if kept else ""))
    except (DatabaseUnusable, OSError, sqlite3.Error) as error:
        print(f"Not done: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
