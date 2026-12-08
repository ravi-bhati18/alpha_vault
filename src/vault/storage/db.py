"""SQLite connection (WAL), plain-SQL migration runner and an upsert helper."""

from __future__ import annotations

import logging
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from vault.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

MIGRATIONS_DIR = PROJECT_ROOT / "db" / "migrations"


def connect(path: Path | str, migrations_dir: Path = MIGRATIONS_DIR) -> sqlite3.Connection:
    """Open the database, enable WAL and foreign keys, apply pending migrations."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), isolation_level=None)  # explicit transactions only
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=30000")
    migrate(conn, migrations_dir)
    return conn


def connect_readonly(path: Path) -> sqlite3.Connection | None:
    """Read-only connection for dry runs (no migrations, no writes); None if there is no database."""
    if not Path(path).exists():
        return None
    conn = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def migrate(conn: sqlite3.Connection, migrations_dir: Path = MIGRATIONS_DIR) -> list[str]:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations (name TEXT PRIMARY KEY, applied_at TEXT NOT NULL)"
    )
    applied = {row[0] for row in conn.execute("SELECT name FROM schema_migrations")}
    done = []
    for path in sorted(migrations_dir.glob("*.sql")):
        if path.name in applied:
            continue
        logger.info("Applying migration %s", path.name)
        sql = path.read_text(encoding="utf-8")
        conn.execute("BEGIN")
        try:
            for statement in _split_sql(sql):
                conn.execute(statement)
            conn.execute(
                "INSERT INTO schema_migrations(name, applied_at) VALUES (?, strftime('%Y-%m-%dT%H:%M:%SZ','now'))",
                (path.name,),
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        done.append(path.name)
    return done


def _split_sql(sql: str) -> Iterable[str]:
    """Yield complete statements; sqlite3.complete_statement handles ';' inside comments and strings."""
    buffer = ""
    for line in sql.splitlines(keepends=True):
        buffer += line
        if sqlite3.complete_statement(buffer):
            if buffer.strip():
                yield buffer
            buffer = ""
    if buffer.strip() and not all(l.strip().startswith("--") or not l.strip() for l in buffer.splitlines()):
        raise ValueError(f"Incomplete SQL statement at end of migration: {buffer[:80]!r}")


def upsert(
    conn: sqlite3.Connection,
    table: str,
    row: Mapping[str, Any],
    key: Sequence[str],
    insert_only: Sequence[str] = ("first_seen_at",),
) -> None:
    """INSERT, or UPDATE every non-key column on conflict (insert_only columns keep their first value)."""
    cols = list(row)
    placeholders = ", ".join("?" for _ in cols)
    updates = [c for c in cols if c not in key and c not in insert_only]
    sql = f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({placeholders})"
    if updates:
        sql += f" ON CONFLICT ({', '.join(key)}) DO UPDATE SET " + ", ".join(f"{c}=excluded.{c}" for c in updates)
    else:
        sql += f" ON CONFLICT ({', '.join(key)}) DO NOTHING"
    conn.execute(sql, [row[c] for c in cols])


SLOW_LOCK_SECONDS = 5.0      # a write lock held longer than this is logged: the dashboard waits on it


class Transaction:
    """`with Transaction(conn):` — BEGIN IMMEDIATE / COMMIT, ROLLBACK on error.

    SQLite has one writer at a time. Work that computes for long between its writes calls `breathe()` at points
    where what is written so far may stay: it commits and lets another writer (a Save on the dashboard) in."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.since = 0.0
        self.where = ""

    def __enter__(self) -> sqlite3.Connection:
        self.conn.execute("BEGIN IMMEDIATE")
        self.since = time.monotonic()
        frame = sys._getframe(1)
        self.where = f"{Path(frame.f_code.co_filename).name}:{frame.f_lineno}"
        return self.conn

    def _held(self) -> None:
        held = time.monotonic() - self.since
        if held > SLOW_LOCK_SECONDS:
            logger.warning("the database write lock was held for %.1f s (%s)", held, self.where)

    def __exit__(self, exc_type, exc, tb) -> None:
        self.conn.execute("ROLLBACK" if exc_type else "COMMIT")
        self._held()

    def breathe(self, after: float = 1.0, pause: float = 0.15) -> None:
        """Commit what is written so far and give another writer a moment, when the lock is older than `after`
        seconds. A waiting SQLite writer asks again about every 0.1 s, so the pause is a little longer."""
        if time.monotonic() - self.since < after:
            return
        self.conn.execute("COMMIT")
        self._held()
        time.sleep(pause)
        self.conn.execute("BEGIN IMMEDIATE")
        self.since = time.monotonic()
