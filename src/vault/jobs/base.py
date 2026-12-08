"""Job lifecycle: extraction_runs bookkeeping, sync_state cursors, dry-run and --limit."""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar

from vault.client.brain import BrainClient
from vault.config import Settings
from vault.storage.raw import RawArchive, utc_now

logger = logging.getLogger(__name__)

RESUMABLE = {"running", "failed", "interrupted", "partial"}


def now_iso() -> str:
    return utc_now().isoformat()


class LimitReached(Exception):
    """Raised inside a job when --limit rows have been fetched."""


@dataclass
class JobContext:
    client: BrainClient
    archive: RawArchive
    settings: Settings
    conn: sqlite3.Connection | None = None  # None in dry-run: nothing is written
    dry_run: bool = False
    limit: int | None = None
    full: bool = False  # alphas: force a backfill instead of an incremental run
    only: str | None = None  # datasets / datafields: REGION[:DELAY[:UNIVERSE]], e.g. GLB:1:TOPDIV3000
    echo: Callable[[str], None] = print


@dataclass
class Run:
    run_id: int
    job: str
    requests_at_start: int
    rows_fetched: int = 0
    rows_upserted: int = 0
    page: int = 0
    notes: list[str] = field(default_factory=list)


class Job:
    name: ClassVar[str]

    def __init__(self, ctx: JobContext):
        self.ctx = ctx

    @property
    def conn(self) -> sqlite3.Connection:
        assert self.ctx.conn is not None, "no database in dry-run"
        return self.ctx.conn

    def plan(self) -> str:
        """Dry-run description; may make at most one probe request."""
        raise NotImplementedError

    def execute(self, run: Run, cursor: dict[str, Any] | None) -> None:
        raise NotImplementedError

    # helpers for subclasses

    def fetched(self, run: Run, n: int) -> None:
        run.rows_fetched += n
        if self.ctx.limit is not None and run.rows_fetched >= self.ctx.limit:
            raise LimitReached

    def archive_page(self, run: Run, body: Any, resp) -> str:
        """Archive one response page; returns its path relative to the raw dir."""
        from vault.storage.raw import meta_from_response

        run.page += 1
        path = self.ctx.archive.write(self.name.replace(":", "_"), f"run{run.run_id:05d}_page_{run.page:05d}", body,
                                      meta_from_response(resp))
        return path.relative_to(self.ctx.archive.raw_dir).as_posix()


def get_state(conn: sqlite3.Connection, job: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM sync_state WHERE job = ?", (job,)).fetchone()
    return dict(row) if row else None


def save_cursor(conn: sqlite3.Connection, job: str, cursor: dict[str, Any] | None, status: str = "running") -> None:
    conn.execute(
        """INSERT INTO sync_state(job, status, cursor_json, updated_at) VALUES (?, ?, ?, ?)
           ON CONFLICT(job) DO UPDATE SET status=excluded.status, cursor_json=excluded.cursor_json,
                                          updated_at=excluded.updated_at""",
        (job, status, json.dumps(cursor) if cursor is not None else None, now_iso()),
    )


def run_job(job: Job) -> Run | None:
    """Run a job with bookkeeping. Returns None for a dry run."""
    ctx = job.ctx
    if ctx.dry_run:
        ctx.echo(f"[dry-run] {job.name}: {job.plan()}")
        return None

    conn = job.conn
    state = get_state(conn, job.name)
    cursor = None
    if state and state["status"] in RESUMABLE and state["cursor_json"]:
        cursor = json.loads(state["cursor_json"])
        ctx.echo(f"{job.name}: resuming from saved cursor (last status: {state['status']})")

    run_id = conn.execute(
        "INSERT INTO extraction_runs(job, started_at, status) VALUES (?, ?, 'running')", (job.name, now_iso())
    ).lastrowid
    run = Run(run_id=run_id, job=job.name, requests_at_start=ctx.client.request_count)
    conn.execute(
        """INSERT INTO sync_state(job, status, cursor_json, updated_at) VALUES (?, 'running', ?, ?)
           ON CONFLICT(job) DO UPDATE SET status='running', updated_at=excluded.updated_at""",
        (job.name, json.dumps(cursor) if cursor else None, now_iso()),
    )

    status, error = "done", None
    try:
        job.execute(run, cursor)
    except LimitReached:
        status = "partial"
        ctx.echo(f"{job.name}: stopped at --limit {ctx.limit}; the next run resumes from here")
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    except Exception as exc:
        status, error = "failed", f"{type(exc).__name__}: {exc}"
        raise
    finally:
        _finish(conn, run, status, error, ctx.client.request_count - run.requests_at_start)
        if status == "done":
            conn.execute(
                "UPDATE sync_state SET status='done', cursor_json=NULL, last_success_at=?, updated_at=? WHERE job=?",
                (now_iso(), now_iso(), job.name),
            )
        else:
            conn.execute("UPDATE sync_state SET status=?, updated_at=? WHERE job=?", (status, now_iso(), job.name))
        logger.info("%s finished: %s, fetched %d, upserted %d", job.name, status, run.rows_fetched, run.rows_upserted)
    return run


def _finish(conn: sqlite3.Connection, run: Run, status: str, error: str | None, requests: int) -> None:
    if run.notes:
        error = "; ".join(filter(None, [error, *run.notes]))
    conn.execute(
        """UPDATE extraction_runs SET finished_at=?, status=?, requests=?, rows_fetched=?, rows_upserted=?, error=?
           WHERE run_id=?""",
        (now_iso(), status, requests, run.rows_fetched, run.rows_upserted, error, run.run_id),
    )
