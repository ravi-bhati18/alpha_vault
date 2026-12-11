"""Phase 2 sync jobs: settings options, operators, submitted alphas, diversity."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any, Iterable

from vault import parsers
from vault.jobs.alpha_walker import ALPHAS_PATH, AlphaWalker, history_window, initial_cursor
from vault.jobs.base import Job, Run, now_iso, save_cursor
from vault.storage.db import Transaction, upsert
from vault.storage.raw import read_raw, utc_now

logger = logging.getLogger(__name__)


def _stamp(row: dict[str, Any], now: str) -> dict[str, Any]:
    return {**row, "first_seen_at": now, "last_synced_at": now}


class SettingsJob(Job):
    name = "settings"
    KEY = ("option", "instrument_type", "region", "value")

    def plan(self) -> str:
        return "1 request (OPTIONS /simulations), upsert into settings_options"

    def execute(self, run: Run, cursor: dict[str, Any] | None) -> None:
        resp = self.ctx.client.options("/simulations")
        body = resp.json()
        self.archive_page(run, body, resp)
        rows = list(parsers.settings_option_rows(body))
        self.fetched(run, len(rows))
        now = now_iso()
        with Transaction(self.conn):
            for row in rows:
                upsert(self.conn, "settings_options", _stamp(row, now), self.KEY)
        run.rows_upserted += len(rows)


class OperatorsJob(Job):
    name = "operators"

    def plan(self) -> str:
        return "1 request (GET /operators), upsert into operators"

    def execute(self, run: Run, cursor: dict[str, Any] | None) -> None:
        resp = self.ctx.client.get("/operators")
        body = resp.json()
        self.archive_page(run, body, resp)
        rows = [parsers.operator_row(op) for op in body]
        self.fetched(run, len(rows))
        now = now_iso()
        with Transaction(self.conn):
            for row in rows:
                upsert(self.conn, "operators", _stamp(row, now), ("name",))
        run.rows_upserted += len(rows)


class DiversityJob(Job):
    name = "diversity"
    KEY = ("snapshot_date", "region", "delay", "data_category_id")

    def plan(self) -> str:
        return "1 request (GET /users/<id>/activities/diversity), one snapshot per UTC day"

    def execute(self, run: Run, cursor: dict[str, Any] | None) -> None:
        client = self.ctx.client
        client.auth.ensure()
        user_id = client.auth.state.user_id or "self"
        resp = client.get(f"/users/{user_id}/activities/diversity", {"grouping": "region,delay,dataCategory"})
        body = resp.json()
        self.archive_page(run, body, resp)
        rows = list(parsers.diversity_rows(body, utc_now().date().isoformat()))
        self.fetched(run, len(rows))
        now = now_iso()
        with Transaction(self.conn):
            for row in rows:
                upsert(self.conn, "diversity_snapshots", _stamp(row, now), self.KEY)
        run.rows_upserted += len(rows)


def store_alphas(conn: sqlite3.Connection, items: Iterable[dict[str, Any]], raw_rel: str, now: str) -> int:
    """Upsert alphas plus their stats/checks (children are replaced). Call inside a transaction."""
    n = 0
    for i, item in enumerate(items):
        if not isinstance(item, dict) or not item.get("id"):
            continue
        upsert(conn, "alphas", _stamp(parsers.alpha_row(item, f"{raw_rel}#{i}"), now), ("alpha_id",))
        conn.execute("DELETE FROM alpha_stats WHERE alpha_id = ?", (item["id"],))
        conn.execute("DELETE FROM alpha_checks WHERE alpha_id = ?", (item["id"],))
        for row in parsers.alpha_stat_rows(item):
            upsert(conn, "alpha_stats", row, ("alpha_id", "period", "subset"), insert_only=())
        for row in parsers.alpha_check_rows(item):
            upsert(conn, "alpha_checks", row, ("alpha_id", "phase", "name"), insert_only=())
        n += 1
    return n


def reparse_alphas(conn: sqlite3.Connection, raw_dir: Path, job: str) -> tuple[int, int]:
    """Rebuild alpha rows from archived pages of `job`, oldest first so the newest copy wins.
    No network. Returns (files, alphas upserted)."""
    files = sorted((raw_dir / job).glob("*/*.json.gz"), key=lambda p: (p.parent.name, p.name))
    total = 0
    for path in files:
        body = read_raw(path)["body"]
        items = body.get("results") if isinstance(body, dict) else None
        if not isinstance(items, list):
            continue
        with Transaction(conn):
            total += store_alphas(conn, items, path.relative_to(raw_dir).as_posix(), now_iso())
    return len(files), total


class SubmittedJob(Job):
    """Every submitted alpha: ACTIVE and DECOMMISSIONED, walked by date window (each set > offset cap)."""

    name = "submitted"
    PASSES = ({"status": "ACTIVE"}, {"status": "DECOMMISSIONED"})

    def plan(self) -> str:
        resp = self.ctx.client.get(ALPHAS_PATH, {"status": "ACTIVE", "limit": 1, "offset": 0})
        count = int(resp.json().get("count") or 0)
        page = int(self.ctx.settings.alphas.get("page_size", 100))
        return (f"{count} ACTIVE alphas (+ DECOMMISSIONED, not probed) -> about {count // page + 1} pages "
                f"plus window splits; at ~30 requests/min about {max(1, count // page // 25)} min")

    def execute(self, run: Run, cursor: dict[str, Any] | None) -> None:
        cfg = self.ctx.settings.alphas
        # the pages of a window in parallel, as the alphas job does (the workers share the client's one throttle)
        walker = AlphaWalker(self.ctx.client, int(cfg.get("page_size", 100)), int(cfg.get("window_cap", 1000)),
                             workers=int(cfg.get("workers", 3)))
        start, end = history_window(str(cfg.get("history_start", "2024-01-01")))
        if cursor is None:
            cursor = {"pass": 0, **initial_cursor(start, end)}

        while cursor is not None and cursor["pass"] < len(self.PASSES):
            pass_index = cursor["pass"]
            filters = self.PASSES[pass_index]
            for page in walker.pages(filters, cursor):
                raw_rel = self.archive_page(run, page.body, page.response)
                if page.truncated:
                    run.notes.append(f"window {page.window} capped: {page.window_count} alphas in 1 s")
                if page.cursor is not None:
                    next_cursor = {"pass": pass_index, **page.cursor}
                else:
                    next_cursor = {"pass": pass_index + 1, **initial_cursor(start, end)}
                with Transaction(self.conn):
                    run.rows_upserted += store_alphas(self.conn, page.items, raw_rel, now_iso())
                    save_cursor(self.conn, self.name, next_cursor)
                cursor = next_cursor
                self.fetched(run, len(page.items))
                if page.cursor is None:
                    break
            else:
                # walker yielded nothing (no pending windows): move to the next pass
                cursor = {"pass": pass_index + 1, **initial_cursor(start, end)}
