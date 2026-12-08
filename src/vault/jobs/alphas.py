"""Phase 4: sync my simulated alphas (not only submitted ones).

Scope (config `alphas:`, your choice, not a BRAIN rule):
- backfill (first run, or --full): the newest `recent_count` alphas, every alpha in the full
  history with IS sharpe > `min_sharpe`, hidden alphas, and all submitted ones.
- incremental (later runs): everything modified since the last finished run, minus one day of
  overlap, plus hidden alphas.

All passes use the date-window walker, so no query passes the 1,000 offset cap. The cursor
(mode, pass, rows in pass, pending windows, offset) is saved with every page.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta
from typing import Any

from vault.jobs.alpha_walker import ALPHAS_PATH, AlphaWalker, fmt, history_window, initial_cursor
from vault.jobs.base import Job, Run, now_iso, save_cursor
from vault.jobs.catalog import seconds_per_request
from vault.jobs.sync import store_alphas
from vault.storage.db import Transaction

logger = logging.getLogger(__name__)

DEFAULT_SECONDS_PER_ALPHA_PAGE = 6.0  # 100-alpha pages take 5-9 s server side (seen in Phase 2)
OVERLAP = timedelta(days=1)


def build_passes(cfg: dict[str, Any], mode: str, since: str | None) -> list[dict[str, Any]]:
    passes: list[dict[str, Any]] = []
    if mode == "incremental":
        passes.append({"name": "modified", "filters": {"dateModified>": since}, "descending": False, "max_rows": None})
    else:
        if cfg.get("recent_count"):
            passes.append({"name": "recent", "filters": {}, "descending": True, "max_rows": int(cfg["recent_count"])})
        if cfg.get("min_sharpe") is not None:
            passes.append({"name": "sharpe", "filters": {"is.sharpe>": cfg["min_sharpe"]},
                           "descending": False, "max_rows": None})
        if cfg.get("include_submitted", True):
            passes.append({"name": "active", "filters": {"status": "ACTIVE"}, "descending": False, "max_rows": None})
            passes.append({"name": "decommissioned", "filters": {"status": "DECOMMISSIONED"},
                           "descending": False, "max_rows": None})
    if cfg.get("include_hidden", True):
        passes.append({"name": "hidden", "filters": {"hidden": "true"}, "descending": False, "max_rows": None})
    return passes


class AlphasJob(Job):
    name = "alphas"

    @property
    def cfg(self) -> dict[str, Any]:
        return self.ctx.settings.alphas

    def _mode(self) -> tuple[str, str | None]:
        if self.ctx.full or self.ctx.conn is None:
            return "backfill", None
        row = self.ctx.conn.execute(
            "SELECT MAX(started_at) FROM extraction_runs WHERE job = ? AND status = 'done'", (self.name,)
        ).fetchone()
        if not row or not row[0]:
            return "backfill", None
        return "incremental", fmt(datetime.fromisoformat(row[0]) - OVERLAP)

    def _seconds_per_page(self) -> float:
        if self.ctx.conn is None:
            return DEFAULT_SECONDS_PER_ALPHA_PAGE
        return seconds_per_request(self.ctx.conn, ("alphas", "submitted"), DEFAULT_SECONDS_PER_ALPHA_PAGE)

    def plan(self) -> str:
        mode, since = self._mode()
        page = int(self.cfg.get("page_size", 100))
        spp = self._seconds_per_page()
        if mode == "incremental":
            return (f"incremental: alphas modified since {since} (+ hidden), date-windowed; "
                    f"~{spp:.0f} s per page of {page}")
        pages = int(self.cfg.get("recent_count", 0)) // page
        sharpe_note = ""
        if self.cfg.get("min_sharpe") is not None:
            resp = self.ctx.client.get(ALPHAS_PATH, {"is.sharpe>": self.cfg["min_sharpe"], "limit": 1, "offset": 0})
            count = int(resp.json().get("count") or 0)
            capped = count >= 10_000
            pages += count // page
            sharpe_note = f", sharpe > {self.cfg['min_sharpe']}: {'10,000+ (count is capped)' if capped else count}"
        pages = int(pages * 1.1) + 30  # window splits + submitted/hidden passes
        hours = pages * spp / 3600
        return (f"backfill: newest {self.cfg.get('recent_count', 0):,}{sharpe_note} (+ submitted, hidden) -> "
                f"{'at least ' if sharpe_note and 'capped' in sharpe_note else ''}~{pages:,} requests "
                f"at ~{spp:.0f} s = about {hours:.1f} h")

    def execute(self, run: Run, cursor: dict[str, Any] | None) -> None:
        start, end = history_window(str(self.cfg.get("history_start", "2024-01-01")))
        if cursor is None:
            mode, since = self._mode()
            cursor = {"mode": mode, "since": since, "pass": 0, "pass_rows": 0, **initial_cursor(start, end)}
        meta = {"mode": cursor["mode"], "since": cursor.get("since")}
        passes = build_passes(self.cfg, meta["mode"], meta["since"])
        self.ctx.echo(f"alphas: {meta['mode']}" + (f" since {meta['since']}" if meta["since"] else "")
                      + f", passes: {', '.join(p['name'] for p in passes)}")
        page_size = int(self.cfg.get("page_size", 100))
        started = time.monotonic()

        while cursor["pass"] < len(passes):
            index = cursor["pass"]
            p = passes[index]

            def next_pass() -> dict[str, Any]:
                return {**meta, "pass": index + 1, "pass_rows": 0, **initial_cursor(start, end)}

            walker = AlphaWalker(self.ctx.client, page_size, int(self.cfg.get("window_cap", 1000)), p["descending"],
                                 workers=int(self.cfg.get("workers", 3)))
            for page in walker.pages(p["filters"], cursor):
                raw_rel = self.archive_page(run, page.body, page.response)
                if page.truncated:
                    run.notes.append(f"{p['name']} window {page.window} capped: {page.window_count} alphas in 1 s")
                # Items on a split page come back again from the smaller window; count them once.
                pass_rows = cursor["pass_rows"] + (0 if page.split else len(page.items))
                pass_done = page.cursor is None or (p["max_rows"] is not None and pass_rows >= p["max_rows"])
                next_cursor = next_pass() if pass_done else {**meta, "pass": index, "pass_rows": pass_rows, **page.cursor}
                with Transaction(self.conn):
                    run.rows_upserted += store_alphas(self.conn, page.items, raw_rel, now_iso())
                    save_cursor(self.conn, self.name, next_cursor)
                cursor = next_cursor
                if run.page % 10 == 0 or pass_done:
                    self._progress(run, p, pass_rows, page_size, started)
                self.fetched(run, len(page.items))
                if pass_done:
                    break
            else:
                cursor = next_pass()

    def _progress(self, run: Run, p: dict[str, Any], pass_rows: int, page_size: int, started: float) -> None:
        rate = (time.monotonic() - started) / max(run.page, 1)
        text = f"  alphas [{p['name']}] {pass_rows:,} rows, {run.page} pages, {rate:.1f} s/page"
        if p["max_rows"]:
            left = max(p["max_rows"] - pass_rows, 0) / page_size * rate
            text += f", ~{left / 60:.0f} min left in this pass"
        self.ctx.echo(text)
