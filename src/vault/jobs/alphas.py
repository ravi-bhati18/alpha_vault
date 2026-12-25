"""Phase 4: sync my simulated alphas (not only submitted ones).

Scope (config `alphas:`, your choice, not a BRAIN rule):
- backfill (first run, or --full): the newest `recent_count` alphas, every alpha in the full
  history with IS sharpe > `min_sharpe`, hidden alphas, and all submitted ones.
- incremental (later runs): every alpha CREATED since the last finished run, minus one day of
  overlap, plus hidden alphas. Then one look for older alphas that were modified since.

Why "created": measured in the public edition on 22 Dec 2026, a request with `dateModified>=2026-12-19...`
came back with alphas last modified in 2024. The platform did not apply that filter, so the "incremental"
run walked the whole history: 341,007 rows in 3.9 hours, every day. `dateCreated>` is what the walker's
windows are made of and is proven to work, so the new alphas come from a window that starts at `since`.
The "modified" pass is kept for the day the filter works, and it checks every page: the first alpha that is
older than `since` ends the pass (one request), with a note in the run.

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
CURSOR_VERSION = 2      # 1 (no number): the incremental pass was "modified since" over the whole history


def build_passes(cfg: dict[str, Any], mode: str, since: str | None) -> list[dict[str, Any]]:
    passes: list[dict[str, Any]] = []
    if mode == "incremental":
        passes.append({"name": "new", "filters": {}, "descending": True, "max_rows": None, "start": since})
        if cfg.get("include_modified", True):
            passes.append({"name": "modified", "filters": {"dateModified>": since}, "descending": True, "max_rows": None,
                           "modified_since": since, "end": since})     # created before `since`: the rest is in "new"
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
            return (f"incremental: alphas created since {since} (+ hidden, + older ones the platform reports as "
                    f"modified), date-windowed; ~{spp:.0f} s per page of {page}")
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
        if cursor is not None and cursor.get("mode") == "incremental" and cursor.get("v") != CURSOR_VERSION:
            # a run of the older code that was stopped half way through the whole history: its position means
            # nothing to the passes of today. Start the incremental run again; it is short now.
            self.ctx.echo("alphas: the saved position is from the older, slow incremental sync; starting a short one")
            cursor = None
        if cursor is None:
            mode, since = self._mode()
            cursor = {"mode": mode, "since": since, "v": CURSOR_VERSION, "pass": 0, "pass_rows": 0}
            first = build_passes(self.cfg, mode, since)
            cursor.update(self._window(first[0], start, end) if first else initial_cursor(start, end))
        meta = {"mode": cursor["mode"], "since": cursor.get("since"), "v": cursor.get("v")}
        passes = build_passes(self.cfg, meta["mode"], meta["since"])
        self.ctx.echo(f"alphas: {meta['mode']}" + (f" since {meta['since']}" if meta["since"] else "")
                      + f", passes: {', '.join(p['name'] for p in passes)}")
        page_size = int(self.cfg.get("page_size", 100))
        started = time.monotonic()

        while cursor["pass"] < len(passes):
            index = cursor["pass"]
            p = passes[index]

            def next_pass() -> dict[str, Any]:
                window = self._window(passes[index + 1], start, end) if index + 1 < len(passes) else initial_cursor(start, end)
                return {**meta, "pass": index + 1, "pass_rows": 0, **window}

            walker = AlphaWalker(self.ctx.client, page_size, int(self.cfg.get("window_cap", 1000)), p["descending"],
                                 workers=int(self.cfg.get("workers", 3)))
            for page in walker.pages(p["filters"], cursor):
                raw_rel = self.archive_page(run, page.body, page.response)
                if page.truncated:
                    run.notes.append(f"{p['name']} window {page.window} capped: {page.window_count} alphas in 1 s")
                # Items on a split page come back again from the smaller window; count them once.
                pass_rows = cursor["pass_rows"] + (0 if page.split else len(page.items))
                pass_done = page.cursor is None or (p["max_rows"] is not None and pass_rows >= p["max_rows"])
                if p.get("modified_since") and self._filter_ignored(page.items, p["modified_since"]):
                    run.notes.append("the platform did not apply the dateModified filter: older alphas that changed "
                                     "were not read again (new, submitted and hidden alphas are complete)")
                    self.ctx.echo("  alphas [modified] skipped: the platform ignored the dateModified filter")
                    page.items.clear()          # nothing of this page is news; the pass ends here
                    pass_done = True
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

    @staticmethod
    def _window(p: dict[str, Any], start: datetime, end: datetime) -> dict[str, Any]:
        """The dateCreated window a pass starts with: the whole history, or the pass's own start or end."""
        try:
            begin = max(datetime.fromisoformat(p["start"]), start) if p.get("start") else start
            finish = min(datetime.fromisoformat(p["end"]), end) if p.get("end") else end
        except ValueError:
            return initial_cursor(start, end)
        return initial_cursor(begin, finish) if begin < finish else initial_cursor(start, end)

    @staticmethod
    def _filter_ignored(items: list[dict[str, Any]], since: str) -> bool:
        """An alpha last modified well before `since` came back from a "modified since" request."""
        try:
            floor = datetime.fromisoformat(since) - timedelta(hours=1)
        except ValueError:
            return False
        for item in items:
            try:
                if datetime.fromisoformat(str(item.get("dateModified"))) < floor:
                    return True
            except ValueError:
                continue
        return False

    def _progress(self, run: Run, p: dict[str, Any], pass_rows: int, page_size: int, started: float) -> None:
        rate = (time.monotonic() - started) / max(run.page, 1)
        text = f"  alphas [{p['name']}] {pass_rows:,} rows, {run.page} pages, {rate:.1f} s/page"
        if p["max_rows"]:
            left = max(p["max_rows"] - pass_rows, 0) / page_size * rate
            text += f", ~{left / 60:.0f} min left in this pass"
        self.ctx.echo(text)
