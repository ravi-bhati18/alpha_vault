"""Walk /users/self/alphas by dateCreated windows so no query passes the offset cap.

Verified behaviour (docs/phase1_findings.md): offsets up to 1,000 work, `count` is exact below
10,000, `dateCreated>` / `dateCreated<` are both inclusive, max page size is 100.

A window whose first page reports more than `window_cap` alphas is halved (down to 1 second).
Because both bounds are inclusive, the halves share their middle second: no gaps, and the
duplicate rows are absorbed by upserts. The cursor after every page is JSON-serialisable, so a
caller that saves it together with the page's rows can resume exactly after Ctrl+C.

Speed: a 100-alpha page takes 5-9 s on the server, so with `workers` > 1 the remaining pages
of a window are requested in parallel (the shared throttle still enforces the rate limit).
Pages are yielded in order, so resume semantics are unchanged.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator

import requests

from vault.client.brain import BrainClient

logger = logging.getLogger(__name__)

ALPHAS_PATH = "/users/self/alphas"
# Bounds are sent with a fixed offset: the server requires a timezone and this form is proven to work.
QUERY_TZ = timezone(timedelta(hours=-5))


def fmt(dt: datetime) -> str:
    return dt.astimezone(QUERY_TZ).isoformat(timespec="seconds")


def parse(value: str) -> datetime:
    return datetime.fromisoformat(value)


def initial_cursor(start: datetime, end: datetime) -> dict[str, Any]:
    return {"pending": [[fmt(start), fmt(end)]], "offset": 0}


@dataclass
class Page:
    items: list[dict[str, Any]]
    body: Any
    response: requests.Response
    cursor: dict[str, Any] | None  # None once every window is finished
    window: tuple[str, str]
    window_count: int
    truncated: bool = False  # window still above the cap at 1-second width
    split: bool = False      # window was halved; these items will be fetched again from a half


class AlphaWalker:
    """`descending=True` walks newest first: windows are split with the later half first and
    each window is paged with order=-dateCreated."""

    def __init__(self, client: BrainClient, page_size: int = 100, window_cap: int = 1000,
                 descending: bool = False, workers: int = 1):
        self.client = client
        self.page_size = page_size
        self.window_cap = window_cap
        self.descending = descending
        self.workers = max(1, workers)

    def _fetch(self, filters: dict[str, Any], start: str, end: str, offset: int) -> tuple[requests.Response, Any]:
        params = {**filters, "dateCreated>": start, "dateCreated<": end,
                  "order": "-dateCreated" if self.descending else "dateCreated",
                  "limit": self.page_size, "offset": offset}
        resp = self.client.get(ALPHAS_PATH, params)
        return resp, resp.json()

    def pages(self, filters: dict[str, Any], cursor: dict[str, Any]) -> Iterator[Page]:
        pending = [tuple(w) for w in cursor["pending"]]
        offset = int(cursor.get("offset", 0))
        # First pages of the windows that come next, fetched while this window's other pages were. Measured in the
        # public edition (9 Dec 2026, 137,526 alphas): 449 of 1,525 requests were a window's first page, fetched
        # one after another at 5.6 s each, so the sync ran at 17 requests a minute where the server allows 30.
        ahead: dict[tuple[str, str], tuple[requests.Response, Any]] = {}
        while pending:
            start, end = pending[0]
            resp, body = ahead.pop((start, end)) if offset == 0 and (start, end) in ahead \
                else self._fetch(filters, start, end, offset)
            count = int(body.get("count") or 0)
            items = list(body.get("results") or [])
            truncated = False

            if offset == 0 and count > self.window_cap:
                a, b = parse(start), parse(end)
                if (b - a).total_seconds() > 1:
                    mid = a + timedelta(seconds=int((b - a).total_seconds() // 2))
                    halves = [(start, fmt(mid)), (fmt(mid), end)]
                    pending = (halves[::-1] if self.descending else halves) + pending[1:]
                    logger.debug("Window %s..%s has %d alphas, splitting", start, end, count)
                    # The page's items are real alphas; hand them over rather than waste the request.
                    yield Page(items, body, resp, self._cursor(pending, 0), (start, end), count, split=True)
                    continue
                truncated = True
                logger.warning("Window %s..%s still has %d alphas at 1 s width; only %d reachable",
                               start, end, count, self.window_cap)

            limit = min(count, self.window_cap)
            fetched = [(offset, resp, body, items)]
            rest = list(range(offset + len(items), limit, self.page_size)) if len(items) == self.page_size else []
            # asked for only when none of the next windows is here yet, so they are fetched together and not one
            # behind the other (a window that was split leaves its later neighbours waiting in `ahead`)
            nxt = [w for w in pending[1:1 + self.workers] if w not in ahead] if self.workers > 1 else []
            if len(nxt) < min(self.workers, len(pending) - 1):
                nxt = []
            if (rest or nxt) and self.workers > 1:
                jobs = [(start, end, off) for off in rest] + [(w[0], w[1], 0) for w in nxt]
                with ThreadPoolExecutor(max_workers=min(self.workers, len(jobs))) as pool:
                    results = list(pool.map(lambda job: self._fetch(filters, *job), jobs))
                fetched += [(off, r, b, list(b.get("results") or [])) for off, (r, b) in zip(rest, results)]
                ahead.update(zip(nxt, results[len(rest):]))

            for off, r, b, page_items in fetched:
                offset = off + len(page_items)
                # A short page is the end of the window even if `count` said otherwise.
                window_done = len(page_items) < self.page_size or offset >= limit
                if window_done:
                    pending = pending[1:]
                    offset = 0
                yield Page(page_items, b, r, self._cursor(pending, offset), (start, end), count, truncated)
                if window_done:
                    break

    @staticmethod
    def _cursor(pending: list[tuple[str, str]], offset: int) -> dict[str, Any] | None:
        if not pending:
            return None
        return {"pending": [list(w) for w in pending], "offset": offset}


def history_window(history_start: str) -> tuple[datetime, datetime]:
    """From the configured start date to one day in the future (covers clock skew)."""
    start = datetime.fromisoformat(history_start)
    if start.tzinfo is None:
        start = start.replace(tzinfo=QUERY_TZ)
    end = datetime.now(timezone.utc).replace(microsecond=0) + timedelta(days=1)
    return start, end
