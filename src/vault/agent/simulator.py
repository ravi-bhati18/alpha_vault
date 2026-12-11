"""Simulation pool: several multi-simulations in flight, polled round-robin from one thread.

Flow (BRAIN API docs + ace_lib): POST /simulations with one object or a list of 2..10 ->
201 + Location; GET Location until it stops sending Retry-After; a multi-simulation then lists
`children`, each child gives its `alpha` id; GET /alphas/<id> returns stats and checks.

The pool never blocks on one simulation: every poll is a single request and the next poll time
is remembered, so slots stay busy. HTTP 429 on POST means "too many simulations": the pool
backs off and lowers its own concurrency to what the platform accepted. That lower limit is not kept
forever: after a quiet while one more slot is tried again (it used to stay at 2 or 3 for the rest of a run
after a single refusal). A job may weigh more than one slot (BRAIN: a GLB alpha takes two).
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.parse import urlsplit

import requests

from vault.client.brain import ApiError, BrainClient, RetryExhaustedError
from vault.client.throttle import parse_retry_after

logger = logging.getLogger(__name__)

BAD_STATUSES = {"ERROR", "FAIL", "TIMEOUT", "CANCELLED"}
# Learn page "Understanding simulation limits": sent with the response to POST /simulations.
QUOTA_HEADERS = ("x-ratelimit-limit", "x-ratelimit-remaining", "x-ratelimit-reset")


@dataclass
class SimJob:
    location: str
    cand_ids: list[int]
    payloads: list[dict[str, Any]]
    posted_at: float
    next_poll_at: float
    errors: int = 0
    weight: int = 1       # slots it takes on the platform
    free: bool = False    # every alpha in it uses only Alphas = 0 fields (not counted in the daily limit)


@dataclass
class SimResult:
    cand_id: int
    alpha: dict[str, Any] | None = None
    error: str | None = None
    batch: bool = False   # failed because its multi-simulation failed as a whole, not on its own
    detail: str | None = None   # what BRAIN returned for a failed simulation (compact JSON)


@dataclass
class SubmitOutcome:
    ok: bool
    busy: bool = False
    error: str | None = None  # set when the platform rejected the batch itself
    headers: dict[str, str] | None = None   # the platform's daily-limit headers, when it sent them
    exhausted: bool = False                 # refused because the daily limit is used up


def failure_text(sim: dict[str, Any]) -> tuple[str, str]:
    """(message, detail) for a failed simulation. BRAIN usually puts the reason in `message`, sometimes in
    another field or only in `location`; the whole body is kept so an empty message can still be explained."""
    status = str(sim.get("status") or "unknown")
    message = sim.get("message")
    if not message:
        for key in ("error", "detail", "reason", "errors"):
            if sim.get(key):
                message = sim[key] if isinstance(sim[key], str) else json.dumps(sim[key])
                break
    location = sim.get("location")
    if message and isinstance(location, dict) and location.get("property"):
        message = f"{message} [{location.get('property')} line {location.get('line')}]"
    compact = {k: v for k, v in sim.items() if k not in ("settings", "regular", "selection", "combo") and v not in (None, "", [], {})}
    return str(message or f"simulation status {status}"), json.dumps(compact, default=str)[:3000]


def _match_key(regular: Any, settings: dict[str, Any]) -> tuple:
    code = regular.get("code") if isinstance(regular, dict) else regular
    return ("".join(str(code or "").split()), settings.get("universe"), settings.get("neutralization"),
            settings.get("decay"), settings.get("truncation"))


class SimulationPool:
    def __init__(self, client: BrainClient, conn: sqlite3.Connection, max_concurrent: int = 5,
                 poll_seconds: float = 6.0, timeout_minutes: float = 60.0,
                 clock: Callable[[], float] = time.monotonic, now_iso: Callable[[], str] | None = None,
                 table: str = "agent_sims"):
        assert table in ("agent_sims", "super_sims")
        self.table = table
        self.client = client
        self.conn = conn
        self.max_concurrent = max_concurrent
        self.learned_limit: int | None = None   # set when the platform refuses more simulations
        self.poll_seconds = poll_seconds
        self.timeout_seconds = timeout_minutes * 60
        self.clock = clock
        self.now_iso = now_iso or (lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        self.active: list[SimJob] = []
        self.backoff_until = 0.0
        self.recover_seconds = 600.0            # a learned limit is tried one slot higher after this long without a refusal
        self._refused_at = -1e18
        self._raised_at = -1e18

    # -- capacity ----------------------------------------------------------------------------

    @property
    def limit(self) -> int:
        return min(self.max_concurrent, self.learned_limit) if self.learned_limit else self.max_concurrent

    def used(self, free: bool | None = None) -> int:
        """Slots in use (all, or only the free / only the counted jobs)."""
        return sum(j.weight for j in self.active if free is None or j.free == free)

    def has_slot(self, weight: int = 1) -> bool:
        self._recover_limit()
        return self.used() + weight <= max(self.limit, weight) and self.clock() >= self.backoff_until

    def _recover_limit(self) -> None:
        """One refusal must not cap the rest of the run: when the learned limit has held for a while and is
        fully used, allow one more slot. The platform says no again if it really is the limit."""
        if not self.learned_limit:
            return
        now = self.clock()
        if self.learned_limit < self.max_concurrent and self.used() >= self.learned_limit \
                and now - max(self._refused_at, self._raised_at) >= self.recover_seconds:
            self.learned_limit += 1
            self._raised_at = now
            logger.info("No refusal for %d s: trying %d simulations at once again", int(self.recover_seconds), self.learned_limit)
        if self.learned_limit >= self.max_concurrent:
            self.learned_limit = None            # back at the configured number of slots

    # -- submit ------------------------------------------------------------------------------

    def submit(self, cand_ids: list[int], payloads: list[dict[str, Any]], weight: int = 1,
               free: bool = False) -> SubmitOutcome:
        body: Any = payloads[0] if len(payloads) == 1 else payloads
        try:
            resp = self.client.send_once("POST", "/simulations", json=body)
        except (requests.ConnectionError, requests.Timeout) as exc:
            self.backoff_until = self.clock() + 30
            logger.warning("POST /simulations network error: %s", type(exc).__name__)
            return SubmitOutcome(ok=False, busy=True)

        status = resp.status_code
        quota = {k: resp.headers[k] for k in QUOTA_HEADERS if k in resp.headers} or None
        if status == 201 and resp.headers.get("Location"):
            location = urlsplit(resp.headers["Location"]).path
            job = SimJob(location, list(cand_ids), list(payloads), self.clock(), self.clock() + self.poll_seconds,
                         weight=max(1, weight), free=free)
            self.active.append(job)
            self.conn.execute(f"INSERT OR REPLACE INTO {self.table}(location, cand_ids_json, posted_at) VALUES (?, ?, ?)",
                              (location, json.dumps(cand_ids), self.now_iso()))
            return SubmitOutcome(ok=True, headers=quota)
        if status == 429 or status >= 500:
            wait = parse_retry_after(resp.headers.get("Retry-After")) or 30.0
            self.backoff_until = self.clock() + min(wait, 300)
            # Refused with nothing left for today: that is the daily limit, not the number of slots.
            exhausted = status == 429 and str((quota or {}).get("x-ratelimit-remaining", "")).strip() == "0"
            if status == 429 and self.active and not exhausted:
                # The platform is full with what we already run: remember that as the real limit.
                self.learned_limit = max(1, self.used())
                self._refused_at = self.clock()
                logger.info("Platform accepts %d simulations at once; adapting", self.learned_limit)
            return SubmitOutcome(ok=False, busy=True, headers=quota, exhausted=exhausted)
        return SubmitOutcome(ok=False, error=f"HTTP {status}: {resp.text[:300]}", headers=quota)

    def recover(self) -> int:
        """Reload simulations a previous agent process left in flight."""
        rows = self.conn.execute(f"SELECT location, cand_ids_json FROM {self.table}").fetchall()
        for row in rows:
            self.active.append(SimJob(row[0], json.loads(row[1]), [], self.clock(), self.clock()))
        return len(rows)

    # -- poll --------------------------------------------------------------------------------

    def poll(self) -> list[SimResult]:
        results: list[SimResult] = []
        now = self.clock()
        for job in list(self.active):
            if now < job.next_poll_at:
                continue
            if now - job.posted_at > self.timeout_seconds:
                results += self._finish(job, [SimResult(c, error="simulation timed out", batch=len(job.cand_ids) > 1)
                                              for c in job.cand_ids])
                continue
            try:
                resp = self.client.send_once("GET", job.location)
            except (requests.ConnectionError, requests.Timeout):
                job.errors += 1
                job.next_poll_at = self.clock() + min(120, self.poll_seconds * 2 ** min(job.errors, 5))
                continue
            retry_after = parse_retry_after(resp.headers.get("Retry-After"))
            if resp.status_code == 200 and retry_after:
                job.next_poll_at = self.clock() + max(retry_after, self.poll_seconds)
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                job.errors += 1
                job.next_poll_at = self.clock() + min(120, (retry_after or self.poll_seconds) * 2 ** min(job.errors, 4))
                continue
            if resp.status_code != 200:
                # the whole job was lost on the platform: its alphas are tried again in smaller batches
                results += self._finish(job, [SimResult(c, error=f"progress HTTP {resp.status_code}: {resp.text[:200]}",
                                                        batch=len(job.cand_ids) > 1) for c in job.cand_ids])
                continue
            results += self._finish(job, self._collect(job, resp.json()))
        return results

    def _finish(self, job: SimJob, results: list[SimResult]) -> list[SimResult]:
        self.active.remove(job)
        self.conn.execute(f"DELETE FROM {self.table} WHERE location = ?", (job.location,))
        return results

    def _collect(self, job: SimJob, body: dict[str, Any]) -> list[SimResult]:
        children = body.get("children")
        if not children:  # single simulation, or a multi-simulation that failed as a whole
            if len(job.cand_ids) == 1:
                return [self._result(job.cand_ids[0], body)]
            message, detail = failure_text(body)
            return [SimResult(c, error=message, batch=True, detail=detail) for c in job.cand_ids]

        child_bodies = []
        for child in children:
            try:
                child_bodies.append(self.client.request("GET", f"/simulations/{child}").json())
            except RetryExhaustedError:
                raise  # network down: keep the job and collect it again later
            except ApiError as exc:
                child_bodies.append({"status": "ERROR", "message": str(exc)})

        # Match children to candidates by expression + settings; fall back to position.
        payload_by_id = dict(zip(job.cand_ids, job.payloads))  # empty for a recovered job
        unmatched = list(job.cand_ids)
        results = []
        for child in child_bodies:
            key = _match_key(child.get("regular"), child.get("settings") or {})
            cand_id = next((c for c in unmatched if c in payload_by_id and _match_key(
                payload_by_id[c].get("regular"), payload_by_id[c].get("settings") or {}) == key), None)
            if cand_id is None and unmatched:
                cand_id = unmatched[0]
            if cand_id is None:
                continue
            unmatched.remove(cand_id)
            results.append(self._result(cand_id, child))
        results += [SimResult(c, error="no result returned for this alpha", batch=True) for c in unmatched]
        # In a multi-simulation, a child cancelled or failed without a message of its own was stopped by
        # a sibling's error or by the batch as a whole: it is retried in a smaller batch.
        for r in results:
            if r.error and r.error.startswith("simulation status"):
                r.batch = True
        return results

    def _result(self, cand_id: int, sim: dict[str, Any]) -> SimResult:
        status = str(sim.get("status") or "")
        alpha_id = sim.get("alpha")
        if status in BAD_STATUSES or not alpha_id:
            message, detail = failure_text(sim)
            return SimResult(cand_id, error=message, detail=detail)
        try:
            alpha = self.client.request("GET", f"/alphas/{alpha_id}").json()
        except RetryExhaustedError:
            raise
        except ApiError as exc:
            return SimResult(cand_id, error=f"alpha {alpha_id} not readable: {exc}")
        # A Region Agnostic simulation (region ALL) gives a parent alpha without statistics of its own and one child
        # alpha per region (Learn page "Region Agnostic Alpha"): the results are on the children.
        children = alpha.get("children") if isinstance(alpha, dict) else None
        if isinstance(children, list) and children and (str(alpha.get("type") or "").startswith("RA") or not alpha.get("is")):
            read = []
            for child in children[:8]:
                child_id = child.get("id") if isinstance(child, dict) else child
                try:
                    read.append(self.client.request("GET", f"/alphas/{child_id}").json())
                except RetryExhaustedError:
                    raise
                except ApiError as exc:
                    logger.warning("child alpha of a region-agnostic simulation not readable: %s", exc)
            alpha["_ra_children"] = read
        return SimResult(cand_id, alpha=alpha)
