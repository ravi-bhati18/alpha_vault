"""Scheduler: which work gets a simulation slot, and how the queues are kept full.

Two limits bind the agent, and they are different things:

- the daily limit: 5,000 simulations a day that count (announcement of 2026-11-17: a simulation whose alpha
  uses only data fields with Alphas = 0 does not count);
- the slots: at most 8 simulations at once, a GLB alpha taking two (same announcement). In practice the
  platform often accepted fewer.

Measured on 16 Nov - 3 Dec 2026: between 700 and 1,100 of the daily limit stayed unused on a full day, the
queue ran empty for hours under a narrow research focus, and no free simulation ever ran.

What the scheduler does on every loop:

1. Pace. From the simulations one slot finished per hour (measured over the last hours) and the hours left
   until the reset, it works out how many slots the counted work needs to use the limit up in time
   (`scheduler.paid_finish_by` of the time left, so that an expired login later in the day costs less).
2. Slots. Counted work gets what it needs and at least `scheduler.min_paid_share` of the slots; the rest runs
   free simulations. Behind pace: every slot runs counted work. Limit used up, or nothing counted to run:
   every slot runs free simulations. So a slot is only ever empty when there is nothing left to simulate.
3. Queues. The other lanes fill first (research, style, nuggets). The explorer then brings the counted
   queue up to its low-water mark and takes its guaranteed share of the day (`explorer.paid_share`), and keeps
   a queue of free first looks ready.
4. Free list. "Alphas = 0" is only trusted from a data-field download of that universe that is recent
   enough; when it is not, the download is started in the background, one universe at a time.

Inside a slot the order is always by priority (research and its follow-ups first, then finalists'
neighbours, signals, the explorer's share, the style lane, plain first looks).
"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
from collections import Counter
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from vault.agent.engine import Engine

logger = logging.getLogger(__name__)


class Scheduler:
    def __init__(self, engine: "Engine"):
        self.e = engine
        self.conn = engine.conn
        self._plan: dict[str, Any] | None = None
        self._plan_at = -1e18
        self._rate: tuple[float, float, str] | None = None
        self._topped_at = -1e18
        self._refresh_at = -1e18
        self.added: Counter = Counter()          # what the top-ups of this run queued
        self.shifts = 0                          # times a slot went to free work because nothing counted could run
        self.refresh_note: str | None = None
        self._lists: tuple[float, dict[str, Any]] | None = None

    def c(self, key: str, default: Any) -> Any:
        return self.e.c(f"scheduler.{key}", default)

    def enabled(self) -> bool:
        return bool(self.c("enabled", False)) and self.e.regular

    # -- pace ----------------------------------------------------------------------------------------

    def rate(self) -> tuple[float, str]:
        """Simulations one slot finishes per hour: measured over the last hours, else the configured guess."""
        now = self.e.clock()
        if self._rate and now - self._rate[0] < 300:
            return self._rate[1], self._rate[2]
        since = (self.e.now() - timedelta(hours=float(self.c("rate_window_hours", 6)))).isoformat(timespec="seconds")
        # One row per multi-simulation: how many of its alphas finished, and how long it held its slots.
        size = max(1, int(self.e.c("simulation.batch_size", 10)))
        batches: list[tuple[int, float, int]] = []
        for batch_id, region, rows, done, seconds in self.conn.execute(
                "SELECT batch_id, region, COUNT(*), SUM(status = 'done'), "
                "MAX((julianday(finished_at) - julianday(submitted_at)) * 86400.0) FROM agent_candidates "
                "WHERE status IN ('done', 'failed') AND submitted_at IS NOT NULL AND finished_at >= ? "
                "GROUP BY batch_id, submitted_at, region", (since,)):
            if not seconds or seconds <= 5:
                continue
            # Rows from before batches had an id: batches started in the same second look like one, so the
            # slots are counted from the size. A GLB batch holds two slots.
            slots = (1 if batch_id is not None else -(-rows // size)) * self.slot_weight(region)
            batches.append((int(done or 0), float(seconds), slots))
        value, source = float(self.c("default_sims_per_slot_hour", 40)), "default"
        if sum(n for n, _, _ in batches) >= 30:
            # A batch that sat through an expired login took hours and says nothing about the platform's speed
            # (measured: 8-alpha batches of 145 s in USA, 330 s in ASI, and a tail of several hours).
            middle = sorted(seconds for _, seconds, _ in batches)[len(batches) // 2]
            kept = [b for b in batches if b[1] <= 4 * middle]
            total = sum(seconds * slots for _, seconds, slots in kept)
            if total > 0:
                value, source = min(max(sum(n for n, _, _ in kept) * 3600.0 / total, 3.0), 900.0), "measured"
        self._rate = (now, value, source)
        return value, source

    def hours_left(self) -> float:
        """Hours until the daily limit resets: the platform's own number when it sent one, else the clock."""
        header, age = self.e.quota.header, self.e.quota.header_age()
        if header and age is not None:
            reset = header.get("reset")
            if isinstance(reset, (int, float)) and 0 < reset <= 86400 and age < reset:
                return (reset - age) / 3600.0
        return self.e.lanes.day_left_fraction() * 24.0

    def slot_weight(self, region: str) -> int:
        weights = self.e.c("simulation.slot_weights", {}) or {}
        try:
            if str(region).upper() == "ALL" and "ALL" not in weights:
                # A Region Agnostic simulation runs one child per region (USA, EUR, ASI, GLB) and takes the sum of
                # their slots (Learn page "Region Agnostic Alpha", Quota Management).
                return 3 + max(1, int(weights.get("GLB", 1)))
            return max(1, int(weights.get(str(region).upper(), 1)))
        except (TypeError, ValueError, AttributeError):
            return 1

    def plan(self, fresh: bool = False) -> dict[str, Any]:
        now = self.e.clock()
        if not fresh and self._plan is not None and now - self._plan_at < float(self.c("plan_seconds", 3)):
            return self._plan
        e = self.e
        limit = max(int(e.pool.limit), 1)
        paid_left = max(0, e.quota_left())
        # A free first look never takes a counted slot (it has its own slots and its own daily cap), so the
        # work a 'main' slot can run is everything else.
        row = self.conn.execute(
            "SELECT COALESCE(SUM(free = 0), 0), COALESCE(SUM(free = 1), 0), "
            "COALESCE(SUM(NOT (free = 1 AND COALESCE(lane, '') = 'explore')), 0) FROM agent_candidates "
            "WHERE status = 'queued'").fetchone()
        paid_queued, free_queued, main_queued = int(row[0]), int(row[1]), int(row[2])
        free_ready = sum(e.free_keys().values())
        rate, source = self.rate()
        hours = self.hours_left()
        finish_by = min(max(float(self.c("paid_finish_by", 0.75)), 0.1), 1.0)
        per_slot = rate * hours * finish_by
        needed = limit if per_slot <= 0 else int(math.ceil(paid_left / per_slot))
        if paid_left <= 0:
            paid_slots, state = 0, "daily limit used"
        elif main_queued <= 0:
            paid_slots, state = 0, "nothing counted is queued"
        elif needed >= limit:
            paid_slots, state = limit, "behind"
        else:
            floor = int(math.ceil(float(self.c("min_paid_share", 0.5)) * limit))
            keep = max(0, int(self.c("min_free_slots", 1)))
            paid_slots = max(needed, min(max(floor, needed), limit - keep))
            state = "on pace"
        free_slots = (limit - paid_slots) if free_ready > 0 else 0
        self._plan = {
            "state": state, "limit": limit, "paid_slots": paid_slots, "free_slots": free_slots,
            "needed_slots": min(needed, 99), "paid_left": paid_left, "paid_queued": paid_queued,
            "main_queued": main_queued, "free_queued": free_queued, "free_ready": free_ready,
            "rate": round(rate, 1), "rate_source": source,
            "hours_left": round(hours, 2), "capacity": int(rate * hours * limit),
        }
        self._plan_at = now
        return self._plan

    def next_kind(self, skip: set[str] | frozenset[str] = frozenset()) -> str | None:
        """What the next free slot runs: 'main' (by priority, counted work included), 'free' (only simulations
        the platform does not count), or None."""
        p = self.plan()
        free_ok = p["free_ready"] > 0 and "free" not in skip
        main_ok = p["paid_left"] > 0 and p["main_queued"] > 0 and "main" not in skip
        if free_ok and self.e.pool.used(free=True) < p["free_slots"]:
            return "free"
        if main_ok:
            return "main"
        if free_ok:
            if p["free_slots"] <= self.e.pool.used(free=True):
                self.shifts += 1           # a slot counted work could not use
            return "free"
        return None

    def invalidate(self) -> None:
        self._plan = None

    # -- keeping the queues full -----------------------------------------------------------------------

    def explore_due(self, paid_left: int) -> int:
        """Counted first looks the explorer is still owed today (its share, pro rata to the day so far)."""
        e = self.e
        share = float(e.c("explorer.paid_share", 0.25))
        if share <= 0:
            return 0
        cap = int(e.c("quota.simulations_per_day", 5000))
        elapsed = 1.0 - e.lanes.day_left_fraction()
        got = self.conn.execute(
            "SELECT COUNT(*) FROM agent_candidates WHERE lane = 'explore' AND free = 0 AND (sim_day = ? OR "
            "(status = 'queued' AND sim_day IS NULL))", (e.today(),)).fetchone()[0]
        ahead = int(e.c("simulation.batch_size", 10)) * 2          # a little ahead of the clock, so it never waits
        return max(0, min(int(share * cap * elapsed) + ahead - got, paid_left))

    def top_up(self) -> int:
        e = self.e
        added = e.lanes.fill()
        explorer = e.explorer
        if not explorer.enabled():
            return added
        now = e.clock()
        if now - self._topped_at < float(self.c("top_up_seconds", 20)):
            return added
        self._topped_at = now
        batch, limit = int(e.c("simulation.batch_size", 10)), max(int(e.pool.limit), 1)
        row = self.conn.execute("SELECT COALESCE(SUM(free = 0), 0), COALESCE(SUM(free = 1), 0) FROM agent_candidates "
                                "WHERE status = 'queued'").fetchone()
        paid_queued, free_queued = int(row[0]), int(row[1])
        budget = None if e.max_sims is None else max(0, e.max_sims - e.submitted - paid_queued - free_queued)
        chunk = int(explorer.c("batch", 60))

        paid_left = e.quota_left()
        room = paid_left - paid_queued - e.lanes.research_reserve()
        got_paid = 0
        if room > 0:
            low_water = batch * limit * int(self.c("low_water_batches", 3))
            due = self.explore_due(paid_left)
            want = max(low_water - paid_queued, due)
            want = min(want, room, chunk, budget if budget is not None else want)
            if want > 0:
                got_paid = explorer.fill(want, boost=due > 0)
                self.added["explore"] += got_paid
                if budget is not None:
                    budget -= got_paid

        got_free = 0
        if e.platform.free_enabled():
            keep = batch * limit * int(self.c("free_queue_batches", 2))
            want = min(keep - free_queued, chunk, budget if budget is not None else chunk)
            if want > 0:
                got_free = explorer.fill(want, free_only=True)
                self.added["explore_free"] += got_free
        if got_paid or got_free:
            self.invalidate()
            e.event("info", f"explorer: queued {got_paid} first looks at untouched data fields"
                            + (f" and {got_free} free ones (fields with 0 alphas on the platform)" if got_free else ""))
        self.maybe_refresh_free_list()
        return added + got_paid + got_free

    # -- the free list ---------------------------------------------------------------------------------

    def refresh_keys(self) -> list[tuple[str, int, str]]:
        keys = [(t.combo.region, t.combo.delay, t.combo.universe) for t in self.e.targets]
        for text in sorted(self.e.explorer.scout_keys()):
            region, delay, universe = text.split("|")
            keys.append((region, int(delay), universe))
        return list(dict.fromkeys(keys))

    def needs_flags(self, key: tuple[str, int, str]) -> bool:
        """Only under-utilised fields are wanted in this market (my switch, or a theme I follow) and its data fields
        were never downloaded since BRAIN sends the Underutilized flag. Once downloaded the answer is no for good,
        also where BRAIN flags nothing (it says DEU and GBR are such regions)."""
        e = self.e
        if not (bool(e.c("scope.underutilized_only", False)) or e.overlay().under_only(key[0], key[1])):
            return False
        try:
            row = e.conn.execute("SELECT COUNT(*), SUM(underutilized IS NOT NULL) FROM datafields WHERE region = ? AND delay = ? "
                                 "AND universe = ?", key).fetchone()
        except sqlite3.OperationalError:
            return False
        return bool(row[0]) and not int(row[1] or 0)

    def maybe_refresh_free_list(self) -> str | None:
        """Start a background download of one universe's data fields when its "Alphas = 0" numbers are too
        old to trust. Returns the universe it started for."""
        e = self.e
        if e._fixed_config is not None or not e.platform.free_enabled() or not e.c("quota.free_auto_refresh", True):
            return None
        now = e.clock()
        if now - self._refresh_at < 600:
            return None
        self._refresh_at = now
        try:
            state = json.loads(e.get_state("free_refresh", "{}") or "{}")
        except ValueError:
            state = {}
        if not isinstance(state, dict):
            state = {}

        def hours_since(stamp: str | None) -> float:
            try:
                return (e.now() - datetime.fromisoformat(str(stamp))).total_seconds() / 3600.0
            except (TypeError, ValueError):
                return 1e9

        if state and min(hours_since(s) for s in state.values()) < float(e.c("quota.free_refresh_gap_hours", 3)):
            return None                  # one download at a time
        fresh_enough = float(e.c("quota.free_fresh_share", 0.9))
        for key in self.refresh_keys():
            info = e.platform.free_list_info(*key)
            text = f"{key[0]}|{key[1]}|{key[2]}"
            flags = self.needs_flags(key)
            if not info["fields"] or (info["fresh_share"] >= fresh_enough and not flags):
                continue
            if hours_since(state.get(text)) < float(e.c("quota.free_refresh_retry_hours", 6)):
                continue
            state[text] = e.now_iso()
            e.set_state("free_refresh", json.dumps(state))
            self._spawn(key)
            self.refresh_note = f"{text} started {state[text]}"
            e.event("info", (f"under-utilised fields: the vault has no Underutilized flags for {key[0]} delay {key[1]} {key[2]} yet"
                             if flags else
                             f"free list: the Alphas = 0 numbers of {key[0]} delay {key[1]} {key[2]} are too old to trust "
                             f"({info['fresh']:,} of {info['fields']:,} fields current)")
                    + "; downloading its data fields again in the background (log: logs/free_refresh.log)")
            return text
        return None

    def _spawn(self, key: tuple[str, int, str]) -> None:
        import subprocess
        import sys
        from vault.config import PROJECT_ROOT
        logs = PROJECT_ROOT / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        flags = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW) if os.name == "nt" else 0
        with open(logs / "free_refresh.log", "a", encoding="utf-8") as out:
            subprocess.Popen([sys.executable, "-m", "vault.cli", "sync", "datafields", "--only",
                              f"{key[0]}:{key[1]}:{key[2]}", "--full", "--background"], cwd=str(PROJECT_ROOT),
                             stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=flags)

    # -- for the dashboard -----------------------------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        p = dict(self.plan())
        pool = self.e.pool
        now = self.e.clock()
        if self._lists is None or now - self._lists[0] >= 300:        # a count over a universe's fields: not every loop
            free_lists = {}
            if self.e.platform.free_enabled():
                for key in self.refresh_keys():
                    free_lists[f"{key[0]}|{key[1]}|{key[2]}"] = self.e.platform.free_list_info(*key)
            self._lists = (now, free_lists)
        free_lists = self._lists[1]
        return {**p, "enabled": self.enabled(), "running_paid": pool.used(free=False), "running_free": pool.used(free=True),
                "learned_limit": pool.learned_limit, "max_concurrent": pool.max_concurrent,
                "queued_this_run": dict(self.added), "idle_shifts": self.shifts, "free_lists": free_lists,
                "free_refresh": self.refresh_note}
