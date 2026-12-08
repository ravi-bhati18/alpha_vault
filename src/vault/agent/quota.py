"""Quota book: how much of the daily simulation limit is used, and whether "free" simulations really are free.

What the platform says (the vault's copies of its own pages, nothing here is guessed):

- Learn page "Understanding simulation limits": "All successful simulations are counted, including child
  simulations in multi-simulations". The response to POST /simulations carries `X-Ratelimit-Limit` (the
  daily limit), `X-Ratelimit-Remaining` and `X-Ratelimit-Reset` (seconds until the reset).
- Announcement of 2026-11-17: a simulation does not count when its alpha uses only data fields with
  Alphas = 0 (plus the PV1 support fields).

Two things were wrong before this module existed (measured on 16 Nov - 3 Dec 2026):

- The agent counted every simulation it sent, failed ones and retries included. On 19 Nov it believed 2,725
  were used while the platform counted 1,636. So the agent stopped early on most days.
- Not one free simulation ever ran, so the rule above was never tested against the platform.

So the book counts what the platform counts (finished + still running, never the failed ones), takes the
platform's own remaining number whenever a response carries it, and checks the free rule against that
number: if the platform's count grows by more than the paid simulations can explain while free ones run,
free simulations stop for that universe and a warning is written. Without the header nothing can be
checked, and free simulations stay under a daily cap (`quota.free_unverified_per_day`).
"""

from __future__ import annotations

import json
import logging
from collections import Counter, deque
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Mapping

from vault.storage.db import Transaction

if TYPE_CHECKING:  # pragma: no cover
    from vault.agent.engine import Engine

logger = logging.getLogger(__name__)

Key = tuple[str, int, str]          # region, delay, universe


def key_text(key: Key) -> str:
    return f"{key[0]}|{key[1]}|{key[2]}"


def daily_header(headers: Mapping[str, str] | None, min_limit: int = 500) -> dict[str, int] | None:
    """The daily limit from a POST /simulations response, or None. A small limit is a per-minute limiter
    (those use other header names on BRAIN, but nothing is assumed)."""
    if not headers:
        return None
    try:
        limit = int(str(headers.get("x-ratelimit-limit", "")).strip())
        remaining = int(str(headers.get("x-ratelimit-remaining", "")).strip())
    except (TypeError, ValueError, AttributeError):
        return None
    if limit < min_limit or remaining < 0 or remaining > limit:
        return None
    try:
        reset = int(float(str(headers.get("x-ratelimit-reset", "")).strip()))
    except (TypeError, ValueError):
        reset = -1
    return {"limit": limit, "remaining": remaining, "reset": reset}


class QuotaBook:
    def __init__(self, engine: "Engine"):
        self.e = engine
        self.conn = engine.conn
        self.header: dict[str, Any] | None = None      # the last daily header: limit, remaining, reset, day, clock, at
        self.counts: Counter = Counter()               # paid_posted, paid_ok, free_posted, free_ok (this process, today)
        self.free_by_key: Counter = Counter()          # free simulations finished, per universe (today)
        self.obs: deque[dict[str, Any]] = deque(maxlen=600)
        self.checks: dict[str, dict[str, Any]] = {}    # universe -> {"state": verified | counted, "day", "detail", "until"}
        self.exhausted_day: str | None = None          # the platform refused a simulation: limit reached
        self.done_since_header = 0                     # counted simulations that finished after the last header
        self._day: str | None = None
        self._warned_unverified = False
        self._load()

    def c(self, key: str, default: Any) -> Any:
        return self.e.c(f"quota.{key}", default)

    def _load(self) -> None:
        for name, target in (("quota_platform", "header"), ("free_check", "checks")):
            try:
                row = self.conn.execute("SELECT value FROM agent_state WHERE key = ?", (name,)).fetchone()
                value = json.loads(row[0]) if row and row[0] else None
            except (ValueError, TypeError):
                value = None
            if isinstance(value, dict):
                setattr(self, target, value)
        if self.header is not None:
            self.header["clock"] = None        # a header from an earlier process: its age is told by `at`

    def _roll(self) -> str:
        day = self.e.today()
        if day != self._day:
            self._day = day
            self.counts, self.free_by_key = Counter(), Counter()
            self.obs.clear()
            self._warned_unverified = False
            if self.exhausted_day != day:
                self.exhausted_day = None
        return day

    # -- what the engine reports -----------------------------------------------------------------

    def note_post(self, headers: Mapping[str, str] | None, paid: int, free: int, ok: bool, exhausted: bool = False) -> None:
        """After every POST /simulations: how many counted and free alphas were sent, and the platform's answer."""
        day = self._roll()
        if ok:
            self.counts["paid_posted"] += paid
            self.counts["free_posted"] += free
        if exhausted:
            if self.exhausted_day != day:
                self.e.event("warning", "the platform says the daily simulation limit is reached; simulations that count "
                                        "toward it stop until the reset")
            self.exhausted_day = day
        found = daily_header(headers, int(self.c("header_min_limit", 500)))
        if found is None:
            return
        first = self.header is None or self.header.get("day") != day
        self.header = {**found, "day": day, "clock": self.e.clock(), "at": self.e.now_iso()}
        self.done_since_header = 0
        self.e.set_state("quota_platform", json.dumps({k: v for k, v in self.header.items() if k != "clock"}))
        if first:
            self.e.event("info", f"platform quota: {found['remaining']:,} of {found['limit']:,} simulations left today "
                                 "(from the platform's own response; the agent follows this number)")
        last = self.obs[-1] if self.obs else None
        if last is None or self.e.clock() - last["t"] >= 15:
            self.obs.append({"t": self.e.clock(), "used": found["limit"] - found["remaining"],
                             "pp": self.counts["paid_posted"], "po": self.counts["paid_ok"],
                             "fp": self.counts["free_posted"], "fo": self.counts["free_ok"],
                             "pin": self.e.paid_running(), "keys": dict(self.free_by_key)})

    def note_result(self, free: bool, ok: bool, key: Key) -> None:
        self._roll()
        if not ok:
            return
        self.counts["free_ok" if free else "paid_ok"] += 1
        if free:
            self.free_by_key[key_text(key)] += 1
        else:
            self.done_since_header += 1

    # -- how much is left ------------------------------------------------------------------------

    def header_age(self) -> float | None:
        """Seconds since the platform last told its remaining number, None when it is not from today."""
        h = self.header
        if not h or h.get("day") != self.e.today():
            return None
        if h.get("clock") is not None:
            return max(0.0, self.e.clock() - h["clock"])
        try:
            return max(0.0, (self.e.now() - datetime.fromisoformat(h["at"])).total_seconds())
        except (KeyError, TypeError, ValueError):
            return None

    def platform_left(self) -> int | None:
        """Simulations the platform still accepts today, by its own count. Taken off: the counted ones that
        finished since that number was read (it is only sent with the answer to a POST) and the ones still in
        flight. Whether the platform counts at the start or at the end of a simulation, this never overshoots,
        and it converges on the exact number as they finish."""
        age = self.header_age()
        if age is None or age > float(self.c("header_max_age_minutes", 45)) * 60:
            return None
        return max(0, int(self.header["remaining"]) - self.done_since_header - self.e.paid_running())

    def left(self) -> int:
        """Paid simulations the agent may still start today."""
        self._roll()
        if self.exhausted_day == self.e.today():
            return 0
        mine = int(self.c("simulations_per_day", 5000)) - self.e.sims_today()
        platform = self.platform_left()
        return mine if platform is None else min(mine, platform)

    # -- is "free" really free? --------------------------------------------------------------------

    def suspended(self, key: Key) -> bool:
        check = self.checks.get(key_text(key))
        return bool(check and check.get("state") == "counted" and str(check.get("until") or "") > self.e.now_iso())

    def verified(self, key: Key | None = None) -> bool:
        """True when the platform's own count showed free simulations are not counted (for one universe, or any),
        or when I checked it myself on the platform and said so (`quota.free_checked_by_me`)."""
        if self.c("free_checked_by_me", False):
            return key is None or not self.suspended(key)
        recent = (self.e.now() - timedelta(days=float(self.c("free_verified_days", 7)))).date().isoformat()
        states = [self.checks.get(key_text(key))] if key is not None else list(self.checks.values())
        return any(s and s.get("state") == "verified" and str(s.get("day") or "") >= recent for s in states)

    def free_allowance(self, key: Key) -> int:
        """Free simulations that may still be started today in this universe."""
        if self.suspended(key):
            return 0
        left = int(self.c("free_max_per_day", 5000)) - self.e.free_today()
        if not self.verified(key):       # not yet checked against the platform's count in this universe
            left = min(left, int(self.c("free_unverified_per_day", 1000)) - self.e.free_today(key))
        return max(0, left)

    def verify(self) -> str | None:
        """Compare the platform's count with what was sent. Returns 'counted' / 'verified' when a window decides."""
        if len(self.obs) < 2:
            return None
        now = self.obs[-1]
        window = float(self.c("free_verify_window_minutes", 30)) * 60
        old = next((o for o in self.obs if now["t"] - o["t"] <= window), now)
        if old is now or now["t"] - old["t"] < 60:
            return None
        used = now["used"] - old["used"]
        paid_posted, paid_ok = now["pp"] - old["pp"], now["po"] - old["po"]
        free_posted, free_ok = now["fp"] - old["fp"], now["fo"] - old["fo"]
        activity = min(free_posted, free_ok)          # free simulations both sent and finished inside the window
        if activity < int(self.c("free_verify_min", 12)) or used < 0:
            return None
        margin = max(8.0, 0.25 * activity)
        keys = [k for k, n in now["keys"].items() if n - old["keys"].get(k, 0) > 0]
        day = self.e.today()
        # Most the paid simulations can explain, whenever the platform counts them: all sent in the window
        # plus all that were already running when it began.
        excess = used - (paid_posted + old["pin"])
        # Simulations I run by hand on the website raise the platform's count too. Free ones are only blamed
        # when the unexplained part is of the size of the free simulations themselves.
        if excess >= margin and excess >= float(self.c("free_counted_share", 0.6)) * activity:
            primary = {key_text((t.combo.region, t.combo.delay, t.combo.universe)) for t in self.e.targets}
            scouts = [k for k in keys if k not in primary]
            blamed = scouts or keys          # an extra universe is the likelier cause: stop those first
            detail = (f"platform count rose by {used} while {paid_posted} counted simulations were sent "
                      f"({old['pin']} were running) and {free_ok} free ones finished")
            hours = float(self.c("free_suspend_hours", 12))
            longest = ""
            with Transaction(self.conn):
                for k in blamed:
                    strikes = int((self.checks.get(k) or {}).get("strikes") or 0) + 1      # each time: twice as long
                    until = (self.e.now() + timedelta(hours=min(hours * 2 ** (strikes - 1), 96))).isoformat(timespec="seconds")
                    longest = max(longest, until)
                    self.checks[k] = {"state": "counted", "day": day, "until": until, "detail": detail, "strikes": strikes}
                self.e.set_state("free_check", json.dumps(self.checks))
                self.e.event("warning", "free simulations look COUNTED by the platform in "
                                        f"{', '.join(k.replace('|', ' / ') for k in blamed)}: {detail}. They are stopped there "
                                        f"until {longest[:16]} UTC, then tried again. (Simulations you ran by hand in the same "
                                        "half hour can cause this; otherwise sync the data fields: the Alphas = 0 list changed.)")
                self.e.free_counted(blamed)
            self.obs.clear()
            return "counted"
        # If free ones were counted the count would have grown by at least the smaller of (paid sent, paid
        # finished) plus the free ones. Clearly below that: they are not counted.
        if used <= min(paid_posted, paid_ok) + activity - margin:
            fresh = [k for k in keys if (self.checks.get(k) or {}).get("state") != "verified"
                     or (self.checks.get(k) or {}).get("day") != day]
            if fresh:
                detail = (f"platform count rose by {used} while {free_ok} free simulations finished "
                          f"({paid_ok} paid finished, {paid_posted} sent)")
                with Transaction(self.conn):
                    for k in fresh:
                        self.checks[k] = {"state": "verified", "day": day, "detail": detail}
                    self.e.set_state("free_check", json.dumps(self.checks))
                    self.e.event("info", "free simulations verified against the platform's own count in "
                                         f"{', '.join(k.replace('|', ' / ') for k in fresh)}: {detail}")
            return "verified"
        return None

    def warn_unverified(self) -> None:
        """Once a day, when free simulations run without any way to check them."""
        if self._warned_unverified or self.header_age() is not None or self.verified():
            return
        self._warned_unverified = True
        self.e.event("info", "free simulations: the platform sent no daily-limit header, so the agent cannot check that "
                             f"they are not counted; they are capped at {int(self.c('free_unverified_per_day', 1000)):,} a day")

    # -- for the dashboard -------------------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        self._roll()
        age = self.header_age()
        h = self.header if age is not None else None
        return {
            "cap": int(self.c("simulations_per_day", 5000)), "used": self.e.sims_today(), "left": self.left(),
            "source": "platform" if self.platform_left() is not None else "own count",
            "platform": ({"limit": h["limit"], "remaining": h["remaining"], "seen_at": h.get("at"),
                          "age_seconds": round(age)} if h else None),
            "exhausted": self.exhausted_day == self.e.today(),
            "free_today": self.e.free_today(),
            "free_checks": {k: {kk: v.get(kk) for kk in ("state", "day", "until", "detail")} for k, v in self.checks.items()},
        }
