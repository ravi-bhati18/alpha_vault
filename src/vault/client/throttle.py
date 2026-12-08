"""Global request throttle: local caps plus the server's x-ratelimit-* headers.

Thread-safe: `wait()` reserves the next start slot under a lock and sleeps outside it, so a
few worker threads can share one throttle. Server headers never cause an unconditional sleep;
they move a shared "blocked until" mark that every thread honours.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Callable, Mapping

logger = logging.getLogger(__name__)

RATE_LIMIT_HEADERS = {
    "limit_minute": "x-ratelimit-limit-minute",
    "remaining_minute": "x-ratelimit-remaining-minute",
    "limit_second": "x-ratelimit-limit-second",
    "remaining_second": "x-ratelimit-remaining-second",
}


@dataclass(frozen=True)
class RateLimitInfo:
    limit_minute: int | None = None
    remaining_minute: int | None = None
    limit_second: int | None = None
    remaining_second: int | None = None


def parse_rate_limit(headers: Mapping[str, str]) -> RateLimitInfo | None:
    values: dict[str, int | None] = {}
    for key, header in RATE_LIMIT_HEADERS.items():
        raw = headers.get(header)
        try:
            values[key] = int(raw) if raw is not None else None
        except ValueError:
            values[key] = None
    if all(v is None for v in values.values()):
        return None
    return RateLimitInfo(**values)


def parse_retry_after(value: str | None) -> float | None:
    """Retry-After as seconds (number or HTTP date); None if absent or unparseable."""
    if value is None:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())


class Throttle:
    def __init__(
        self,
        max_per_second: float,
        max_per_minute: int,
        min_remaining_second: int = 1,
        min_remaining_minute: int = 5,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        low_minute_pause_seconds: float = 20.0,
    ):
        self._min_interval = 1.0 / max_per_second if max_per_second > 0 else 0.0
        self._max_per_minute = max_per_minute
        self._min_remaining_second = min_remaining_second
        self._min_remaining_minute = min_remaining_minute
        self._low_minute_pause = low_minute_pause_seconds
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._next_slot: float | None = None
        self._blocked_until: float | None = None
        self._recent: deque[float] = deque()

    def wait(self) -> float:
        """Block until one more request is allowed; returns the reserved start time."""
        with self._lock:
            now = self._clock()
            start = now
            if self._next_slot is not None:
                start = max(start, self._next_slot)
            if self._blocked_until is not None:
                start = max(start, self._blocked_until)
            self._prune(start)
            if self._max_per_minute > 0 and len(self._recent) >= self._max_per_minute:
                start = max(start, self._recent[0] + 60.0)
                self._prune(start)
            self._next_slot = start + self._min_interval
            self._recent.append(start)
            delay = start - now
        if delay > 0:
            if delay >= 5:
                logger.info("Throttle: waiting %.1f s", delay)
            self._sleep(delay)
        return start

    def observe(self, headers: Mapping[str, str], started: float | None = None) -> RateLimitInfo | None:
        """Read the server's rate-limit headers and hold everyone back when a budget is low."""
        info = parse_rate_limit(headers)
        if info is None:
            return None
        with self._lock:
            now = self._clock()
            if info.remaining_second is not None and info.remaining_second < self._min_remaining_second:
                # The per-second budget is spent: the next request may start one second after
                # this one *started* (not one second after its response arrived).
                self._block(max(now, (started if started is not None else now) + 1.0))
            # Scale the floor to small budgets: /authentication allows only 5/min.
            minute_floor = self._min_remaining_minute
            if info.limit_minute is not None:
                minute_floor = min(minute_floor, info.limit_minute // 10)
            if info.remaining_minute is not None and info.remaining_minute <= minute_floor:
                logger.warning("Server per-minute budget low (%s of %s left), pausing %.0f s",
                               info.remaining_minute, info.limit_minute, self._low_minute_pause)
                self._block(now + self._low_minute_pause)
        return info

    def _block(self, until: float) -> None:
        if self._blocked_until is None or until > self._blocked_until:
            self._blocked_until = until

    def _prune(self, now: float) -> None:
        while self._recent and now - self._recent[0] >= 60.0:
            self._recent.popleft()
