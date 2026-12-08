"""Local self-correlation estimate from daily PnL.

For a candidate, the Pearson correlation of its daily PnL with each of your submitted alphas in
the same region (and with the agent's own ready alphas) over the last few years. This is an
estimate used to avoid wasting platform checks and to keep the ready list mutually diverse;
the platform's own check stays the final word.
"""

from __future__ import annotations

import json
import logging
import math
import sqlite3
import zlib
from datetime import date, timedelta
from typing import Any, Iterable

from vault.client.brain import ApiError, BrainClient, RetryExhaustedError

logger = logging.getLogger(__name__)

Returns = dict[str, float]  # ISO date -> daily pnl


def returns_from_recordset(body: dict[str, Any]) -> Returns:
    """A /recordsets/pnl body (cumulative pnl) -> daily pnl changes."""
    props = [p.get("name") for p in ((body.get("schema") or {}).get("properties") or [])]
    records = body.get("records") or []
    if "date" not in props or "pnl" not in props or not records:
        return {}
    di, pi = props.index("date"), props.index("pnl")
    rows = sorted((str(r[di]), r[pi]) for r in records if r[pi] is not None)
    out: Returns = {}
    prev = None
    for day, value in rows:
        if prev is not None:
            out[day] = float(value) - prev
        prev = float(value)
    return out


def last_years(returns: Returns, years: float) -> Returns:
    if not returns:
        return {}
    last = date.fromisoformat(max(returns)[:10])
    cutoff = (last - timedelta(days=int(365.25 * years))).isoformat()
    return {d: v for d, v in returns.items() if d >= cutoff}


def pearson(a: Returns, b: Returns, min_overlap: int = 120) -> float | None:
    xs, ys = [], []
    for day, x in a.items():
        y = b.get(day)
        if y is not None:
            xs.append(x)
            ys.append(y)
    n = len(xs)
    if n < min_overlap:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / math.sqrt(sxx * syy)


class CorrelationBook:
    def __init__(self, conn: sqlite3.Connection, client: BrainClient, years: float = 4, min_overlap: int = 120):
        self.conn = conn
        self.client = client
        self.years = years
        self.min_overlap = min_overlap
        self._cache: dict[str, Returns] = {}

    # -- storage -----------------------------------------------------------------------------

    def reference_ids(self, region: str) -> list[str]:
        """Your submitted (ACTIVE) non-SUPER alphas in the region: what a new alpha is compared with."""
        rows = self.conn.execute(
            "SELECT alpha_id FROM alphas WHERE status = 'ACTIVE' AND region = ? AND type NOT IN ('SUPER', 'RA_PARENT')",
            (region,))
        return [r[0] for r in rows]

    def missing(self, region: str) -> list[str]:
        have = {r[0] for r in self.conn.execute("SELECT alpha_id FROM alpha_pnl")}
        return [a for a in self.reference_ids(region) if a not in have]

    def fetch(self, alpha_id: str, region: str | None, now: str) -> Returns:
        """Download one alpha's PnL and store it (an empty series is stored too, so it is not retried forever)."""
        try:
            body = self.client.request("GET", f"/alphas/{alpha_id}/recordsets/pnl").json()
            returns = returns_from_recordset(body)
        except RetryExhaustedError:
            raise  # network down is not "no PnL": do not store an empty series
        except (ApiError, ValueError) as exc:
            logger.warning("PnL for %s not available: %s", alpha_id, exc)
            returns = {}
        blob = zlib.compress(json.dumps(returns, separators=(",", ":")).encode())
        self.conn.execute(
            "INSERT OR REPLACE INTO alpha_pnl(alpha_id, region, fetched_at, n, data) VALUES (?, ?, ?, ?, ?)",
            (alpha_id, region, now, len(returns), blob))
        self._cache[alpha_id] = returns
        return returns

    def load(self, alpha_id: str) -> Returns:
        if alpha_id not in self._cache:
            row = self.conn.execute("SELECT data FROM alpha_pnl WHERE alpha_id = ?", (alpha_id,)).fetchone()
            self._cache[alpha_id] = json.loads(zlib.decompress(row[0])) if row and row[0] else {}
        return self._cache[alpha_id]

    # -- estimate ----------------------------------------------------------------------------

    def max_corr(self, candidate: Returns, others: Iterable[str]) -> tuple[float | None, str | None]:
        """Highest correlation of the candidate with any of `others` (by alpha id)."""
        recent = last_years(candidate, self.years)
        best, best_id = None, None
        for alpha_id in others:
            value = pearson(recent, self.load(alpha_id), self.min_overlap)
            if value is not None and (best is None or value > best):
                best, best_id = value, alpha_id
        return best, best_id
