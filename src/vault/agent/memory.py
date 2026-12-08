"""Idea memory: the agent does not test the same dull idea again with another window.

The signature of a candidate (expression + settings) already keeps one exact expression from running twice.
It does not see that `rank(ts_delta(x, 60))` and `rank(ts_delta(x, 63))` are one idea. Measured on
16 Nov - 3 Dec 2026: research went back to the same datasets five to seven times within days, mostly with
windows moved a little.

An idea key is the expression with every number replaced by the horizon it stands for (days: up to 3, a week,
two to three weeks, a month, a quarter, half a year, a year, longer; decimals count as one). When an idea
finished clearly below the signal threshold (`memory.weak_score`), its key is remembered for those settings,
and a new candidate with the same key is refused. Ideas that showed a signal are not remembered here:
moving the window around a signal is refinement, and the overfitting guard looks at those neighbours anyway.

Never applied to the guard's neighbours, universe tests or the playbook's single-change fixes.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from vault.agent.engine import Engine

BUCKETS = ((3, "a"), (7, "b"), (15, "c"), (30, "d"), (90, "e"), (180, "f"), (400, "g"))
STAGES = frozenset({"hypothesis", "style", "nugget", "expand", "explore", "probe"})
_NUMBER = re.compile(r"(?<![A-Za-z_0-9.])(\d+\.\d*|\.\d+|\d+)(?![A-Za-z_0-9.])")
_KEYS = ("region", "universe", "delay", "decay", "neutralization", "truncation", "pasteurization", "nanHandling", "maxTrade")


def _bucket(match: re.Match) -> str:
    text = match.group(1)
    if "." in text:
        return "D"
    value = int(text)
    for top, name in BUCKETS:
        if value <= top:
            return name
    return "h"


def idea_key(expression: str) -> str:
    """`rank(ts_delta(x, 60))` and `rank(ts_delta(x, 63))` -> the same key; `ts_delta(x, 5)` another."""
    return _NUMBER.sub(_bucket, "".join(expression.split()))


def _norm(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return f"{float(value):g}"
    return str(value)


def idea_signature(expression: str, settings: dict[str, Any]) -> str:
    text = idea_key(expression) + "|" + "|".join(_norm(settings.get(k)) for k in _KEYS)
    return hashlib.sha1(text.encode()).hexdigest()


class IdeaMemory:
    def __init__(self, engine: "Engine"):
        self.e = engine
        self.conn: sqlite3.Connection = engine.conn
        self.weak: set[str] = set()
        self.refused = 0

    def c(self, key: str, default: Any) -> Any:
        return self.e.c(f"memory.{key}", default)

    def enabled(self) -> bool:
        return bool(self.c("enabled", False))

    def load(self) -> int:
        self.weak = set()
        if not self.enabled():
            return 0
        limit = float(self.c("weak_score", 0.3))
        for expression, settings_json in self.conn.execute(
                "SELECT expression, settings_json FROM agent_candidates WHERE status = 'done' AND score IS NOT NULL "
                "AND ABS(score) < ? AND stage NOT IN ('robust', 'universe')", (limit,)):
            try:
                self.weak.add(idea_signature(expression, json.loads(settings_json)))
            except ValueError:
                continue
        return len(self.weak)

    def note(self, expression: str, settings: dict[str, Any], score: float | None, stage: str) -> None:
        if self.enabled() and score is not None and stage not in ("robust", "universe") \
                and abs(score) < float(self.c("weak_score", 0.3)):
            self.weak.add(idea_signature(expression, settings))

    def seen_weak(self, expression: str, settings: dict[str, Any], stage: str, round_: int) -> bool:
        """True when the same idea already finished without a signal under these settings."""
        if not self.enabled() or stage not in STAGES or (stage == "hypothesis" and round_ > 1):
            return False
        found = idea_signature(expression, settings) in self.weak
        self.refused += int(found)
        return found

    def summary(self) -> dict[str, Any]:
        return {"enabled": self.enabled(), "weak_ideas": len(self.weak), "refused": self.refused}
