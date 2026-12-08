"""Value of an alpha beyond its Sharpe: margin and turnover.

An alpha that trades a lot for a small margin adds little: its return is thin per dollar traded. The two
limits are my own preference, not BRAIN rules. With `auto` they are read from my submitted alphas: the
turnover most of them stay under and the margin most of them reach. Such a "thin" alpha is not a finalist;
it gets a few turnover-lowering variants instead (a longer decay, a smoothed signal), and one of those may be.

Margin is stored as BRAIN reports it (0.0005 = 5 basis points).
"""

from __future__ import annotations

import math
import sqlite3
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from vault.agent.engine import Engine


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[int(min(max(q, 0.0), 1.0) * (len(ordered) - 1))]


def number(value: Any) -> float | None:
    """A setting as a finite number, or None (`auto`, empty, or something that is not a number)."""
    try:
        found = float(value)
    except (TypeError, ValueError):
        return None
    return found if math.isfinite(found) else None


def calmer(expression: str, settings: dict[str, Any], known_ops: set[str], limit: int) -> list[tuple[str, dict[str, Any], str]]:
    """Single changes that lower turnover: (expression, settings, label)."""
    out: list[tuple[str, dict[str, Any], str]] = []
    decay = int(settings.get("decay") or 0)
    longer = max(decay * 2, decay + 4)
    out.append((expression, {**settings, "decay": longer}, f"decay {decay} -> {longer}"))
    if "ts_decay_linear" in known_ops:
        out.append((f"ts_decay_linear({expression}, 5)", dict(settings), "smoothed with ts_decay_linear 5"))
    if "hump" in known_ops:
        out.append((f"hump({expression}, hump=0.01)", dict(settings), "small changes not traded (hump 0.01)"))
    if "ts_mean" in known_ops:
        out.append((f"ts_mean({expression}, 5)", dict(settings), "smoothed with ts_mean 5"))
    return out[:max(limit, 0)]


class Quality:
    def __init__(self, engine: "Engine"):
        self.e = engine
        self.conn: sqlite3.Connection = engine.conn
        self.learned: dict[str, Any] | None = None
        self.thin_seen = 0

    def c(self, key: str, default: Any) -> Any:
        return self.e.c(f"quality.{key}", default)

    def setup(self) -> None:
        """Read the two limits from my submitted alphas (used where the config says `auto`)."""
        rows = self.conn.execute(
            "SELECT is_turnover, is_margin FROM alphas WHERE date_submitted IS NOT NULL AND is_turnover IS NOT NULL "
            "AND is_margin IS NOT NULL AND COALESCE(type, 'REGULAR') = 'REGULAR'").fetchall()
        self.learned = None
        need = number(self.c("min_alphas", 30))
        if rows and len(rows) >= (30 if need is None else need):
            self.learned = {"alphas": len(rows),
                            "high_turnover": quantile([r[0] for r in rows], number(self.c("turnover_quantile", 0.9)) or 0.9),
                            "low_margin": quantile([r[1] for r in rows], number(self.c("margin_quantile", 0.25)) or 0.25)}

    def limits(self) -> tuple[float | None, float | None]:
        """(turnover above which an alpha trades a lot, margin below which it earns little per dollar traded)."""
        turnover, margin = number(self.c("high_turnover", "auto")), number(self.c("low_margin_bps", "auto"))
        learned = self.learned or {}
        # Anything that is not a number (`auto`, a typing mistake) means: learned from my submitted alphas.
        high = learned.get("high_turnover") if turnover is None else turnover
        low = learned.get("low_margin") if margin is None else margin / 1e4
        return high, low

    def thin(self, turnover: float | None, margin: float | None) -> bool:
        """High turnover AND low margin."""
        if not self.c("enabled", True) or not isinstance(turnover, (int, float)) or not isinstance(margin, (int, float)):
            return False
        high, low = self.limits()
        return high is not None and low is not None and turnover > high and margin < low

    def blocks(self, turnover: float | None, margin: float | None) -> bool:
        return bool(self.c("block_thin", True)) and self.thin(turnover, margin)

    def order(self, rows: list[sqlite3.Row]) -> list[sqlite3.Row]:
        """Finalists of one field or hypothesis, best first by Sharpe (train part when there is one). Among those
        within `margin_tie` of the best, the one with the highest margin comes first."""
        key = lambda r: r["train_sharpe"] if r["train_sharpe"] is not None else (r["sharpe"] or 0.0)  # noqa: E731
        ranked = sorted(rows, key=key, reverse=True)
        tie = float(self.c("margin_tie", 0.1))
        if len(ranked) < 2 or tie <= 0 or not self.c("enabled", True):
            return ranked
        floor = key(ranked[0]) * (1.0 - tie)
        close = [r for r in ranked if key(r) >= floor and r["margin"] is not None]
        if len(close) < 2:
            return ranked
        best = max(close, key=lambda r: r["margin"])
        return [best] + [r for r in ranked if r["cand_id"] != best["cand_id"]]

    def summary(self) -> dict[str, Any]:
        high, low = self.limits()
        return {"enabled": bool(self.c("enabled", True)), "block_thin": bool(self.c("block_thin", True)),
                "high_turnover": round(high, 4) if high is not None else None,
                "low_margin_bps": round(low * 1e4, 2) if low is not None else None,
                "learned_from": (self.learned or {}).get("alphas"), "thin_seen": self.thin_seen}
