"""Diversity gate: keep the search from circling one signal, one shape, one field or one dataset.

Measured on 18-27 Nov 2026 (6,693 simulations): one expression shape and its wrappers took about 1,400
simulations, the top ten shapes 32 %; 64 of 151 operators were ever used; 61 % ran with one neutralization.
The gate is asked before a candidate is queued:

- Wrapper duplicates. After neutralization and scaling, zscore / scale / normalize around an expression
  change nothing, and rank(rank(x)), rank(zscore(x)) order stocks exactly like rank(x). Such candidates are
  the same alpha and are refused (`core`).
- Shape cap: an expression shape (fields -> F, numbers -> N) may take at most a share of the day.
- Field cap: at most N simulations per field and target over time (style / expand / nugget lanes).
- After a hit: once a field has a finalist, no further variants on it; the budget goes elsewhere.
- Dataset cap: a share of the day per dataset, for every lane.
- Field caps for EVERY lane (4 Dec 2026), counted on every data field an expression uses, not only on the
  field a lane says it is about: so many simulations a day, and so many ever, per field and target.
  Measured on 3 Dec: one field was in 189 simulations of one day, 133 of them single-change fixes, and the
  research lane's hypotheses carry no field of their own, so nothing counted them.
The robustness neighbours of a finalist and its tests in other universes are never capped (they are tests,
not search). The research lane's hypotheses are held to the field and dataset caps only.
"""

from __future__ import annotations

import re
import sqlite3
from collections import Counter
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vault.agent.engine import Engine

AFFINE = {"zscore", "scale", "normalize"}     # x -> a*x + b per day: gone after neutralization and scaling
CAPPED_STAGES = {"style", "expand", "nugget"}
UNCAPPED_STAGES = {"robust", "universe"}      # tests of a finalist, not search
FINALIST = ("passing", "robust_test", "checking", "ready", "unverified", "correlated", "check_failed", "overfit",
            "fragile", "unstable", "candidate")
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _data(names: Any) -> list[str]:
    """The data fields among the names of an expression (no price helpers, no groups)."""
    from vault.agent.explorer import NOT_DATA
    return sorted(n for n in set(names) if n not in NOT_DATA)


def _outer(expression: str) -> tuple[str | None, str]:
    """(name, inner) when the whole expression is one call with a single plain argument, else (None, expr)."""
    e = expression.strip()
    while e.startswith("(") and e.endswith(")") and _balanced_wrap(e):
        e = e[1:-1].strip()
    m = re.match(r"^([a-z_][a-z0-9_]*)\s*\(", e)
    if not m or not e.endswith(")"):
        return None, e
    depth, inner_start = 0, m.end()
    for i in range(m.end() - 1, len(e)):
        ch = e[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and i != len(e) - 1:
                return None, e            # the call ends before the expression does
        elif ch == "," and depth == 1:
            return None, e                # more than one argument
    return m.group(1), e[inner_start:-1].strip()


def _balanced_wrap(e: str) -> bool:
    depth = 0
    for i, ch in enumerate(e):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and i != len(e) - 1:
                return False
    return depth == 0


def core(expression: str) -> str:
    """The expression without wrappers that cannot change the positions."""
    e = " ".join(expression.split())
    for _ in range(12):
        name, inner = _outer(e)
        if name in AFFINE:
            e = inner
            continue
        if name == "rank":
            inner_name, inner_inner = _outer(inner)
            if inner_name in AFFINE or inner_name == "rank":
                e = f"rank({inner_inner})"
                continue
            e = f"rank({inner})"
        break
    return e


def shape(expression: str, fields: set[str] | list[str]) -> str:
    """The expression with data fields as F and numbers as N: what kind of formula it is."""
    names = set(fields)
    text = _WORD.sub(lambda m: "F" if m.group(0) in names else m.group(0), " ".join(expression.split()))
    return re.sub(r"(?<![A-Za-z_])\d+(\.\d+)?", "N", text)


class Diversity:
    def __init__(self, engine: "Engine"):
        self.e = engine
        self.conn: sqlite3.Connection = engine.conn
        self._day: str | None = None
        self.shapes: Counter = Counter()
        self.datasets: Counter = Counter()
        self.fields: Counter = Counter()          # (region, delay, field) -> simulations today, every lane
        self.ever: Counter | None = None          # (region, delay, universe, field) -> simulations ever, every lane
        self.total = 0
        self.refused: Counter = Counter()

    def c(self, key: str, default: Any) -> Any:
        return self.e.c(f"diversity.{key}", default)

    def _load_day(self) -> None:
        day = self.e.today()
        if day == self._day:
            return
        from vault.analysis.expr import parse
        self._day, self.shapes, self.datasets, self.fields, self.total = day, Counter(), Counter(), Counter(), 0
        for expression, dataset_id, region, delay, stage in self.conn.execute(
                "SELECT expression, dataset_id, region, delay, stage FROM agent_candidates "
                "WHERE (sim_day = ? OR (status = 'queued' AND sim_day IS NULL)) AND status != 'cancelled'", (day,)):
            names = parse(expression).fields
            self._count(shape(expression, names), dataset_id)
            if stage not in UNCAPPED_STAGES:
                for name in _data(names):
                    self.fields[(region, delay, name)] += 1

    def _load_ever(self) -> Counter:
        if self.ever is None:
            from vault.analysis.expr import parse
            self.ever = Counter()
            for expression, names, region, delay, universe in self.conn.execute(
                    "SELECT expression, fields, region, delay, universe FROM agent_candidates "
                    "WHERE status != 'cancelled' AND stage NOT IN ('robust', 'universe')"):
                used = [n for n in names.split(",") if n] if names is not None else _data(parse(expression).fields)
                for name in used:
                    self.ever[(region, delay, universe, name)] += 1
        return self.ever

    def _count(self, shp: str, dataset_id: str | None) -> None:
        self.shapes[shp] += 1
        if dataset_id:
            self.datasets[dataset_id] += 1
        self.total += 1

    def reason(self, expression: str, fields: set[str], *, stage: str, field_id: str | None, dataset_id: str | None,
               region: str, delay: int, universe: str) -> str | None:
        """Why this candidate should not be queued, or None."""
        if not self.c("enabled", True) or stage in ("robust", "universe"):
            return None
        self._load_day()
        quota = max(int(self.e.c("quota.simulations_per_day", 5000)), 1)
        if stage in CAPPED_STAGES:
            shp = shape(expression, fields)
            if self.shapes[shp] >= max(float(self.c("max_share_per_shape", 0.03)) * quota, 5):
                return "shape"
            if field_id:
                n, hit = self.conn.execute(
                    f"SELECT COUNT(*), SUM(verdict IN ({', '.join('?' for _ in FINALIST)})) FROM agent_candidates "
                    f"WHERE field_id = ? AND region = ? AND delay = ? AND universe = ? AND COALESCE(lane, '') NOT IN ('robust', 'universe')",
                    (*FINALIST, field_id, region, delay, universe)).fetchone()
                if hit and self.c("stop_after_hit", True):
                    return "field already has a finalist"
                if n >= int(self.c("max_sims_per_field", 8)):
                    return "field"
        if dataset_id and self.datasets[dataset_id] >= max(float(self.c("max_share_per_dataset", 0.05)) * quota, 12):
            return "dataset"
        per_day, ever = int(self.c("max_sims_per_field_per_day", 12)), int(self.c("max_sims_per_field_ever", 40))
        for name in _data(fields):
            if per_day > 0 and self.fields[(region, delay, name)] >= per_day:
                return "field today"
            if ever > 0 and self._load_ever()[(region, delay, universe, name)] >= ever:
                return "field used up"
        return None

    def note_refused(self, why: str) -> None:
        self.refused[why] += 1

    def note_queued(self, expression: str, fields: set[str], dataset_id: str | None, *, stage: str | None = None,
                    region: str | None = None, delay: int | None = None, universe: str | None = None) -> None:
        self._load_day()
        self._count(shape(expression, fields), dataset_id)
        if region is not None and stage not in UNCAPPED_STAGES:
            for name in _data(fields):
                self.fields[(region, delay, name)] += 1
                if self.ever is not None:
                    self.ever[(region, delay, universe, name)] += 1

    def summary(self) -> dict[str, Any]:
        self._load_day()
        top = self.shapes.most_common(1)
        top_field = self.fields.most_common(1)
        return {"shapes": len(self.shapes), "datasets": len(self.datasets), "queued_or_simulated": self.total,
                "fields": len(self.fields), "top_field": [top_field[0][0][2], top_field[0][1]] if top_field else None,
                "top_shape_share": round(top[0][1] / self.total, 3) if top and self.total else None,
                "refused": dict(self.refused)}
