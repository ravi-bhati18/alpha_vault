"""Error analyst: why simulations fail, and how not to pay for the same failure twice.

Measured on 16 Nov - 3 Dec 2026 (17,639 candidates, 2,023 of them failed):

- 665 used a `vec_` operator on a field that is not a VECTOR field. Every one of them failed (0 succeeded),
  almost all with the silent "simulation status FAIL". A type check before queuing removes the whole class.
- 431 "took too much resource": 43 % of them contain `ts_quantile` (18 % of all candidates do), and they
  cluster on a few datasets and on single vector fields that never once finished.
- about 70 were wrong expressions the platform explains (inputs, units, lookback, attributes, operators).
- the rest were not the alpha's fault: cancelled, lost (progress 404), "please try again", timed out.

Two layers, both asked before a candidate is queued (`Engine.enqueue`):

1. `preflight`: static rules that follow from the operator definitions and the field types in the vault.
   They are deterministic: an expression they refuse cannot run.
2. Learned rules (`ErrorAnalyst.refresh`): a field whose simulations only ever failed, a dataset whose vector
   fields mostly fail, an operator that mostly fails on one dataset, an attribute the platform rejected.
   They are rebuilt from the candidates table, look only at a recent window, and so dissolve by themselves.

What counts as evidence. A multi-simulation that takes too much resource (or times out) fails as a whole, and
every alpha in it gets the same error: all 431 "too much resource" failures of November came from 68 batches
that failed completely, and none of those alphas was ever run alone. So a whole-batch failure is ONE failure
shared by its members (each gets 1/n of it); a failure counts in full only when the alpha ran alone, or when
other alphas of its batch finished. The engine now re-runs the members of a failed batch in halves down to a
single alpha, so new evidence is the clean kind.

Nothing here is a BRAIN rule: these are observations of this account's own failures.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from collections import Counter, defaultdict
from datetime import timedelta
from typing import TYPE_CHECKING, Any, Callable

from vault.agent.platform_rules import GROUP_PARAMS, SUPPORT_FIELDS, SignatureBook, calls
from vault.analysis.expr import parse, tokenize
from vault.storage.db import Transaction

if TYPE_CHECKING:  # pragma: no cover
    from vault.agent.engine import Engine

logger = logging.getLogger(__name__)

# First match wins. The text is the error stored on the candidate.
CLASSES: tuple[tuple[str, re.Pattern], ...] = tuple((name, re.compile(pattern, re.I)) for name, pattern in (
    ("resource", r"too much resource"),
    ("timeout", r"timed out"),
    ("lost", r"progress HTTP 404|no result returned"),
    ("cancelled", r"status CANCELLED"),
    ("platform_error", r"error while running the simulation|please try again"),
    ("inputs", r"Invalid number of inputs"),
    ("unit", r"Incompatible unit"),
    ("lookback", r'attribute "(?:lookback|d)"|should be a positive integer|must be constant'),
    ("attribute", r"Unknown attribute|Required attribute|Got invalid value"),
    ("operator", r"inaccessible or unknown operator"),
    ("field", r"unknown data field|Invalid data field|inaccessible or unknown (?:data ?)?field|unknown variable"),
    ("event_input", r"does not support event inputs"),
    ("syntax", r"Unexpected character|Unexpected end|syntax error"),
    ("fail_silent", r"^simulation status (?:FAIL|ERROR)"),
    ("rejected", r"^HTTP \d{3}"),
))
DETERMINISTIC = frozenset({"inputs", "unit", "lookback", "attribute", "operator", "field", "event_input", "syntax"})
HEAVY = frozenset({"resource", "timeout"})
TRANSIENT = frozenset({"lost", "cancelled", "platform_error"})     # not the alpha's fault: one more try, alone
LEARNED_FROM = HEAVY | {"fail_silent"}                               # failures that say something about the data
EXPLAIN = {
    "resource": "took too much resource", "timeout": "timed out", "lost": "result lost on the platform",
    "cancelled": "cancelled by the platform", "platform_error": "platform error (try again)",
    "inputs": "wrong number of inputs", "unit": "incompatible unit", "lookback": "lookback not a positive integer",
    "attribute": "attribute the operator does not have", "operator": "operator not available for regular alphas",
    "field": "unknown data field", "event_input": "operator does not take event data", "syntax": "syntax",
    "fail_silent": "failed without a message", "rejected": "batch rejected", "other": "other",
}

LOOKBACK_PARAMS = {"d", "lookback"}
_SCIENTIFIC = re.compile(r"\d[eE][-+]?\d")
_BARE = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")
_DECIMAL = re.compile(r"-?(?:\d+\.\d*|\.\d+)")
_CALL = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_KEYWORD = re.compile(r"[(,]\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)")
_ATTRIBUTE = re.compile(r'Unknown attribute "([A-Za-z_][A-Za-z0-9_]*)"')


def _unwrap(text: str) -> str:
    """`((x))` -> `x`: brackets around a whole argument change nothing."""
    text = text.strip()
    while text.startswith("(") and text.endswith(")"):
        depth = 0
        for i, ch in enumerate(text):
            depth += (ch == "(") - (ch == ")")
            if depth == 0 and i < len(text) - 1:
                return text          # the first bracket closes before the end: not one pair around everything
        text = text[1:-1].strip()
    return text


def _batch(row: Any) -> Any:
    """The multi-simulation a candidate ran in. Rows from before batches had an id: its start time and region."""
    return row["batch_id"] if row["batch_id"] is not None else (row["submitted_at"], row["region"])


def classify(error: str | None) -> str:
    text = error or ""
    for name, pattern in CLASSES:
        if pattern.search(text):
            return name
    return "other"


def preflight(expression: str, fields: set[str], type_of: Callable[[str], str | None], sigs: SignatureBook,
              groups: set[str] | frozenset[str] = SUPPORT_FIELDS, regular_ops: set[str] | None = None) -> str | None:
    """The first reason the platform would fail this expression for certain, or None.

    `type_of(name)` gives MATRIX / VECTOR / GROUP for a data field in the target, None when unknown
    (an unknown name is never judged here)."""
    tokens = tokenize(expression)
    for kind, text in tokens:
        if kind == "num" and _SCIENTIFIC.search(text):
            return f"scientific notation ({text}) is not accepted: write the decimal"
    all_calls = calls(expression)
    for call in all_calls:
        if regular_ops is not None and call.op not in regular_ops:
            return f"{call.op} is not available for regular alphas"
        if call.op.startswith("vec_"):
            arg = _unwrap(call.positional[0]) if call.positional else ""
            if not _BARE.fullmatch(arg):
                if arg.startswith("vec_"):
                    continue             # a vector operator inside another: not judged here
                return f"{call.op} must wrap a vector field directly, not an expression"
            kind = type_of(arg) if arg in fields else None
            if kind in ("MATRIX", "GROUP"):
                return f"{call.op} on {arg}, a {kind} field (vec_ operators need a VECTOR field)"
    for i, (kind, text) in enumerate(tokens):          # a VECTOR field must sit directly inside a vec_ operator
        if kind == "ident" and text in fields and type_of(text) == "VECTOR":
            j = i - 1
            while j > 0 and tokens[j][1] == "(" and tokens[j - 1][1] == "(":
                j -= 1                   # vec_avg((field)): extra brackets around the field
            inside = j >= 1 and tokens[j][1] == "(" and tokens[j - 1][1].startswith("vec_")
            if not inside:
                return f"vector field {text} must be inside a vec_ operator"
    for call in all_calls:
        sig = sigs.sigs.get(call.op)
        if call.op.startswith("ts_"):                  # ts_decay_exp_window(x, 63, 0.95): the factor goes by name
            for arg in call.positional[1:]:
                if _DECIMAL.fullmatch(arg.replace(" ", "")):
                    return f"{call.op}: {arg.replace(' ', '')} given by position is read as a lookback; give it by name"
        if sig is None or sig.variadic:
            continue
        for pname, arg in zip(sig.params, call.positional):
            text = arg.replace(" ", "")
            if pname.lower() in LOOKBACK_PARAMS:
                if re.fullmatch(r"\d+", text):
                    if int(text) <= 0:
                        return f"{call.op}: lookback must be a positive integer, got {text}"
                elif re.fullmatch(r"-?\d*\.?\d+", text):
                    return f"{call.op}: lookback must be a positive integer, got {text}"
                elif re.search(r"[A-Za-z_]", text):
                    return f"{call.op}: lookback must be a constant, got '{arg[:30]}'"
            elif call.op.startswith("group_") and pname.lower() in GROUP_PARAMS and _BARE.fullmatch(text) \
                    and text not in groups and text in fields and type_of(text) in ("MATRIX", "VECTOR"):
                return f"{call.op}: {text} is a data field, not a group"
    return None


class ErrorAnalyst:
    """Static checks plus rules learned from this account's own failed simulations."""

    def __init__(self, engine: "Engine"):
        self.e = engine
        self.conn: sqlite3.Connection = engine.conn
        self.sigs: SignatureBook = engine.platform.signatures
        self.regular_ops = self._regular_ops()
        self._info: dict[tuple[str, str, int, str], tuple[str | None, str | None]] = {}
        self.rules: dict[tuple[str, str], dict[str, Any]] = {}
        self.prevented: Counter = Counter()
        self._refreshed = -1e18
        self._first = True
        self._finished: set[Any] = set()
        self._shared: Counter = Counter()
        self._report: dict[str, Any] = {}

    def c(self, key: str, default: Any) -> Any:
        return self.e.c(f"analyst.{key}", default)

    def _regular_ops(self) -> set[str] | None:
        """Operators a regular alpha may use (`scope` from GET /operators). None = the vault does not say."""
        rows = self.conn.execute("SELECT name, scope_json FROM operators").fetchall()
        if not any(r[1] and "REGULAR" in str(r[1]).upper() for r in rows):
            return None
        return {r[0] for r in rows if not r[1] or r[1] in ("[]", "null") or "REGULAR" in str(r[1]).upper()}

    # -- field lookups -------------------------------------------------------------------------

    def info(self, field_id: str, region: str, delay: int, universe: str) -> tuple[str | None, str | None]:
        """(type, dataset) of a field in a target; any universe of the region when that one has no row."""
        key = (field_id, region, delay, universe)
        if key not in self._info:
            row = self.conn.execute(
                "SELECT type, dataset_id FROM datafields WHERE field_id = ? AND region = ? AND delay = ? "
                "ORDER BY (universe = ?) DESC LIMIT 1", (field_id, region, delay, universe)).fetchone()
            self._info[key] = (row[0], row[1]) if row else (None, None)
        return self._info[key]

    # -- the gate ------------------------------------------------------------------------------

    def problem(self, expression: str, fields: set[str], operators: set[str], *, region: str, delay: int,
                universe: str, groups: set[str], stage: str) -> str | None:
        """Why this candidate would fail, or None. Counted in `prevented` by the caller."""
        if not self.c("enabled", True):
            return None
        static = preflight(expression, fields, lambda name: self.info(name, region, delay, universe)[0],
                           self.sigs, groups | SUPPORT_FIELDS, self.regular_ops)
        if static:
            return f"static: {static}"
        if stage in ("robust", "universe", "fix", "port", "flip") or not self.rules:
            return None          # variants of an alpha that already ran are not second-guessed
        datasets = set()
        for name in fields:
            if name in groups or name in SUPPORT_FIELDS:
                continue
            rule = self.rules.get(("field", f"{region}|{name}"))
            if rule:
                return f"learned: {name} {rule['reason']}"
            kind, dataset_id = self.info(name, region, delay, universe)
            if dataset_id:
                datasets.add(dataset_id)
                rule = self.rules.get(("dataset_vector", f"{region}|{dataset_id}")) if kind == "VECTOR" else None
                if rule:
                    return f"learned: vector fields of {dataset_id} {rule['reason']}"
        for dataset_id in datasets:
            for op in operators:
                rule = self.rules.get(("op_dataset", f"{region}|{dataset_id}|{op}"))
                if rule:
                    return f"learned: operator {op} on {dataset_id} {rule['reason']}"
        for name in _KEYWORD.findall(expression):
            if ("attribute", name) in self.rules:
                return f"learned: attribute {name} is not known to the platform"
        return None

    def note_prevented(self, reason: str) -> None:
        self.prevented[reason.split(":", 1)[0]] += 1
        self.prevented["total"] += 1

    # -- learning ------------------------------------------------------------------------------

    def refresh(self, force: bool = False) -> int:
        """Rebuild the learned rules from recent failures. Returns how many rules are active."""
        if not self.c("enabled", True):
            self.rules = {}
            return 0
        clock = self.e.clock()
        if not force and clock - self._refreshed < float(self.c("refresh_minutes", 15)) * 60:
            return len(self.rules)
        self._refreshed = clock
        since = (self.e.now() - timedelta(days=float(self.c("window_days", 30)))).isoformat(timespec="seconds")
        failed = self.conn.execute(
            "SELECT cand_id, region, delay, universe, expression, fields, error, error_class, dataset_id, sim_day, "
            "submitted_at, batch_cap, batch_id FROM agent_candidates WHERE status = 'failed' "
            "AND COALESCE(finished_at, created_at) >= ?", (since,)).fetchall()
        # Batches in which an alpha finished: a failure next to it is that alpha's own.
        self._finished = {_batch(r) for r in self.conn.execute(
            "SELECT DISTINCT batch_id, submitted_at, region FROM agent_candidates WHERE status = 'done' "
            "AND submitted_at IS NOT NULL AND finished_at >= ?", (since,))}
        self._shared = Counter()
        for r in failed:
            cls = r["error_class"] or classify(r["error"])
            if cls in LEARNED_FROM and r["submitted_at"] and r["batch_cap"] != 1:
                self._shared[(_batch(r), cls)] += 1
        classes: Counter = Counter()
        today_classes: Counter = Counter()
        explained = 0
        whole_batches: set[tuple[Any, str]] = set()
        bad_field: dict[tuple[str, int, str], Counter] = defaultdict(Counter)
        bad_weight: Counter = Counter()
        bad_rows: list[tuple[str, int, str, set[str], set[str], str]] = []
        attributes: Counter = Counter()
        backfill: list[tuple[str, int]] = []
        today = self.e.today()
        for r in failed:
            cls = r["error_class"] or classify(r["error"])
            if not r["error_class"]:
                backfill.append((cls, r["cand_id"]))
            classes[cls] += 1
            if r["sim_day"] == today:
                today_classes[cls] += 1
            for name in _ATTRIBUTE.findall(r["error"] or ""):
                attributes[name] += 1
            if cls not in LEARNED_FROM:
                continue
            names = self._fields_of(r)
            static = preflight(r["expression"], names, lambda n, r=r: self.info(n, r["region"], r["delay"], r["universe"])[0],
                               self.sigs, SUPPORT_FIELDS, self.regular_ops)
            if static:
                explained += 1          # a failure the static rules now prevent says nothing about the data
                continue
            ops = set(_CALL.findall(r["expression"]))
            data = {n for n in names if n not in SUPPORT_FIELDS}
            weight = self._weight(r, cls)
            if weight < 1.0:
                whole_batches.add((_batch(r), cls))
            for name in data:
                bad_field[(r["region"], r["delay"], name)][cls] += 1
                bad_weight[(r["region"], r["delay"], name)] += weight
            bad_rows.append((r["region"], r["delay"], r["universe"], data, ops, cls))

        rules: dict[tuple[str, str], dict[str, Any]] = {}
        min_failures = int(self.c("field_min_failures", 2))
        for (region, delay, name), by_class in bad_field.items():
            bad = sum(by_class.values())
            if bad_weight[(region, delay, name)] + 1e-9 < min_failures:
                continue             # too little of its own: it mostly failed together with a whole batch
            done = self.conn.execute("SELECT done FROM field_coverage WHERE region = ? AND delay = ? AND field_id = ?",
                                     (region, delay, name)).fetchone()
            if done and done[0]:
                continue                 # it also worked: the failures were about the expression, not the field
            top = by_class.most_common(1)[0][0]
            rules[("field", f"{region}|{name}")] = {
                "tried": bad, "failed": bad, "error_class": top,
                "reason": f"failed {bad} of {bad} simulations ({EXPLAIN.get(top, top)}) and never finished one"}

        # Datasets with several data-related failures: is it their vector fields, or one operator on them?
        heavy_datasets: Counter = Counter()
        for region, delay, universe, data, ops, cls in bad_rows:
            for name in data:
                dataset_id = self.info(name, region, delay, universe)[1]
                if dataset_id:
                    heavy_datasets[(region, dataset_id)] += 1
        min_tries, block_rate = int(self.c("min_tries", 8)), float(self.c("block_rate", 0.5))
        for (region, dataset_id), n_bad in heavy_datasets.items():
            if n_bad < max(3, min_tries // 2):
                continue
            rows = self.conn.execute(
                "SELECT region, delay, universe, expression, fields, status, error, error_class, submitted_at, batch_cap, "
                "batch_id FROM agent_candidates WHERE region = ? AND dataset_id = ? AND status IN ('done', 'failed') "
                "AND COALESCE(finished_at, created_at) >= ?", (region, dataset_id, since)).fetchall()
            vec = [0.0, 0.0, 0]
            seen: list[tuple[frozenset[str], float, float]] = []     # (operators, weight tried, weight failed)
            for r in rows:
                cls = (r["error_class"] or classify(r["error"])) if r["status"] == "failed" else None
                if cls is not None and cls not in LEARNED_FROM:
                    continue             # transient or a plain wrong expression: not evidence either way
                names = self._fields_of(r)
                if cls is not None and preflight(
                        r["expression"], names, lambda n, r=r: self.info(n, r["region"], r["delay"], r["universe"])[0],
                        self.sigs, SUPPORT_FIELDS, self.regular_ops):
                    continue
                # A failure shared with a whole batch is a fraction of an observation, on both sides of the rate.
                weight = 1.0 if cls is None else self._weight(r, cls)
                bad = weight if cls is not None else 0.0
                if any(self.info(n, r["region"], r["delay"], r["universe"]) == ("VECTOR", dataset_id) for n in names):
                    vec[0] += weight
                    vec[1] += bad
                    vec[2] += int(cls is not None)
                seen.append((frozenset(_CALL.findall(r["expression"])), weight, bad))
            if vec[0] >= min_tries and vec[1] / vec[0] >= block_rate:
                rules[("dataset_vector", f"{region}|{dataset_id}")] = {
                    "tried": round(vec[0]), "failed": vec[2], "error_class": "resource",
                    "reason": f"failed {vec[1]:.0f} of {vec[0]:.0f} simulations"}
            # One cause, one rule: the operator that explains the failures best is taken, its simulations are set
            # aside, and the rest is looked at again. (rank() around a heavy ts_quantile is not a second cause.)
            lift = float(self.c("lift", 2.0))
            for _ in range(4):
                total_tried, total_bad = sum(t for _, t, _ in seen), sum(b for _, _, b in seen)
                by_op: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
                for ops, tried, bad in seen:
                    for op in ops:
                        by_op[op][0] += tried
                        by_op[op][1] += bad
                best: tuple[float, float, str, float, float, float] | None = None
                for op, (tried, bad) in by_op.items():
                    if op.startswith("vec_") or tried < min_tries or bad / tried < block_rate:
                        continue
                    rest_tried, rest_bad = total_tried - tried, total_bad - bad
                    rest_rate = rest_bad / rest_tried if rest_tried > 0 else 0.0
                    if rest_tried >= min_tries and bad / tried >= lift * max(rest_rate, 0.05) \
                            and (best is None or (bad / tried, tried, op) > best[:3]):
                        best = (bad / tried, tried, op, bad, rest_tried, rest_bad)
                if best is None:
                    break
                _, tried, op, bad, rest_tried, rest_bad = best
                rules[("op_dataset", f"{region}|{dataset_id}|{op}")] = {
                    "tried": round(tried), "failed": round(bad), "error_class": "resource",
                    "reason": f"failed {bad:.0f} of {tried:.0f} simulations (without it {rest_bad:.0f} of {rest_tried:.0f})"}
                seen = [row for row in seen if op not in row[0]]
        for name, n in attributes.items():
            rules[("attribute", name)] = {"tried": n, "failed": n, "error_class": "attribute",
                                          "reason": "rejected by the platform as an unknown attribute"}

        new = [key for key in rules if key not in self.rules]
        now = self.e.now_iso()
        with Transaction(self.conn):
            for cls, cand_id in backfill:
                self.conn.execute("UPDATE agent_candidates SET error_class = ? WHERE cand_id = ?", (cls, cand_id))
            self.conn.execute("UPDATE error_rules SET active = 0, updated_at = ? WHERE active = 1", (now,))
            for (kind, key), rule in rules.items():
                self.conn.execute(
                    "INSERT INTO error_rules(kind, key, tried, failed, error_class, reason, active, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?) ON CONFLICT(kind, key) DO UPDATE SET tried = excluded.tried, "
                    "failed = excluded.failed, error_class = excluded.error_class, reason = excluded.reason, active = 1, "
                    "updated_at = excluded.updated_at",
                    (kind, key, rule["tried"], rule["failed"], rule["error_class"], rule["reason"], now, now))
            if new and self._first:
                self.e.event("info", f"error analyst: {len(rules)} blocking rules learned from {len(failed)} failed simulations "
                                     f"of the last {int(float(self.c('window_days', 30)))} days")
            elif new:
                for kind, key in new[:6]:
                    self.e.event("info", f"error analyst: new rule, {kind.replace('_', ' ')} {key.replace('|', ' / ')} "
                                         f"{rules[(kind, key)]['reason']}; no longer simulated")
        self._first = False
        self.rules = rules
        kinds = Counter(kind for kind, _ in rules)
        self._report = {
            "window_days": float(self.c("window_days", 30)), "failed": len(failed), "classes": dict(classes.most_common()),
            "today": dict(today_classes.most_common()), "now_prevented_statically": explained,
            "whole_batches": len(whole_batches), "rules": dict(kinds),
            "examples": [{"kind": kind, "key": key, **{k: rule[k] for k in ("tried", "failed", "reason")}}
                         for (kind, key), rule in sorted(rules.items(), key=lambda kv: -kv[1]["failed"])[:12]]}
        return len(rules)

    def _weight(self, row: sqlite3.Row, cls: str) -> float:
        """How much of a failure is this alpha's own: all of it when it ran alone or next to alphas that
        finished, 1/n of it when its whole batch of n failed the same way."""
        if row["batch_cap"] == 1 or not row["submitted_at"] or _batch(row) in self._finished:
            return 1.0
        return 1.0 / max(self._shared[(_batch(row), cls)], 1)

    def _fields_of(self, row: sqlite3.Row) -> set[str]:
        if row["fields"] is not None:
            return {name for name in row["fields"].split(",") if name}
        return set(parse(row["expression"]).fields)

    def summary(self) -> dict[str, Any]:
        return {**self._report, "prevented": dict(self.prevented)}
