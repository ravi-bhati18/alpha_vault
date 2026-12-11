"""`vault analyze`: parse every stored alpha and rebuild alpha_datafields / alpha_operators /
alpha_params, then match field candidates to the datafields table. Local only; re-run any
time (e.g. after more data fields are downloaded, matching improves)."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from vault.analysis.expr import parse
from vault.jobs.base import now_iso
from vault.storage.db import Transaction

PARTS = (("regular", "regular_code"), ("combo", "combo_code"), ("selection", "selection_code"))


@dataclass
class AnalyzeResult:
    alphas: int
    with_errors: int
    field_refs: int
    matched_refs: int
    unknown_operators: list[tuple[str, int]]


def analyze(conn: sqlite3.Connection, only_new: bool = False) -> AnalyzeResult:
    """Full rebuild by default; `only_new` parses just the alphas that have no analysis yet."""
    now = now_iso()
    alphas = with_errors = 0
    with Transaction(conn):
        if not only_new:
            for table in ("alpha_params", "alpha_operators", "alpha_datafields", "alpha_analysis"):
                conn.execute(f"DELETE FROM {table}")
        rows = conn.execute("SELECT alpha_id, region, delay, regular_code, combo_code, selection_code FROM alphas "
                            "WHERE alpha_id NOT IN (SELECT alpha_id FROM alpha_analysis) "
                            # the parent of a Region Agnostic alpha has no result of its own: its children are the alphas
                            "AND COALESCE(type, '') != 'RA_PARENT'")
        for row in rows.fetchall():
            alphas += 1
            errors: list[str] = []
            n_fields = n_ops = statements = 0
            for part, column in PARTS:
                parsed = parse(row[column])
                if not row[column]:
                    continue
                statements += parsed.statements
                errors += [f"{part}: {e}" for e in parsed.errors]
                for name, n in parsed.fields.items():
                    conn.execute("INSERT INTO alpha_datafields(alpha_id, part, field_id, occurrences, region, delay) "
                                 "VALUES (?, ?, ?, ?, ?, ?)", (row["alpha_id"], part, name, n, row["region"], row["delay"]))
                for name, n in parsed.operators.items():
                    conn.execute("INSERT INTO alpha_operators VALUES (?, ?, ?, 'call', ?)", (row["alpha_id"], part, name, n))
                for name, n in parsed.infix.items():
                    conn.execute("INSERT INTO alpha_operators VALUES (?, ?, ?, 'infix', ?)", (row["alpha_id"], part, name, n))
                for (op, arg, value), n in parsed.params.items():
                    conn.execute("INSERT INTO alpha_params VALUES (?, ?, ?, ?, ?, ?)",
                                 (row["alpha_id"], part, op, arg, value, n))
                if part == "regular":
                    n_fields += len(parsed.fields)
                    n_ops += len(parsed.operators)
            with_errors += bool(errors)
            conn.execute("INSERT INTO alpha_analysis VALUES (?, ?, ?, ?, ?, ?)",
                         (row["alpha_id"], now, statements, n_fields, n_ops, "; ".join(errors) or None))

        # Match candidates to real data fields of the alpha's region/delay (any universe).
        conn.execute("""
            UPDATE alpha_datafields SET
              dataset_id = (SELECT f.dataset_id FROM datafields f WHERE f.field_id = alpha_datafields.field_id
                            AND f.region = alpha_datafields.region AND f.delay = alpha_datafields.delay LIMIT 1),
              field_type = (SELECT f.type FROM datafields f WHERE f.field_id = alpha_datafields.field_id
                            AND f.region = alpha_datafields.region AND f.delay = alpha_datafields.delay LIMIT 1)
            WHERE part = 'regular' AND dataset_id IS NULL""" + (" AND alpha_id IN (SELECT alpha_id FROM alpha_analysis WHERE parsed_at = ?)" if only_new else ""),
                     (now,) if only_new else ())

    refs, matched = conn.execute(
        "SELECT COUNT(*), SUM(dataset_id IS NOT NULL) FROM alpha_datafields WHERE part='regular'").fetchone()
    unknown = conn.execute(
        "SELECT operator, COUNT(*) FROM alpha_operators WHERE kind='call' AND part='regular' "
        "AND operator NOT IN (SELECT name FROM operators) GROUP BY 1 ORDER BY 2 DESC LIMIT 15").fetchall()
    return AnalyzeResult(alphas, with_errors, refs or 0, matched or 0, [tuple(r) for r in unknown])
