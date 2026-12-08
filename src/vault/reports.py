"""Phase 5: `vault report` (local summaries) and `vault verify` (local vs platform counts).

Buckets below are for display only; they are not BRAIN thresholds (those belong in rules.yaml).
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any

from vault.client.brain import ApiError, BrainClient
from vault.jobs.alpha_walker import ALPHAS_PATH
from vault.jobs.scope import combos


@dataclass
class Section:
    title: str
    headers: list[str]
    rows: list[tuple[Any, ...]]


def _bucket(column: str, edges: list[float]) -> str:
    parts = [f"WHEN {column} IS NULL THEN 'n/a'", f"WHEN {column} < {edges[0]} THEN '< {edges[0]}'"]
    for lo, hi in zip(edges, edges[1:]):
        parts.append(f"WHEN {column} < {hi} THEN '{lo} to {hi}'")
    parts.append(f"ELSE '>= {edges[-1]}'")
    return "CASE " + " ".join(parts) + " END"


def _bucket_order(column: str, edges: list[float]) -> str:
    parts = [f"WHEN {column} IS NULL THEN 99", f"WHEN {column} < {edges[0]} THEN 0"]
    for i, hi in enumerate(edges[1:], start=1):
        parts.append(f"WHEN {column} < {hi} THEN {i}")
    parts.append(f"ELSE {len(edges)}")
    return "CASE " + " ".join(parts) + " END"


SHARPE_EDGES = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
FITNESS_EDGES = [0.0, 0.5, 1.0, 1.5, 2.0]


def report_sections(conn: sqlite3.Connection) -> list[Section]:
    q = lambda sql: [tuple(r) for r in conn.execute(sql).fetchall()]  # noqa: E731
    sections = [
        Section("Alphas by status and type", ["status", "type", "alphas"],
                q("SELECT status, type, COUNT(*) FROM alphas GROUP BY 1, 2 ORDER BY 3 DESC")),
        Section("Alphas by region and delay", ["region", "delay", "alphas", "submitted", "avg IS sharpe", "max IS sharpe"],
                q("SELECT region, delay, COUNT(*), SUM(date_submitted IS NOT NULL), ROUND(AVG(is_sharpe), 2), "
                  "MAX(is_sharpe) FROM alphas GROUP BY 1, 2 ORDER BY 3 DESC")),
        Section("IS sharpe distribution", ["bucket", "alphas", "submitted"],
                q(f"SELECT {_bucket('is_sharpe', SHARPE_EDGES)}, COUNT(*), SUM(date_submitted IS NOT NULL) "
                  f"FROM alphas GROUP BY 1 ORDER BY MIN({_bucket_order('is_sharpe', SHARPE_EDGES)})")),
        Section("IS fitness distribution", ["bucket", "alphas", "submitted"],
                q(f"SELECT {_bucket('is_fitness', FITNESS_EDGES)}, COUNT(*), SUM(date_submitted IS NOT NULL) "
                  f"FROM alphas GROUP BY 1 ORDER BY MIN({_bucket_order('is_fitness', FITNESS_EDGES)})")),
        Section("Most failed IS checks", ["check", "FAIL", "WARNING", "PASS"],
                q("SELECT name, SUM(result='FAIL'), SUM(result='WARNING'), SUM(result='PASS') FROM alpha_checks "
                  "WHERE phase='IS' GROUP BY 1 HAVING SUM(result IN ('FAIL','WARNING')) > 0 ORDER BY 2 DESC, 3 DESC LIMIT 15")),
        Section("Datasets and data fields by region / delay", ["region", "delay", "universes", "datasets", "field rows"],
                q("SELECT d.region, d.delay, COUNT(DISTINCT d.universe), COUNT(DISTINCT d.dataset_id), "
                  "(SELECT COUNT(*) FROM datafields f WHERE f.region=d.region AND f.delay=d.delay) "
                  "FROM datasets d GROUP BY 1, 2 ORDER BY 4 DESC")),
        Section("Diversity (latest snapshot, region totals)", ["region", "alphas"],
                q("SELECT region, alpha_count FROM diversity_snapshots WHERE delay=-1 AND "
                  "snapshot_date=(SELECT MAX(snapshot_date) FROM diversity_snapshots) ORDER BY 2 DESC")),
    ]
    return sections


def format_section(s: Section) -> str:
    cells = [[str(h) for h in s.headers]] + [["" if v is None else str(v) for v in row] for row in s.rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(s.headers))]
    lines = [s.title, "-" * len(s.title)]
    for j, row in enumerate(cells):
        lines.append("  " + "  ".join(v.ljust(w) for v, w in zip(row, widths)))
        if j == 0:
            lines.append("  " + "  ".join("-" * w for w in widths))
    if not s.rows:
        lines.append("  (no data yet)")
    return "\n".join(lines)


# -- verify --------------------------------------------------------------------------------

@dataclass
class Check:
    name: str
    local: int | None
    remote: int | str | None
    status: str  # OK | MISMATCH | CAPPED | SKIPPED | ERROR
    note: str = ""


def _remote_count(client: BrainClient, path: str, params: dict[str, Any]) -> int:
    body = client.get(path, {**params, "limit": 1, "offset": 0}).json()
    return int(body.get("count") or 0)


def _compare(name: str, local: int, remote: int, cap: int | None = None, note: str = "") -> Check:
    if cap is not None and remote >= cap:
        status = "OK" if local >= cap else "CAPPED"
        return Check(name, local, f"{remote}+", status, note or "platform count is capped; exact check impossible")
    return Check(name, local, remote, "OK" if local == remote else "MISMATCH", note)


def verify_checks(conn: sqlite3.Connection, client: BrainClient, alpha_cfg: dict[str, Any]) -> list[Check]:
    one = lambda sql, *a: conn.execute(sql, a).fetchone()[0] or 0  # noqa: E731
    checks: list[Check] = []

    def attempt(name: str, fn) -> None:
        try:
            checks.append(fn())
        except ApiError as exc:
            checks.append(Check(name, None, None, "ERROR", str(exc)))

    for status in ("ACTIVE", "DECOMMISSIONED"):
        attempt(f"alphas status={status}", lambda s=status: _compare(
            f"alphas status={s}", one("SELECT COUNT(*) FROM alphas WHERE status=?", s),
            _remote_count(client, ALPHAS_PATH, {"status": s}), cap=10_000))
    attempt("alphas hidden", lambda: _compare(
        "alphas hidden", one("SELECT COUNT(*) FROM alphas WHERE hidden=1"),
        _remote_count(client, ALPHAS_PATH, {"hidden": "true"}), cap=10_000))
    if alpha_cfg.get("min_sharpe") is not None:
        v = alpha_cfg["min_sharpe"]
        attempt(f"alphas IS sharpe > {v}", lambda: _compare(
            f"alphas IS sharpe > {v}", one("SELECT COUNT(*) FROM alphas WHERE is_sharpe >= ?", v),
            _remote_count(client, ALPHAS_PATH, {"is.sharpe>": v}), cap=10_000))

    user_id = client.auth.state.user_id or "self"
    attempt("diversity total", lambda: _compare(
        "diversity total",
        one("SELECT SUM(alpha_count) FROM diversity_snapshots WHERE delay=-1 AND "
            "snapshot_date=(SELECT MAX(snapshot_date) FROM diversity_snapshots)"),
        int(client.get(f"/users/{user_id}/activities/diversity",
                       {"grouping": "region,delay,dataCategory"}).json().get("count") or 0),
        note="local value is from the last diversity sync"))

    all_combos = combos(conn) if one("SELECT COUNT(*) FROM settings_options") else []
    for combo in [all_combos[i] for i in sorted({0, len(all_combos) // 2, len(all_combos) - 1})] if all_combos else []:
        attempt(f"datasets {combo}", lambda c=combo: _compare(
            f"datasets {c}",
            one("SELECT COUNT(*) FROM datasets WHERE instrument_type=? AND region=? AND delay=? AND universe=?", *c.key()),
            _remote_count(client, "/data-sets", c.params())))

    samples = conn.execute(
        "SELECT instrument_type, region, delay, universe, dataset_id, field_count FROM datasets "
        "ORDER BY field_count DESC LIMIT 3").fetchall()
    for r in samples:
        name = f"datafields {r['region']}/D{r['delay']}/{r['universe']} {r['dataset_id']}"
        local = one("SELECT COUNT(*) FROM datafields WHERE instrument_type=? AND region=? AND delay=? AND universe=? "
                    "AND dataset_id=?", r["instrument_type"], r["region"], r["delay"], r["universe"], r["dataset_id"])
        if local == 0:
            checks.append(Check(name, 0, r["field_count"], "SKIPPED", "not synced yet"))
            continue
        attempt(name, lambda r=r, name=name, local=local: _compare(
            name, local, _remote_count(client, "/data-fields", {
                "instrumentType": r["instrument_type"], "region": r["region"], "delay": r["delay"],
                "universe": r["universe"], "dataset.id": r["dataset_id"]})))
    return checks
