"""The agent's report: what the last days of simulations found, readable in a minute (docs/report.md).

Read-only and local: it counts what is in this vault's `agent_candidates` and makes no platform call and no
model call. Everything is a count or a ranking of the agent's own results; nothing here is a rule of the platform.

A report covers the last `days` quota days (the day a simulation was started on, as the agent counts its quota):
- the totals: simulated, failed, passed every check of the simulation, ready to submit;
- the best alphas that passed every check, by Sharpe;
- the same numbers by data category and by region, so it shows where results come from;
- which checks failed most, and which errors stopped simulations;
- what is waiting in the queue;
- a few plain observations drawn from those numbers.
"""

from __future__ import annotations

import sqlite3
from collections import Counter
from datetime import date, timedelta
from typing import Any

PASSED = "status = 'done' AND fails = '' AND sharpe IS NOT NULL AND COALESCE(verdict, '') != 'neighbour'"
CATEGORY = "(SELECT d.category_id FROM datasets d WHERE d.dataset_id = c.dataset_id LIMIT 1)"
MIN_FOR_A_RATE = 20         # a pass rate of fewer simulations than this says little: no observation is drawn from it


def build(conn: sqlite3.Connection, today: str, days: int = 1, top: int = 10) -> dict[str, Any]:
    days = max(1, min(int(days), 90))
    last = date.fromisoformat(today)
    today, since = last.isoformat(), (last - timedelta(days=days - 1)).isoformat()
    one = lambda sql, *a: conn.execute(sql, a).fetchone()[0] or 0      # noqa: E731
    # both dates were just made by date.isoformat(), so they are written into the SQL as they are
    base = f"FROM agent_candidates c WHERE c.sim_day BETWEEN '{since}' AND '{today}'"
    totals = {
        "simulated": one(f"SELECT COUNT(*) {base} AND c.status IN ('done', 'failed')"),
        "done": one(f"SELECT COUNT(*) {base} AND c.status = 'done'"),
        "failed": one(f"SELECT COUNT(*) {base} AND c.status = 'failed'"),
        "passed": one(f"SELECT COUNT(*) {base} AND {PASSED}"),
        "ready": one(f"SELECT COUNT(*) {base} AND c.verdict = 'ready'"),
    }
    best = [dict(r) for r in conn.execute(
        f"SELECT c.alpha_id, c.region, c.delay, c.universe, {CATEGORY} AS category, c.dataset_id, c.field_id, c.sharpe, "
        f"c.fitness, c.turnover, c.verdict, c.expression {base} AND {PASSED} ORDER BY c.sharpe DESC LIMIT ?", (top,))]

    def grouped(key: str) -> list[dict[str, Any]]:
        rows = conn.execute(
            f"SELECT {key} AS k, COUNT(*) AS sims, SUM(CASE WHEN {PASSED} THEN 1 ELSE 0 END) AS passed, "
            f"ROUND(MAX(c.sharpe), 2) AS best {base} AND c.status = 'done' GROUP BY k ORDER BY passed DESC, sims DESC")
        return [{"name": r["k"] or "unknown", "sims": r["sims"], "passed": r["passed"] or 0, "best": r["best"],
                 "rate": round((r["passed"] or 0) / r["sims"], 4) if r["sims"] else 0.0} for r in rows]

    categories, regions = grouped(CATEGORY), grouped("c.region || ' D' || c.delay")
    checks: Counter = Counter()
    for (fails,) in conn.execute(f"SELECT c.fails {base} AND c.status = 'done' AND c.fails != ''"):
        checks.update(f for f in str(fails).split(",") if f)
    errors = [{"error": r[0] or "no message", "count": r[1]} for r in conn.execute(
        f"SELECT SUBSTR(c.error, 1, 140), COUNT(*) {base} AND c.status = 'failed' GROUP BY 1 ORDER BY 2 DESC LIMIT 5")]
    queue = [{"stage": r[0], "count": r[1]} for r in conn.execute(
        "SELECT stage, COUNT(*) FROM agent_candidates WHERE status = 'queued' GROUP BY stage ORDER BY 2 DESC")]
    report = {"today": today, "since": since, "days": days, "totals": totals, "best": best, "categories": categories[:12],
              "regions": regions[:12], "checks": [{"check": k, "count": v} for k, v in checks.most_common(8)],
              "errors": errors, "queue": queue}
    report["notes"] = observations(report, categories)
    return report


def observations(report: dict[str, Any], categories: list[dict[str, Any]]) -> list[str]:
    """Plain sentences drawn from the numbers above. Each one names the numbers it stands on."""
    t, notes = report["totals"], []
    if not t["simulated"]:
        return ["No simulation was started in this period. If the agent runs, look at the top of the page: "
                "it may be paused, out of quota, signed out, or running the SuperAlpha lab only."]
    if t["failed"] and t["failed"] >= 0.2 * t["simulated"]:
        notes.append(f"{t['failed']} of {t['simulated']} simulations ended in an error ({t['failed'] / t['simulated']:.0%}): "
                     "see the errors below before letting it run on.")
    rated = [c for c in categories if c["sims"] >= MIN_FOR_A_RATE]
    if rated:
        top = max(rated, key=lambda c: (c["rate"], c["passed"]))
        if top["passed"]:
            notes.append(f"Most productive data category: {top['name']} ({top['passed']} of {top['sims']} passed every check, "
                         f"{top['rate']:.0%}).")
        dry = [c for c in rated if not c["passed"] and c["sims"] >= 2 * MIN_FOR_A_RATE]
        if dry:
            notes.append("Nothing passed in: " + ", ".join(f"{c['name']} ({c['sims']} simulations)" for c in dry[:4]) + ".")
    if report["checks"] and t["done"]:
        first = report["checks"][0]
        notes.append(f"The check that failed most: {first['check']} ({first['count']} of {t['done']} finished simulations).")
    if t["passed"] and not t["ready"]:
        notes.append(f"{t['passed']} alphas passed every check of the simulation, none is marked ready yet: the overfitting "
                     "guard and the correlation checks come after (correlation only when you press Check corr).")
    if not report["queue"]:
        notes.append("The queue is empty: the agent has nothing waiting to simulate.")
    return notes


def markdown(report: dict[str, Any]) -> str:
    t = report["totals"]
    span = "today" if report["days"] == 1 else f"the last {report['days']} days"
    out = [f"# Alpha Vault report: {span} ({report['since']} to {report['today']})", "",
           f"- Simulated: {t['simulated']} ({t['failed']} ended in an error)",
           f"- Passed every check of the simulation: {t['passed']}",
           f"- Ready to submit: {t['ready']}", ""]
    if report["notes"]:
        out += ["## In short", *[f"- {n}" for n in report["notes"]], ""]

    def table(title: str, head: list[str], rows: list[list[Any]]) -> None:
        if rows:
            out.extend([f"## {title}", "| " + " | ".join(head) + " |", "|" + "---|" * len(head),
                        *["| " + " | ".join("" if v is None else str(v).replace("|", "/") for v in r) + " |" for r in rows], ""])

    table("Best alphas that passed every check", ["Alpha", "Market", "Category", "Sharpe", "Fitness", "Turnover", "Expression"],
          [[b["alpha_id"], f"{b['region']} D{b['delay']} {b['universe']}", b["category"], b["sharpe"], b["fitness"], b["turnover"],
            (b["expression"] or "")[:110]] for b in report["best"]])
    for title, key in (("By data category", "categories"), ("By region", "regions")):
        table(title, ["Name", "Simulated", "Passed", "Pass rate", "Best Sharpe"],
              [[c["name"], c["sims"], c["passed"], f"{c['rate']:.0%}", c["best"]] for c in report[key]])
    table("Checks that failed most", ["Check", "Times"], [[c["check"], c["count"]] for c in report["checks"]])
    table("Errors", ["Message", "Times"], [[e["error"], e["count"]] for e in report["errors"]])
    table("Waiting in the queue", ["Stage", "Simulations"], [[q["stage"], q["count"]] for q in report["queue"]])
    return "\n".join(out).rstrip() + "\n"
