"""AQP lab: which of my alphas to tag for the Alpha Quality Project competition, and what to write about them
(docs/aqp.md).

The lab reads only this vault: the competition's dates from the last platform sync, my alphas, their checks,
their robustness verdicts. It makes no platform call and changes nothing there: tagging an alpha and pasting its
description stay things I do myself on the platform.

What the lab knows about the competition is what the platform told this vault: the cycle and its dates, and the
announcement's line "Tag your best USA Alphas (max 3)". The eligibility rules are in the competition's FAQ, which
needs my BRAIN sign-in; I paste it on the AQP tab, set the pool from it, and the model reads it with the alphas.

A suggestion is built in three parts:
1. the pool: my alphas that fit the pool I set (region, status, dates, delay), without a failed check;
2. measured quality: each alpha's rank inside that pool on Sharpe, fitness, turnover, drawdown, margin,
   simplicity and what it kept out of sample. Ranks only: no threshold of the platform is assumed;
3. the idea: a model I allowed to see my alphas reads the best ones and rates the reasoning behind each
   (is there an economic idea, does the expression implement it, would it hold up), then writes the description
   of the ones chosen. The picks must be different ideas: a pick that shares its data with a better one is marked down.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from typing import Any, Callable

from vault.agent.describe import Describer
from vault.agent.llm import LLMChain, LLMError
from vault.agent.research import HELPER_FIELDS
from vault.analysis.expr import parse

GROUPS = {"country", "industry", "subindustry", "currency", "market", "sector", "exchange"}
# The lab's own weighting of what it measured (not the competition's scoring, which the FAQ describes).
WEIGHTS = {"sharpe": 0.20, "fitness": 0.20, "turnover": 0.15, "drawdown": 0.15, "margin": 0.10, "simple": 0.10, "os": 0.10}
DEFAULTS = {"region": "USA", "max_tags": 3, "statuses": ["ACTIVE", "UNSUBMITTED"], "only_this_cycle": False,
            "delay": None, "shortlist": 12, "idea_weight": 0.5}

SYSTEM = """You review alphas for a quantitative research competition about alpha QUALITY on WorldQuant BRAIN. \
You are shown a researcher's own alphas (Fast Expressions with their settings and in-sample statistics) and what \
each data field means. Judge the IDEA behind each alpha, not its numbers:
- Is there an economic or behavioural reason the signal should exist? Say it in one sentence.
- Does the expression implement that idea plainly, or is it a pile of operators tuned until the numbers looked good?
- Would it plausibly hold out of sample (sensible horizon, turnover that fits the data's speed, no look at one period)?
idea_score: 5 = a clear mechanism, plainly implemented; 3 = plausible but vague or over-built; 1 = no idea visible.
Be strict: most alphas are a 2 or a 3. Where the user's pasted FAQ of the competition says what counts, follow it."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"alphas": {"type": "array", "items": {
        "type": "object",
        "properties": {"ref": {"type": "string"}, "idea": {"type": "string"}, "idea_score": {"type": "integer"},
                       "strengths": {"type": "string"}, "concerns": {"type": "string"}},
        "required": ["ref", "idea", "idea_score", "strengths", "concerns"], "additionalProperties": False}}},
    "required": ["alphas"], "additionalProperties": False,
}

WRITE_SYSTEM = """You write the description of an alpha for its author to paste on WorldQuant BRAIN. Plain, exact \
English; no praise, no numbers that are not given to you, nothing you cannot see in the expression. Three parts, each \
on its own line, in this form:
Idea: the economic or behavioural reason, in one or two sentences.
Rationale for data used: what each data field measures and why it fits the idea.
Rationale for operators used: what each main operator does to the data here, in the order it is applied.
Where the user's pasted FAQ of the competition asks for another form or other content, follow the FAQ."""

WRITE_SCHEMA = {
    "type": "object",
    "properties": {"descriptions": {"type": "array", "items": {
        "type": "object", "properties": {"ref": {"type": "string"}, "description": {"type": "string"}},
        "required": ["ref", "description"], "additionalProperties": False}}},
    "required": ["descriptions"], "additionalProperties": False,
}


def store_get(conn: sqlite3.Connection, key: str, default: Any = None) -> Any:
    try:
        row = conn.execute("SELECT value FROM lab_store WHERE key = ?", (key,)).fetchone()
    except sqlite3.OperationalError:
        return default
    if not row or row[0] is None:
        return default
    try:
        return json.loads(row[0])
    except ValueError:
        return default


def store_set(conn: sqlite3.Connection, key: str, value: Any, now: str) -> None:
    conn.execute("INSERT INTO lab_store(key, value, updated_at) VALUES (?, ?, ?) ON CONFLICT(key) DO UPDATE SET "
                 "value = excluded.value, updated_at = excluded.updated_at", (key, json.dumps(value), now))


def rules(conn: sqlite3.Connection, cfg: dict[str, Any] | None) -> dict[str, Any]:
    """The pool I set: config/agent.yaml `aqp`, then what I saved on the tab."""
    out = {**DEFAULTS, **{k: v for k, v in (cfg or {}).items() if k in DEFAULTS}, **(store_get(conn, "aqp.settings", {}) or {})}
    out["statuses"] = [s for s in (out.get("statuses") or []) if s in ("ACTIVE", "UNSUBMITTED")] or ["ACTIVE"]
    out["max_tags"] = max(1, min(int(out.get("max_tags") or 3), 20))
    out["region"] = str(out.get("region") or "USA").upper()
    out["delay"] = out["delay"] if out.get("delay") in (0, 1) else None
    return out


def cycle(conn: sqlite3.Connection, today: str) -> dict[str, Any] | None:
    """The AQP cycle from the last platform sync: the one running today, else the newest one."""
    try:
        row = conn.execute("SELECT raw_json, snapshot_date FROM platform_snapshots WHERE kind = 'competitions' "
                           "ORDER BY snapshot_date DESC LIMIT 1").fetchone()
    except sqlite3.OperationalError:
        return None
    if not row:
        return None
    try:
        items = json.loads(row[0]).get("results") or []
    except (ValueError, AttributeError):
        return None
    found = [c for c in items if isinstance(c, dict) and ("alpha quality" in str(c.get("name") or "").lower()
                                                           or str(c.get("id") or "").upper().startswith("AQP"))]
    if not found:
        return None
    found.sort(key=lambda c: str(c.get("startDate") or ""), reverse=True)
    now = [c for c in found if str(c.get("startDate") or "")[:10] <= today <= str(c.get("endDate") or "")[:10]]
    c = (now or found)[0]
    return {"id": c.get("id"), "name": c.get("name"), "start": str(c.get("startDate") or "")[:10],
            "end": str(c.get("endDate") or "")[:10], "faq": c.get("faq"), "status": c.get("status"),
            "running": bool(now), "synced": row[1]}


def fields_of(expression: str) -> list[str]:
    return [f for f in parse(expression or "").fields if f not in GROUPS and f not in HELPER_FIELDS]


def pool(conn: sqlite3.Connection, r: dict[str, Any], cyc: dict[str, Any] | None) -> list[dict[str, Any]]:
    marks = ", ".join("?" for _ in r["statuses"])
    where, args = [f"a.status IN ({marks})", "a.type = 'REGULAR'", "a.region = ?", "a.regular_code IS NOT NULL",
                   "a.is_sharpe IS NOT NULL"], [*r["statuses"], r["region"]]
    if r["delay"] is not None:
        where.append("a.delay = ?")
        args.append(r["delay"])
    if r["only_this_cycle"] and cyc and cyc.get("start"):
        where.append("substr(COALESCE(a.date_submitted, a.date_created), 1, 10) BETWEEN ? AND ?")
        args += [cyc["start"], cyc["end"] or "9999"]
    # An unsubmitted alpha is a candidate only without a failed check, and only the stronger ones are worth reading.
    where.append("(a.status = 'ACTIVE' OR NOT EXISTS (SELECT 1 FROM alpha_checks k WHERE k.alpha_id = a.alpha_id AND k.result = 'FAIL'))")
    rows = conn.execute(
        f"""SELECT a.alpha_id, a.status, a.universe, a.delay, a.decay, a.neutralization, a.truncation, a.regular_code AS expression,
                   a.description, a.operator_count, a.is_sharpe AS sharpe, a.is_fitness AS fitness, a.is_turnover AS turnover,
                   a.is_returns AS returns, a.is_drawdown AS drawdown, a.is_margin AS margin, a.os_is_sharpe_ratio AS os_kept,
                   a.date_created, a.date_submitted,
                   (SELECT k.verdict FROM robust_checks k WHERE k.alpha_id = a.alpha_id AND k.status = 'done'
                    ORDER BY k.check_id DESC LIMIT 1) AS robust
            FROM alphas a WHERE {' AND '.join(where)} ORDER BY +a.is_sharpe DESC LIMIT 400""", args).fetchall()
    return [dict(x) for x in rows]


def measure(rows: list[dict[str, Any]]) -> None:
    """Each alpha's place inside the pool, 0..1 per measure (1 = best), and the weighted sum of what is known."""
    def place(key: str, higher: bool) -> dict[str, float]:
        have = sorted((r[key], r["alpha_id"]) for r in rows if isinstance(r.get(key), (int, float)))
        if len(have) < 2:
            return {a: 0.5 for _, a in have}
        return {a: (i / (len(have) - 1) if higher else 1 - i / (len(have) - 1)) for i, (_, a) in enumerate(have)}

    for r in rows:
        r["simple"] = r.get("operator_count")
    places = {"sharpe": place("sharpe", True), "fitness": place("fitness", True), "turnover": place("turnover", False),
              "drawdown": place("drawdown", False), "margin": place("margin", True), "simple": place("simple", False),
              "os": place("os_kept", True)}
    for r in rows:
        parts = {k: round(p[r["alpha_id"]], 3) for k, p in places.items() if r["alpha_id"] in p}
        weight = sum(WEIGHTS[k] for k in parts) or 1.0
        score = sum(WEIGHTS[k] * v for k, v in parts.items()) / weight
        if r.get("robust") == "submit":            # my own robustness check said so
            score = min(1.0, score + 0.10)
        elif r.get("robust") == "drop":
            score *= 0.5
        r["parts"], r["measured"] = parts, round(score, 4)


def choose(rows: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """The n best that are different ideas: sharing data with a better pick costs up to half the score."""
    left, picks = sorted(rows, key=lambda r: -r["score"]), []
    while left and len(picks) < n:
        def worth(r: dict[str, Any]) -> float:
            mine = set(r["fields"])
            overlap = max((len(mine & set(p["fields"])) / max(1, len(mine | set(p["fields"]))) for p in picks), default=0.0)
            r["overlap"] = round(overlap, 2)
            return r["score"] * (1 - 0.5 * overlap)
        best = max(left, key=worth)
        worth(best)
        left.remove(best)
        picks.append(best)
    return picks


def _block(conn: sqlite3.Connection, rows: list[dict[str, Any]], region: str, faq: str) -> list[str]:
    lines = []
    if faq:
        lines += ["THE COMPETITION'S FAQ, as the user pasted it (the rules of this competition; the user's alphas below are "
                  "what to judge)", faq[:6000], ""]
    for r in rows:
        lines += [f"{r['ref']}: {r['expression'][:700]}",
                  f"  settings: {r['universe']}, delay {r['delay']}, decay {r['decay']}, neutralization {r['neutralization']} | "
                  f"sharpe {r['sharpe']}, fitness {r['fitness']}, turnover {r['turnover']}, drawdown {r['drawdown']}, margin {r['margin']}"]
        for f in r["fields"][:8]:
            d = conn.execute("SELECT dataset_name, description FROM datafields WHERE field_id = ? AND region = ? LIMIT 1",
                             (f, region)).fetchone()
            lines.append(f"  field {f}: {(d[1] if d and d[1] else 'no description')[:160]}" + (f" [{d[0]}]" if d and d[0] else ""))
        lines.append("")
    return lines


def suggest(conn: sqlite3.Connection, cfg: dict[str, Any] | None, chain: LLMChain | None, today: str, now: Callable[[], str],
            log: Callable[[str, Any, str | None], None] | None = None) -> dict[str, Any]:
    """One run. Returns {pool, picks, others, planner, note}; raises nothing a caller must handle but sqlite errors."""
    r, cyc = rules(conn, cfg), cycle(conn, today)
    rows = pool(conn, r, cyc)
    if not rows:
        return {"pool": 0, "picks": [], "others": [], "planner": "rules", "cycle": cyc,
                "note": f"No alpha of yours fits the pool ({r['region']}, {' + '.join(r['statuses'])}). Sync your alphas, or widen the pool."}
    for x in rows:
        x["fields"] = fields_of(x["expression"])
    measure(rows)
    short = sorted(rows, key=lambda x: -x["measured"])[:int(r["shortlist"])]
    for i, x in enumerate(short, 1):
        x["ref"], x["score"] = f"A{i}", x["measured"]
    faq = str(store_get(conn, "aqp.faq", "") or "")
    planner, note = "rules", None
    allowed = [p for p in (chain.providers if chain else [])
               if getattr(p, "share_track_record", False) and getattr(p, "available", lambda: True)()]
    if not allowed:
        note = ("Ranked by the measured numbers only: no LLM provider is allowed to see your alphas. Tick 'sees my alphas' "
                "for one provider under Settings to have the ideas judged and the descriptions written.")
    else:
        judge = LLMChain(allowed, chain.clock)
        try:
            reply = judge.ask_json(SYSTEM, "\n".join(_block(conn, short, r["region"], faq)
                                                     + ["Rate every alpha above (ref A1 ...)."]), JUDGE_SCHEMA, "review")
            if log:
                log("judge", reply, None)
            by_ref = {str(a.get("ref")): a for a in (reply.data or {}).get("alphas") or [] if isinstance(a, dict)}
            weight = max(0.0, min(float(r["idea_weight"]), 1.0))
            for x in short:
                a = by_ref.get(x["ref"])
                if a:
                    idea = max(1, min(int(a.get("idea_score") or 1), 5))
                    x.update(idea=str(a.get("idea") or "")[:400], idea_score=idea, strengths=str(a.get("strengths") or "")[:400],
                             concerns=str(a.get("concerns") or "")[:400])
                    x["score"] = round((1 - weight) * x["measured"] + weight * (idea - 1) / 4, 4)
            planner = f"{reply.provider}:{reply.model}"
        except LLMError as exc:
            note = f"Ranked by the measured numbers only: no model answered ({str(exc)[:200]})."
            if log:
                log("judge", None, str(exc))
    picks = choose(short, r["max_tags"])
    describer = Describer(conn)
    for x in picks:                       # a description from the vault's own rules, replaced below when a model writes one
        try:
            x["text"] = describer.build(x["expression"], region=r["region"], delay=x["delay"], universe=x["universe"], stage="aqp")
        except Exception:
            x["text"] = ""
        x["text_by"] = "rules"
    if planner != "rules" and picks:
        try:
            lines = _block(conn, picks, r["region"], faq)
            for x in picks:
                if x.get("idea"):
                    lines.append(f"{x['ref']} idea as judged: {x['idea']}")
            reply = LLMChain(allowed, chain.clock).ask_json(
                WRITE_SYSTEM, "\n".join(lines + ["", "Write the description of every alpha above."]), WRITE_SCHEMA, "plan")
            if log:
                log("write", reply, None)
            by_ref = {str(d.get("ref")): str(d.get("description") or "") for d in (reply.data or {}).get("descriptions") or []
                      if isinstance(d, dict)}
            for x in picks:
                if len(by_ref.get(x["ref"], "")) >= 60:
                    x["text"], x["text_by"] = by_ref[x["ref"]][:3000], f"{reply.provider}:{reply.model}"
        except LLMError as exc:
            note = f"The descriptions are the vault's own (no model wrote them: {str(exc)[:160]})."
            if log:
                log("write", None, str(exc))
    keep = ("alpha_id", "ref", "status", "universe", "delay", "decay", "neutralization", "expression", "sharpe", "fitness",
            "turnover", "drawdown", "margin", "os_kept", "robust", "parts", "measured", "score", "idea", "idea_score",
            "strengths", "concerns", "overlap", "fields", "text", "text_by", "description", "date_submitted")
    slim = lambda x: {k: x.get(k) for k in keep if x.get(k) is not None}      # noqa: E731
    chosen = {x["alpha_id"] for x in picks}
    return {"pool": len(rows), "picks": [slim(x) for x in picks], "planner": planner, "note": note, "cycle": cyc,
            "others": [slim(x) for x in sorted(short, key=lambda x: -x["score"]) if x["alpha_id"] not in chosen][:8]}


def days_left(cyc: dict[str, Any] | None, today: str) -> int | None:
    if not cyc or not cyc.get("end"):
        return None
    try:
        return (datetime.fromisoformat(cyc["end"]) - datetime.fromisoformat(today)).days
    except ValueError:
        return None
