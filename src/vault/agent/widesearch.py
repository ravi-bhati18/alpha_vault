"""Wide search: a code-mode session that plans a whole batch of simulations (docs/codemode.md).

I give a command or a research direction. The model reads the datasets of the target and picks a few (ten at
most), reads their data fields and takes many of them (two hundred or more), and writes expressions on them,
a thousand at most. Every expression carries the model's belief (1..5: how likely it shows a signal) and the
construction it belongs to (its family).

The expressions are a plan, not a queue. The engine orders the plan: high belief first, and spread over
fields, families and datasets before anything repeats. It feeds the simulation queue a few at a time, so the
plan shares the day with the other lanes, and it orders the rest again as results come in: a family or a
dataset that shows signals moves up, one that shows nothing moves back. The model is asked again at
checkpoints: it reads the results, drops what is dead, adds refinements, and writes the summary at the end.

Every simulation still goes through the engine's ordinary gate (quota, duplicates, the analyst, the diversity
caps). Nothing here talks to the platform.
"""

from __future__ import annotations

import heapq
import json
import logging
import sqlite3
from collections import Counter
from typing import TYPE_CHECKING, Any, Callable

from vault.agent.diversity import shape
from vault.agent.research import HELPER_FIELDS
from vault.analysis.expr import parse
from vault.storage.db import Transaction

if TYPE_CHECKING:
    from vault.agent.codemode import CodeMode
    from vault.agent.engine import Target

logger = logging.getLogger(__name__)

OPEN = ("requested", "running", "waiting")
NO_SIGNAL = ("weak", "vetoed", "neighbour")          # verdicts of a result that showed nothing
# The queue's gate said "not today" (a daily cap of the diversity gate): the expression stays in the plan.
DEFER = ("diversity: dataset", "diversity: field today")
PRIOR_HITS, PRIOR_WEIGHT = 0.25, 4.0                 # before any result: one in four shows a signal, worth 4 results
NOVEL = 1.15                                         # a field this agent never simulated here goes a little earlier
SAME_FAMILY, SAME_DATASET = 0.15, 0.10               # what one earlier pick of the same family / dataset costs the next

SYSTEM = """

THIS SESSION IS A WIDE SEARCH. You do not ask for simulations one by one. You build one PLAN of many expressions; \
the engine orders it (your belief first, spread over fields, families and datasets), queues it a few at a time and \
moves what shows signals forward. simulate() is not available here: use plan().

MORE TOOLS
- dataset_info(dataset_id) -> one dataset in full: description, fields by type, sample fields, what this agent \
already simulated on it, the research card when there is one.
- pick_dataset(dataset_id, why) -> take a dataset into the search; unpick_dataset(dataset_id) removes it again \
(only before the launch).
- plan(expression, belief=3, family="", why="", decay=None, neutralization=None) -> "planned" or \
"refused: reason" (plan_status() has the totals). belief is 1..5: how likely YOU think this expression shows a signal that fits the goal \
(5 = a clear economic reason and it fits the goal; 3 = plausible; 1 = a long shot). family names the construction \
("slow change, ranked", "surprise vs sector" ...): the same construction on another field is the same family.
- plan_status() -> the plan in numbers: datasets, fields, expressions, by family and by dataset, and the results \
once simulations ran (simulated, signals, best and average Sharpe).
- launch(why_fewer="") -> end the planning: the plan goes to the queue.
- drop(family="", dataset="") -> take the expressions of a family or a dataset that are not queued yet out of the plan.

HOW A WIDE SEARCH GOES
1. Understand the goal. In "thought" say what it asks for in terms you can measure and build (low turnover = slow \
data, long windows, decay; a theme = which kind of information). Everything after follows from this.
2. Datasets. Read datasets() with several searches and categories; dataset_info() the ones that could fit. Pick the \
ones that fit the goal: different kinds of information, not ten of a kind. Look at results(): what already failed here.
3. Fields. Read the fields of every picked dataset (fields(dataset=..., limit=500)). Take many: the search is wide. \
Leave out identifiers, flags and fields with poor coverage.
4. Expressions. Write several DIFFERENT constructions that fit the goal and the kind of field (a level, a change, \
an estimate, a count: each wants its own), and generate the plan with loops: field by field, family by family. \
Give belief honestly: it decides what is simulated first. Do not print every answer of plan(): count the answers \
(a Counter) and print the counts.
5. launch() when plan_status() shows the plan you want.
6. Later you are asked again with results in front of you. Read plan_status() with code: drop() what shows nothing, \
plan() refinements of what shows a signal (belief 5), note() what you learned. At the last step: finish(summary) \
with what worked, what did not, and where to look next."""


def stats(conn: sqlite3.Connection, sid: int) -> dict[str, Any]:
    """A session's plan in numbers, with the results of what was simulated."""
    rows = conn.execute(
        "SELECT p.status AS status, p.family AS family, p.dataset_id AS dataset_id, p.fields AS fields, c.status AS sim, "
        "c.sharpe AS sharpe, c.verdict AS verdict FROM code_plan p LEFT JOIN agent_candidates c ON c.cand_id = p.cand_id "
        "WHERE p.session_id = ?", (sid,)).fetchall()
    out = {"expressions": 0, "left": 0, "active": 0, "simulated": 0, "failed": 0, "refused": 0, "dropped": 0, "signals": 0,
           "best_sharpe": None}
    fields: set[str] = set()
    families: dict[str, dict[str, Any]] = {}
    datasets: dict[str, dict[str, Any]] = {}

    def group(table: dict[str, dict[str, Any]], key: str) -> dict[str, Any]:
        return table.setdefault(key, {"expressions": 0, "left": 0, "simulated": 0, "signals": 0, "best_sharpe": None,
                                      "sum": 0.0, "fields": set()})

    for r in rows:
        if r["status"] in ("dropped", "refused"):
            out[r["status"]] += 1
            continue
        names = [n for n in (r["fields"] or "").split(",") if n]
        fields.update(names)
        out["expressions"] += 1
        groups = (group(families, r["family"] or "-"), group(datasets, r["dataset_id"] or "-"))
        for g in groups:
            g["expressions"] += 1
            g["fields"].update(names)
        if r["status"] == "planned":
            out["left"] += 1
            for g in groups:
                g["left"] += 1
        elif r["sim"] in ("queued", "running"):
            out["active"] += 1
        elif r["sim"] == "done":
            hit = r["verdict"] is not None and r["verdict"] not in NO_SIGNAL
            sharpe = r["sharpe"]
            for g in (out, *groups):
                g["simulated"] += 1
                g["signals"] += int(hit)
                if sharpe is not None and (g["best_sharpe"] is None or sharpe > g["best_sharpe"]):
                    g["best_sharpe"] = sharpe
            for g in groups:
                g["sum"] += sharpe or 0.0
        else:
            out["failed"] += 1

    def listed(table: dict[str, dict[str, Any]], name: str) -> list[dict[str, Any]]:
        found = [{name: key, "expressions": g["expressions"], "fields": len(g["fields"]), "left": g["left"],
                  "simulated": g["simulated"], "signals": g["signals"], "best_sharpe": g["best_sharpe"],
                  "avg_sharpe": round(g["sum"] / g["simulated"], 3) if g["simulated"] else None} for key, g in table.items()]
        return sorted(found, key=lambda g: (-g["signals"], -g["expressions"], str(g[name])))

    out.update(fields=len(fields), families=listed(families, "family"), datasets=listed(datasets, "dataset_id"))
    return out


def picks_of(session: Any) -> dict[str, str]:
    try:
        return {str(p["dataset_id"]): str(p.get("why") or "") for p in json.loads(session["picks_json"] or "[]")}
    except (ValueError, TypeError, KeyError):
        return {}


def drop_rows(conn: sqlite3.Connection, sid: int, now: str, family: str = "", dataset: str = "") -> int:
    """Planned expressions that are not queued yet leave the plan: all of them, or a family's, or a dataset's."""
    return conn.execute(
        "UPDATE code_plan SET status = 'dropped', updated_at = ? WHERE session_id = ? AND status = 'planned' "
        "AND (? = '' OR family = ?) AND (? = '' OR dataset_id = ?)", (now, sid, family, family, dataset, dataset)).rowcount


class Wide:
    def __init__(self, codemode: "CodeMode"):
        self.cm = codemode
        self.e = codemode.e
        self.conn: sqlite3.Connection = codemode.conn
        self.ranked_at: dict[int, int] = {}        # session -> results that were in when its plan was last ordered
        self.notes: dict[int, str] = {}            # session -> what its queue is doing, for the dashboard
        self.feed_at = 0.0

    def c(self, key: str, default: Any) -> Any:
        return self.cm.c(f"wide.{key}", default)

    def limits(self, session: Any) -> dict[str, int]:
        return {"max_datasets": max(1, int(self.c("max_datasets", 10))), "min_fields": max(1, int(self.c("min_fields", 200))),
                "max_expressions": max(1, int(session["max_sims"] or self.c("max_expressions", 1000))),
                "max_per_field": max(1, int(self.c("max_per_field", 6)))}

    def budget(self, session: Any) -> tuple[int, int]:
        """(planning steps, all steps): the model plans, launches, and keeps at least one step to read results."""
        plan_steps = max(1, int(self.c("plan_steps", 6)))
        max_steps = max(2, int(session["max_steps"] or plan_steps + int(self.c("review_steps", 4))))
        return max(1, min(plan_steps, max_steps - 1)), max_steps

    # -- what a step starts from ---------------------------------------------------------------------

    def snapshot(self, session: Any) -> dict[str, Any]:
        sid = session["session_id"]
        keys, per_field, by_dataset, n = set(), Counter(), Counter(), 0
        for r in self.conn.execute("SELECT key, fields, dataset_id, status FROM code_plan WHERE session_id = ? "
                                   "AND status != 'dropped'", (sid,)):
            keys.add(r["key"])
            if r["status"] != "refused":
                n += 1
                per_field.update(x for x in (r["fields"] or "").split(",") if x)
                if r["status"] == "planned":
                    by_dataset[r["dataset_id"]] += 1
        phase = session["phase"] or "plan"
        plan_steps, max_steps = self.budget(session)
        return {"wide": True, "phase": phase, "picked": picks_of(session), "plan_keys": keys, "plan_n": n,
                "per_field": per_field, "planned_by_dataset": by_dataset, "limits": self.limits(session),
                "ask_first": bool(session["ask_first"]), "final": phase == "run" and session["steps"] + 1 >= max_steps,
                "last_plan_step": phase == "plan" and session["steps"] + 1 >= plan_steps,
                "ops": [], "plan": [], "drops": [], "launch": None}

    # -- what a program can call ---------------------------------------------------------------------

    def tools(self, sid: int, target: "Target", holder: dict[str, Any], db: Callable[[], sqlite3.Connection],
              rows: Callable[..., list[dict[str, Any]]], wide: bool) -> dict[str, Callable[..., Any]]:
        co = target.combo
        market = (co.region, co.delay, co.universe)
        known: dict[str, str | None] = {}

        def dataset_of(name: str) -> str | None:
            if name not in known:
                row = db().execute("SELECT dataset_id FROM datafields WHERE field_id = ? AND region = ? AND delay = ? "
                                   "AND universe = ?", (name, *market)).fetchone()
                known[name] = row[0] if row else None
            return known[name]

        def dataset_info(dataset_id: str) -> dict[str, Any]:
            dataset_id = str(dataset_id or "").strip()[:80]
            found = rows("SELECT dataset_id, name, category_id AS category, field_count AS fields, user_count AS users, "
                         "alpha_count AS alphas, coverage, substr(description, 1, 1500) AS description FROM datasets "
                         "WHERE dataset_id = ? AND region = ? AND delay = ? AND universe = ?", (dataset_id, *market), 1)
            if not found:
                return {"error": f"no dataset {dataset_id} in {co.region} delay {co.delay} {co.universe}"}
            info = found[0]
            info["field_types"] = rows("SELECT type, COUNT(*) AS fields, ROUND(AVG(coverage), 3) AS avg_coverage FROM datafields "
                                       "WHERE dataset_id = ? AND region = ? AND delay = ? AND universe = ? GROUP BY type",
                                       (dataset_id, *market), 10)
            info["sample_fields"] = rows("SELECT field_id, type, coverage, substr(description, 1, 120) AS description FROM datafields "
                                         "WHERE dataset_id = ? AND region = ? AND delay = ? AND universe = ? ORDER BY coverage DESC "
                                         "LIMIT 8", (dataset_id, *market), 8)
            marks = ", ".join("?" for _ in NO_SIGNAL)
            info["simulated_here"] = rows(
                f"SELECT COUNT(*) AS simulations, SUM(verdict IS NOT NULL AND verdict NOT IN ({marks})) AS signals, "
                "MAX(sharpe) AS best_sharpe FROM agent_candidates WHERE status = 'done' AND dataset_id = ? AND region = ? "
                "AND delay = ?", (*NO_SIGNAL, dataset_id, co.region, co.delay), 1)[0]
            card = rows("SELECT prior, mechanism, horizon, skip, reason FROM dataset_cards WHERE dataset_id = ?", (dataset_id,), 1)
            info["card"] = card[0] if card else None
            return info

        if not wide:
            return {"dataset_info": dataset_info}
        limits = holder["limits"]

        def pick_dataset(dataset_id: str, why: str = "") -> str:
            dataset_id = str(dataset_id or "").strip()[:80]
            picked = holder["picked"]
            if dataset_id in picked:
                return "picked already"
            if holder["final"]:
                return "refused: this is the last step"
            row = db().execute("SELECT name, field_count FROM datasets WHERE dataset_id = ? AND region = ? AND delay = ? "
                               "AND universe = ?", (dataset_id, *market)).fetchone()
            if row is None:
                return f"refused: no dataset {dataset_id} in this target"
            if len(picked) >= limits["max_datasets"]:
                return f"refused: {len(picked)} datasets are picked, that is the limit"
            picked[dataset_id] = str(why or "")[:300]
            holder["ops"].append(("pick", dataset_id, picked[dataset_id]))
            return f"picked ({len(picked)} of {limits['max_datasets']}): {row[0]}, {row[1]} fields"

        def forget(gone: list[dict[str, Any]]) -> None:
            for item in gone:
                holder["plan_keys"].discard(item["key"])
                for name in item["fields"]:
                    holder["per_field"][name] -= 1
                    if holder["per_field"][name] <= 0:
                        del holder["per_field"][name]

        def unpick_dataset(dataset_id: str) -> str:
            dataset_id = str(dataset_id or "").strip()[:80]
            if holder["phase"] != "plan":
                return "refused: the plan is launched; drop(dataset=...) takes its remaining expressions out"
            if holder["picked"].pop(dataset_id, None) is None:
                return "refused: not picked"
            holder["ops"].append(("unpick", dataset_id))
            forget([i for i in holder["plan"] if i["dataset_id"] == dataset_id])
            holder["plan"] = [i for i in holder["plan"] if i["dataset_id"] != dataset_id]
            holder["plan_n"] -= holder["planned_by_dataset"].pop(dataset_id, 0)
            for name in [n for n in holder["per_field"] if dataset_of(n) == dataset_id]:
                del holder["per_field"][name]
            return "removed, with its planned expressions"

        def plan(expression: str, belief: Any = 3, family: str = "", why: str = "", decay: Any = None,
                 neutralization: Any = None) -> str:
            if holder["final"]:
                return "refused: this is the last step: nothing more can be planned"
            n = holder["plan_n"] + len(holder["plan"])
            if n >= limits["max_expressions"]:
                return f"refused: the plan is full ({n} expressions)"
            expr = self.cm.tidy(expression)
            problem = self.cm.expression_error(expr, target, db())
            if problem:
                return f"refused: {problem}"
            names = [f for f in parse(expr).fields if f not in target.groups]
            core = [f for f in names if f not in HELPER_FIELDS] or names
            for name in core:
                home = dataset_of(name)
                if home not in holder["picked"]:
                    return f"refused: {name} is in dataset {home}, which is not picked"
            for name in core:
                if holder["per_field"][name] >= limits["max_per_field"]:
                    return f"refused: {name} is in {limits['max_per_field']} planned expressions already: take other fields"
            decay = decay if type(decay) is int and 0 <= decay <= 512 else None
            neut = str(neutralization).upper()[:40] if isinstance(neutralization, str) and neutralization else None
            key = f"{expr}|{'' if decay is None else decay}|{neut or ''}"
            if key in holder["plan_keys"]:
                return "refused: planned already"
            score = float(belief) if isinstance(belief, (int, float)) and not isinstance(belief, bool) else 3.0
            holder["plan_keys"].add(key)
            holder["per_field"].update(core)
            holder["plan"].append({"expr": expr, "decay": decay, "neutralization": neut, "key": key,
                                   "belief": min(5.0, max(1.0, score)), "why": str(why or "")[:300],
                                   "family": " ".join(str(family or "").split())[:60] or shape(expr, set(names))[:60],
                                   "dataset_id": dataset_of(core[0]), "fields": core})
            return "planned"

        def plan_status() -> dict[str, Any]:
            found = stats(db(), sid)
            found.update(phase=holder["phase"], limits=dict(limits), planned_in_this_step=len(holder["plan"]),
                         expressions=holder["plan_n"] + len(holder["plan"]), fields=len(holder["per_field"]),
                         picked=[{"dataset_id": k, "why": v} for k, v in holder["picked"].items()],
                         families=found["families"][:40])
            return found

        def launch(why_fewer: str = "") -> str:
            if holder["phase"] != "plan":
                return "refused: the plan is launched already"
            n, used = holder["plan_n"] + len(holder["plan"]), len(holder["per_field"])
            if not n:
                return "refused: nothing is planned"
            reason = " ".join(str(why_fewer or "").split())[:300]
            if used < limits["min_fields"] and not reason:
                room = limits["max_datasets"] - len(holder["picked"])
                return (f"refused: the plan uses {used} data fields, a wide search wants {limits['min_fields']} or more. "
                        f"Take more fields of the picked datasets ({room} more datasets may be picked), or call "
                        "launch(why_fewer='...') with the reason there are no more that fit.")
            holder["launch"] = reason or "ok"
            where = "waits for the user's go" if holder["ask_first"] else "goes to the queue"
            return f"the plan of {n} expressions on {used} fields of {len(holder['picked'])} datasets {where} after this step"

        def drop(family: str = "", dataset: str = "") -> str:
            family, dataset = " ".join(str(family or "").split())[:60], str(dataset or "").strip()[:80]
            if not family and not dataset:
                return "refused: name a family or a dataset"
            gone = [i for i in holder["plan"] if (not family or i["family"] == family) and (not dataset or i["dataset_id"] == dataset)]
            forget(gone)
            out = {id(g) for g in gone}
            holder["plan"] = [i for i in holder["plan"] if id(i) not in out]
            waiting = 0
            if (family, dataset) not in holder["drops"]:
                holder["drops"].append((family, dataset))
                waiting = db().execute(
                    "SELECT COUNT(*) FROM code_plan WHERE session_id = ? AND status = 'planned' AND (? = '' OR family = ?) "
                    "AND (? = '' OR dataset_id = ?)", (sid, family, family, dataset, dataset)).fetchone()[0]
                holder["plan_n"] -= waiting
            return f"dropped {len(gone) + waiting} planned expressions"

        def simulate(*_args: Any, **_kwargs: Any) -> str:
            return "refused: a wide search plans its simulations: use plan(expression, belief, family, why)"

        return {"dataset_info": dataset_info, "pick_dataset": pick_dataset, "unpick_dataset": unpick_dataset, "plan": plan,
                "plan_status": plan_status, "launch": launch, "drop": drop, "simulate": simulate}

    # -- the prompt ----------------------------------------------------------------------------------

    def prompt_lines(self, session: Any, ctx: dict[str, Any]) -> list[str]:
        sid, limits = session["session_id"], ctx["limits"]
        plan_steps, max_steps = self.budget(session)
        step = session["steps"] + 1
        found = stats(self.conn, sid)
        lines = [f"LIMITS OF THIS WIDE SEARCH: up to {limits['max_datasets']} datasets, {limits['min_fields']} data fields or more, "
                 f"up to {limits['max_expressions']} expressions, at most {limits['max_per_field']} expressions per field."]
        if ctx["phase"] == "plan":
            lines += [f"PHASE: PLANNING, step {step} of {plan_steps}."
                      + (" This is the LAST planning step: complete the plan and call launch()." if ctx["last_plan_step"] else "")]
        else:
            through = found["left"] == 0 and found["active"] == 0
            lines += [f"PHASE: THE PLAN IS RUNNING. Step {step} of {max_steps}."
                      + (" This is the LAST step: read the results, note() what you learned, and finish(summary)."
                         if ctx["final"] else
                         " Everything planned is simulated. Read the results: plan() refinements of what showed a signal "
                         "(they are queued after this step), or finish(summary) when there is nothing to refine."
                         if through else
                         " Read the results: drop() what shows nothing, plan() refinements of what shows a signal. "
                         "The plan goes on after this step.")]
        picked = ctx["picked"]
        lines += [f"DATASETS PICKED ({len(picked)}): " + ("; ".join(f"{k} ({v[:80]})" for k, v in picked.items()) or "none yet")]
        lines += [f"PLAN: {found['expressions']} expressions on {found['fields']} data fields. Not queued yet: {found['left']}; "
                  f"in the queue: {found['active']}; simulated: {found['simulated']} ({found['signals']} with a signal, best Sharpe "
                  f"{found['best_sharpe']}); refused by the queue's gate: {found['refused']}; dropped: {found['dropped']}."]
        refused = self.conn.execute("SELECT refused, COUNT(*) FROM code_plan WHERE session_id = ? AND status = 'refused' "
                                    "GROUP BY 1 ORDER BY 2 DESC LIMIT 6", (sid,)).fetchall()
        if refused:
            lines += ["REFUSED BY THE QUEUE'S GATE (expressions | reason): do not plan these again as they were"]
            lines += [f"{n} | {str(reason or 'refused')[:160]}" for reason, n in refused]
        for title, name, table in (("BY FAMILY", "family", found["families"]), ("BY DATASET", "dataset_id", found["datasets"])):
            if found["simulated"] and table:
                lines += [f"{title} (expressions | not queued yet | simulated | signals | best Sharpe | average Sharpe)"]
                lines += [f"{str(g[name])[:60]} | {g['expressions']} | {g['left']} | {g['simulated']} | {g['signals']} | "
                          f"{g['best_sharpe']} | {g['avg_sharpe']}" for g in table[:25]]
        return lines

    # -- applying a step (the engine's thread, inside its transaction) ---------------------------------

    def apply(self, session: Any, ctx: dict[str, Any], ended: bool, broke: bool = False) -> tuple[str, list[str], str | None]:
        """Carry out what the program asked for. Returns the session's status, lines for the step's output, and
        an error when the session cannot go on. `broke` = the step's program stopped with an error."""
        sid, now, limits = session["session_id"], self.e.now_iso(), ctx["limits"]
        phase = session["phase"] or "plan"
        picked = picks_of(session)
        for op in ctx["ops"]:
            if op[0] == "pick" and len(picked) < limits["max_datasets"]:
                picked.setdefault(op[1], op[2])
            elif op[0] == "unpick" and phase == "plan" and picked.pop(op[1], None) is not None:
                drop_rows(self.conn, sid, now, dataset=op[1])
        for family, dataset in ctx["drops"]:
            drop_rows(self.conn, sid, now, family, dataset)
        have = self.conn.execute("SELECT COUNT(*) FROM code_plan WHERE session_id = ? AND status IN ('planned', 'queued')",
                                 (sid,)).fetchone()[0]
        added = 0
        for item in ctx["plan"]:
            if have + added >= limits["max_expressions"] or item["dataset_id"] not in picked:
                continue
            added += self.conn.execute(
                "INSERT INTO code_plan(session_id, expression, decay, neutralization, key, belief, family, why, dataset_id, fields, "
                "status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'planned', ?, ?) "
                "ON CONFLICT(session_id, key) DO UPDATE SET status = 'planned', belief = excluded.belief, family = excluded.family, "
                "why = excluded.why, rank = NULL, updated_at = excluded.updated_at WHERE code_plan.status = 'dropped'",
                (sid, item["expr"], item["decay"], item["neutralization"], item["key"], item["belief"], item["family"],
                 item["why"], item["dataset_id"], ",".join(item["fields"]), now, now)).rowcount
        found = stats(self.conn, sid)
        lines = [f"[plan] {found['expressions']} expressions on {found['fields']} data fields of {len(picked)} picked datasets"
                 + (f" ({added} added in this step)" if added else "")]
        status, error, note = "running", None, None
        if phase == "plan":
            over = ended or ctx["last_plan_step"]
            if ctx["launch"] or (over and found["left"]):
                phase, status = ("approve" if session["ask_first"] else "run"), "waiting"
                note = ctx["launch"] if ctx["launch"] not in (None, "ok") else None
                if not ctx["launch"]:
                    note = "launched by the engine: the planning steps were used up"
                lines += ["[plan] waits for the user's go on the Code mode tab" if phase == "approve"
                          else "[plan] launched: the engine orders it and feeds the queue"]
                self.e.event("info", f"code session {sid}: wide search planned, {found['expressions']} expressions on "
                                     f"{found['fields']} fields of {len(picked)} datasets"
                                     + (" (waits for your go)" if phase == "approve" else ""))
            elif over and broke and not ended and session["steps"] + 2 < self.budget(session)[1]:
                # the last planning step broke on an error before anything was planned: the model reads the error
                # and plans in the next step (it comes out of the steps kept for reading results)
                lines += ["[plan] this step stopped with an error and nothing is planned yet: one more planning step"]
            elif over:
                status, error = "failed", "the planning steps ended and no expression was planned"
        elif ended or ctx["final"]:
            left = drop_rows(self.conn, sid, now)
            if left:
                lines += [f"[plan] the session ends: {left} expressions that were not queued yet are dropped"]
            status = "done"
        elif not added and not found["left"] and not found["active"]:
            # everything planned is simulated and this review planned nothing new: asking again would repeat it
            lines += ["[plan] everything is simulated and nothing new was planned: the search is finished"]
            status = "done"
        else:
            status = "waiting"
        self.conn.execute("UPDATE code_sessions SET phase = ?, picks_json = ?, launch_note = COALESCE(?, launch_note), reviewed = ? "
                          "WHERE session_id = ?",
                          (phase, json.dumps([{"dataset_id": k, "why": v} for k, v in picked.items()]), note,
                           found["simulated"], sid))
        return status, lines, error

    # -- between steps -------------------------------------------------------------------------------

    def due(self, session: Any) -> bool:
        """Is it time to ask the model again? Closes the session when its plan is through and no step is left."""
        sid, phase = session["session_id"], session["phase"] or "plan"
        if phase == "plan":
            return True
        if phase == "approve":
            self.notes[sid] = "waits for your go"
            return False
        found = stats(self.conn, sid)
        steps_left = self.budget(session)[1] - session["steps"]
        if found["left"] == 0 and found["active"] == 0:
            if steps_left > 0:
                return True
            with Transaction(self.conn):
                self.cm._close(sid, "done", summary=self.numbers(found))
            return False
        return steps_left > 1 and found["simulated"] - session["reviewed"] >= int(self.c("review_every", 200))

    @staticmethod
    def numbers(found: dict[str, Any]) -> str:
        best = [f"{g['family']} ({g['signals']} of {g['simulated']})" for g in found["families"] if g["signals"]][:4]
        return (f"Wide search finished: {found['expressions']} expressions on {found['fields']} data fields, "
                f"{found['simulated']} simulated, {found['signals']} with a signal, best Sharpe {found['best_sharpe']}. "
                + (f"Signals came from: {'; '.join(best)}." if best else "No family showed a signal."))[:1500]

    # -- ordering the plan ---------------------------------------------------------------------------

    @staticmethod
    def evidence(found: dict[str, Any]) -> Callable[[str, str], float]:
        """How much a family and a dataset have earned so far, against the session's own average (1 = no news)."""
        base = (found["signals"] + PRIOR_HITS * PRIOR_WEIGHT) / (found["simulated"] + PRIOR_WEIGHT)
        tables = ({g["family"]: g for g in found["families"]}, {g["dataset_id"]: g for g in found["datasets"]})

        def one(g: dict[str, Any] | None) -> float:
            if not g or not g["simulated"]:
                return 1.0
            return ((g["signals"] + PRIOR_WEIGHT * base) / (g["simulated"] + PRIOR_WEIGHT)) / base

        return lambda family, dataset: min(3.0, max(0.2, one(tables[0].get(family)) * one(tables[1].get(dataset))))

    def rank(self, session: Any, found: dict[str, Any]) -> int:
        """Order what is not queued yet: belief times evidence first, and every field, family and dataset gets
        its turn before one of them comes again."""
        sid = session["session_id"]
        rows = self.conn.execute("SELECT plan_id, belief, family, dataset_id, fields FROM code_plan WHERE session_id = ? "
                                 "AND status = 'planned' ORDER BY plan_id", (sid,)).fetchall()
        if not rows:
            return 0
        earned = self.evidence(found)
        try:
            ever = self.e.diversity._load_ever()
        except Exception:      # ordering must never stop the agent
            ever = Counter()
        market = (session["region"], session["delay"], session["universe"])
        field_n, family_n, dataset_n = Counter(), Counter(), Counter()
        for r in self.conn.execute("SELECT fields FROM code_plan WHERE session_id = ? AND status = 'queued'", (sid,)):
            field_n.update(x for x in (r["fields"] or "").split(",") if x)
        items = []
        for r in rows:
            names = [x for x in (r["fields"] or "").split(",") if x]
            fresh = NOVEL if names and not any(ever[(*market, n)] for n in names) else 1.0
            items.append((r["plan_id"], float(r["belief"] or 3.0) * earned(r["family"] or "-", r["dataset_id"] or "-") * fresh,
                          names, r["family"] or "-", r["dataset_id"] or "-"))

        # An expression's place: its base, divided once for every time its field, its family and its dataset were
        # taken before it. Expressions of one family and dataset differ only by base and field, so each such group
        # keeps its own heap and a pick looks at the best of every group: a thousand expressions order in a moment.
        def own(i: int) -> float:
            return items[i][1] / (1.0 + max((field_n[n] for n in items[i][2]), default=0))

        groups: dict[tuple[str, str], list[tuple[float, int, int]]] = {}
        for i, item in enumerate(items):
            groups.setdefault((item[3], item[4]), []).append((-own(i), item[0], i))
        for heap in groups.values():
            heapq.heapify(heap)
        order = []
        while groups:
            best = None
            for key, heap in groups.items():
                while True:                  # a field was taken since this was put in: its value fell, look again
                    value, plan_id, i = heap[0]
                    now = -own(i)
                    if now <= value + 1e-12:
                        break
                    heapq.heapreplace(heap, (now, plan_id, i))
                shared = (1.0 + SAME_FAMILY * family_n[key[0]]) * (1.0 + SAME_DATASET * dataset_n[key[1]])
                found_here = (value / shared, plan_id, i, key)
                if best is None or found_here[:2] < best[:2]:
                    best = found_here
            _, plan_id, i, key = best
            heapq.heappop(groups[key])
            if not groups[key]:
                del groups[key]
            order.append(plan_id)
            field_n.update(items[i][2])
            family_n[key[0]] += 1
            dataset_n[key[1]] += 1
        self.conn.executemany("UPDATE code_plan SET rank = ? WHERE plan_id = ?", [(n, plan_id) for n, plan_id in enumerate(order, 1)])
        self.ranked_at[sid] = found["simulated"]
        return len(order)

    # -- feeding the queue ---------------------------------------------------------------------------

    def feed(self) -> bool:
        """Queue the next expressions of every running plan. Called at every step of the engine; never waits."""
        now = self.e.clock()
        if now < self.feed_at:
            return False
        self.feed_at = now + float(self.c("feed_gap_seconds", 2))
        try:
            sessions = self.conn.execute(
                f"SELECT * FROM code_sessions WHERE mode = 'wide' AND phase = 'run' AND status IN ({', '.join('?' for _ in OPEN)}) "
                "ORDER BY session_id", OPEN).fetchall()
        except sqlite3.OperationalError:       # a database from before the wide search
            return False
        worked = False
        for session in sessions:
            try:
                worked = self._feed(session) or worked
            except Exception:                  # a bug here must never stop the agent
                logger.exception("wide search: the plan of session %s could not be fed", session["session_id"])
                self.notes[session["session_id"]] = "the queue could not be fed (see logs/)"
        return worked

    def _hold(self, ahead: int) -> str | None:
        """Why no expression may be queued right now, or None."""
        if self.e.quota_left() <= 0:
            return "today's simulations are used up"
        wide = "code_session IN (SELECT session_id FROM code_sessions WHERE mode = 'wide')"
        day = self.e.today()
        started = self.conn.execute(f"SELECT COUNT(*) FROM agent_candidates WHERE sim_day = ? AND {wide}", (day,)).fetchone()[0]
        waiting = self.conn.execute(f"SELECT COUNT(*) FROM agent_candidates WHERE status = 'queued' AND {wide}").fetchone()[0]
        cap = int(self.c("max_sims_per_day", 2000))
        if started + waiting >= cap:
            return f"today's {cap} simulations of wide searches are used"
        others = self.conn.execute(f"SELECT COUNT(*) FROM agent_candidates WHERE status = 'queued' AND free = 0 "
                                   f"AND (code_session IS NULL OR NOT {wide})").fetchone()[0]
        if others:      # other work is waiting: the plan takes its share of the day's simulations, not all of them
            total = self.conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE sim_day = ?", (day,)).fetchone()[0]
            share = min(1.0, max(0.05, float(self.c("share_of_slots", 0.6))))
            if started + ahead >= share * total + int(self.c("queue_ahead", 30)):
                return f"other work has its turn (a wide search takes {round(share * 100)}% of the simulations)"
        return None

    def _feed(self, session: Any) -> bool:
        sid = session["session_id"]
        ahead = self.conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE code_session = ? AND status IN ('queued', 'running')",
                                  (sid,)).fetchone()[0]
        room = int(self.c("queue_ahead", 30)) - ahead
        if room <= 0:
            self.notes[sid] = f"{ahead} in the queue"
            return False
        hold = self._hold(ahead)
        if hold:
            self.notes[sid] = f"holding: {hold}"
            return False
        target = self.cm.target_of(session)
        if target is None:
            self.notes[sid] = "holding: the agent has no target to work in"
            return False
        today = self.e.today()
        unordered = self.conn.execute("SELECT 1 FROM code_plan WHERE session_id = ? AND status = 'planned' AND rank IS NULL LIMIT 1",
                                      (sid,)).fetchone()
        found = None
        if unordered or sid not in self.ranked_at:
            found = stats(self.conn, sid)
        else:
            done = self.conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE code_session = ? AND status = 'done'", (sid,)).fetchone()[0]
            if done - self.ranked_at[sid] >= int(self.c("reorder_every", 50)):
                found = stats(self.conn, sid)
        chunk = max(1, min(room, int(self.c("feed_chunk", 10))))
        queued = 0
        with Transaction(self.conn):
            if found is not None:
                self.rank(session, found)
            rows = self.conn.execute("SELECT * FROM code_plan WHERE session_id = ? AND status = 'planned' AND COALESCE(defer_day, '') != ? "
                                     "ORDER BY rank LIMIT ?", (sid, today, chunk * 2)).fetchall()
            base, now = float(self.c("priority", 82)), self.e.now_iso()
            for n, row in enumerate(rows):
                if queued >= chunk:
                    break
                cand_id, refused = self.cm._queue(sid, target, {"expr": row["expression"], "decay": row["decay"],
                                                                "neutralization": row["neutralization"], "why": row["why"]},
                                                  priority=base + 0.99 * (1.0 - n / max(len(rows), 1)))
                if cand_id:
                    queued += 1
                    self.conn.execute("UPDATE code_plan SET status = 'queued', cand_id = ?, updated_at = ? WHERE plan_id = ?",
                                      (cand_id, now, row["plan_id"]))
                elif refused and refused.startswith("today's simulations"):
                    break
                elif refused and refused.startswith(DEFER):
                    self.conn.execute("UPDATE code_plan SET defer_day = ?, refused = ?, updated_at = ? WHERE plan_id = ?",
                                      (today, refused[:200], now, row["plan_id"]))
                else:
                    self.conn.execute("UPDATE code_plan SET status = 'refused', refused = ?, updated_at = ? WHERE plan_id = ?",
                                      ((refused or "refused")[:200], now, row["plan_id"]))
            if queued:
                self.conn.execute("UPDATE code_sessions SET sims = sims + ?, updated_at = ? WHERE session_id = ?", (queued, now, sid))
        left = self.conn.execute("SELECT COUNT(*) FROM code_plan WHERE session_id = ? AND status = 'planned'", (sid,)).fetchone()[0]
        self.notes[sid] = (f"{ahead + queued} in the queue, {left} to come" if rows or not left
                           else f"the remaining {left} wait for tomorrow: a daily cap of the diversity gate is reached")
        return bool(queued)


__all__ = ["Wide", "stats", "picks_of", "drop_rows", "SYSTEM", "NO_SIGNAL"]
