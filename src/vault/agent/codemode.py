"""Code mode: research done by a model that writes programs instead of plans (docs/codemode.md).

A session has a goal (typed by me, or one of my research directions). The model works in steps. In each step
it writes a small program; the program runs in the sandbox (vault.agent.sandbox) against read-only research
tools: the fields and datasets of the target, the operators, what the agent already simulated and how it went,
a query language over the vault's research tables. The program can check expressions, ask for simulations, and
define functions; a function it asks to keep is loaded into every later session, so the agent builds its own
tool set over time. Simulations go through the engine's ordinary gate (quota, duplicates, the analyst), and
their results are there when the model writes its next step.

Nothing here talks to the platform, and no program writes to the database: a program only leaves requests
(simulate, note, keep a tool, finish), and the engine's own thread carries them out.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from typing import TYPE_CHECKING, Any, Callable

from vault.agent import directions
from vault.agent import programs
from vault.agent.analyst import preflight
from vault.agent.llm import LLMChain, LLMError, build_chain, chain_signature
from vault.agent.platform_rules import SUPPORT_FIELDS
from vault.agent.research import HELPER_FIELDS, Researcher, exclusion_reason, tidy_expression
from vault.agent.sandbox import Sandbox, clean
from vault.agent.team import beside
from vault.agent import widesearch
from vault.analysis.expr import parse
from vault.storage.db import Transaction

if TYPE_CHECKING:
    from vault.agent.engine import Engine, Target

logger = logging.getLogger(__name__)

OPEN = ("requested", "running", "waiting")
TABLES = ("datasets", "datafields", "operators", "agent_candidates", "research_sessions", "hypotheses", "lessons",
          "dataset_cards", "field_cards", "code_sessions", "code_steps", "code_tools", "code_plan", "research_directions")
OWN_TABLES = ("alphas", "alpha_checks")      # my own alphas: only for providers I allowed to see them
# Never readable from a program: identifiers of alphas on the platform and whole raw answers.
HIDDEN = {"alpha_id", "self_corr_with", "region_json", "parent_id", "children_json", "raw_json", "raw_ref", "author",
          "sig", "batch_id", "error_detail"}
NOT_FOR_PROVIDER = "the providers in use are not allowed to see the user's own alphas (Settings: 'sees my alphas')"

SYSTEM = """You are a quantitative researcher on WorldQuant BRAIN, working in CODE MODE. You do not answer with a \
plan. You work in steps: in every step you write one small program, it runs in a sandbox against the user's research \
vault, and you read what it printed before you write the next step.

THE LANGUAGE is a small part of Python: numbers, strings, f-strings, lists, dicts, sets, tuples, if / for / while, \
def and lambda, comprehensions, try / except. Already there, without import: len, range, min, max, sum, sorted, abs, \
round, enumerate, zip, map, filter, any, all, print, Counter, defaultdict, math.sqrt / log / exp ..., stats.mean / \
median / stdev / quantiles / correlation / linear_regression, json.dumps / json.loads. There is NO import, no class, \
no file, no network, no str.format (use f-strings), and no attribute access except the usual methods of str, list, \
dict and set. Variables and functions you define stay for your next steps. A tool's name cannot be used as a variable \
name. A program has a budget of steps and seconds: read a few hundred rows, not a whole table. sum() adds numbers \
only, stats works on lists of numbers, and values may not nest deeper than 40 levels.

TOOLS (functions; they return lists and dicts of plain values)
- target() -> the market you work in: region, delay, universe, default decay / neutralization / truncation, the valid \
neutralizations, the group fields.
- datasets(search="", category="", limit=30) -> datasets of the target: dataset_id, name, category, fields, users, \
alphas, coverage, description.
- fields(search="", dataset="", type="", limit=40) -> data fields of the target: field_id, dataset_id, type (MATRIX / \
VECTOR / GROUP), coverage, users, alphas, description. search looks in the id and the description.
- operators(search="") -> name, category, definition, description.
- results(search="", dataset="", min_sharpe=None, limit=40) -> what this agent already simulated in the target: \
expression, sharpe, fitness, turnover, returns, drawdown, margin, decay, neutralization, verdict, fails (failed checks).
- my_alphas(search="", status="", limit=40) -> the user's own alphas in the region (only when the user allows it).
- sql(query, *params) -> rows of one SELECT over the research tables; tables() lists them with their columns. \
Write joins with ON (NATURAL and USING are not available).
- check(expression) -> "" when the expression can be simulated, else the reason it cannot.
- simulate(expression, decay=None, neutralization=None, why="") -> "requested" or "refused: reason". The simulation \
runs after your program ends; its result is there in a later step.
- sims(limit=1000, best_first=False) -> the simulations of this session with their results (status queued / running / done / failed); all of them, in the order they were asked for, or the best Sharpe first.
- note(text) -> write down a finding worth keeping.
- dataset_info(dataset_id) -> one dataset in full: description, fields by type, sample fields, what this agent \
already simulated on it.
- keep_tool(name, doc) -> keep a function you defined at the top level: it is loaded into every later session. \
Its default values must be constants, and it must stand on its own (it may call tools and built-ins).
- finish(summary) -> end the session.

HOW TO WORK
1. Look before you write: read the fields, what was already simulated here and how it went. Count, compare, rank.
2. Build tools: when you need an analysis twice, write a function for it and keep it with keep_tool.
3. Form a hypothesis with an economic reason. Write a few DIFFERENT constructions for it, check() them, simulate() them.
4. Read the results with code and decide: refine what shows a signal, change the construction, or drop the idea. \
The same expression with another window is the same idea; an identical one is refused.
5. When the goal is met or you are out of ideas: finish("what you found, what worked, what did not").
Print only what you need to read: the output is cut after a few thousand characters.

EXPRESSIONS are BRAIN Fast Expressions: operators from operators(), data fields from fields(), group fields from \
target()["groups"]. A VECTOR field goes through a vec_ operator (vec_avg, vec_sum ...) first. Sparse data wants \
ts_backfill. Sharpe, fitness and turnover are the in-sample statistics of the simulation; "fails" lists the platform \
checks an alpha did not pass.

Answer with JSON: "thought" (one or two sentences: what this step is for), "code" (the program), "done" (true only \
when the session is finished) and "summary" (the session's result when done, else "")."""

STEP_SCHEMA = {
    "type": "object",
    "properties": {"thought": {"type": "string"}, "code": {"type": "string"}, "done": {"type": "boolean"},
                   "summary": {"type": "string"}},
    "required": ["thought", "code", "done", "summary"],
    "additionalProperties": False,
}


def request_session(conn: sqlite3.Connection, goal: str, now: str, *, direction_id: int | None = None,
                    target: str | None = None, max_steps: int | None = None, max_sims: int | None = None,
                    wide: bool = False, ask_first: bool = False) -> int | None:
    """Ask for a session (the dashboard, or the agent itself). The agent starts it at its next step.
    `wide` = a wide search (vault.agent.widesearch): the session plans a whole batch; `max_sims` is then the
    largest plan, and with `ask_first` the plan waits for my go before it is queued."""
    goal = " ".join(str(goal or "").split())[:1500]
    if len(goal) < 8:
        return None
    region = delay = universe = None
    parts = str(target or "").split("|")
    if len(parts) == 3 and parts[1].lstrip("-").isdigit():
        region, delay, universe = parts[0], int(parts[1]), parts[2]
    else:                                   # no target chosen: the market the goal names ("in the EUR region, top 800")
        named = directions.market_in(conn, goal)
        if named:
            region, delay, universe = named["region"], named["delay"], named["universe"]
    new = conn.execute(
        "INSERT INTO code_sessions(goal, direction_id, status, region, delay, universe, max_steps, max_sims, created_at, updated_at) "
        "VALUES (?, ?, 'requested', ?, ?, ?, ?, ?, ?, ?)",
        (goal, direction_id, region, delay, universe, max_steps, max_sims, now, now)).lastrowid
    if wide:
        conn.execute("UPDATE code_sessions SET mode = 'wide', phase = 'plan', ask_first = ? WHERE session_id = ?",
                     (int(bool(ask_first)), new))
    return new


class CodeMode:
    def __init__(self, engine: "Engine"):
        self.e = engine
        self.conn: sqlite3.Connection = engine.conn
        self.llm: Any = None                      # tests: one object that answers
        self._chain: LLMChain | None = None
        self._chain_sig: str | None = None
        self.task: dict[str, Any] | None = None
        self.boxes: dict[int, Sandbox] = {}       # a session's names and functions stay between its steps
        self.fails: dict[int, int] = {}
        self.next_at = 0.0
        self.state = "idle"
        self.wide = widesearch.Wide(self)         # sessions that plan a whole batch (vault.agent.widesearch)

    def c(self, key: str, default: Any) -> Any:
        return self.e.c(f"codemode.{key}", default)

    def enabled(self) -> bool:
        return bool(self.c("enabled", True)) and self.e.regular

    def chain(self) -> LLMChain:
        if self.llm is not None:
            if self._chain is None:
                llm = self.llm
                for attr, value in (("name", "llm"), ("kind", "custom"), ("share_track_record", True)):
                    if not hasattr(llm, attr):
                        setattr(llm, attr, value)
                self._chain = LLMChain([llm], self.e.clock)
            return self._chain
        cfg = dict(self.e.c("research", {}) or {})
        sig = chain_signature(cfg)
        if self._chain is None or sig != self._chain_sig:
            self._chain, self._chain_sig = build_chain(cfg, self.e.clock), sig
        return self._chain

    def calls_today(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM llm_calls WHERE day = ? AND ok = 1 AND purpose = 'code'",
                                 (self.e.today(),)).fetchone()[0]

    def summary(self) -> dict[str, Any]:
        open_ = self.conn.execute(f"SELECT COUNT(*) FROM code_sessions WHERE status IN ({', '.join('?' for _ in OPEN)})",
                                  OPEN).fetchone()[0]
        return {"enabled": self.enabled(), "state": self.state, "open": open_, "llm_calls_today": self.calls_today(),
                "llm_calls_cap": int(self.c("max_llm_calls_per_day", 60)),
                "wide": {str(sid): text for sid, text in list(self.wide.notes.items())[-6:]}}

    # -- the loop: never waits -----------------------------------------------------------------------

    def step(self) -> bool:
        if not self.enabled():
            return False
        return self.wide.feed() | self._step()       # a running plan feeds the queue whatever the model is doing

    def _step(self) -> bool:
        now = self.e.clock()
        if self.task is not None:
            task = self.task
            if not task["future"].done():
                if now > task["deadline"]:           # its thread ends with the agent; the session tries again later
                    self.task = None
                    self._problem(task["session_id"], "no answer in time", 300.0)
                return True
            self.task = None
            try:
                self._finish(task)
            except Exception:                        # a bug here must never stop the agent
                logger.exception("code mode: the step of session %s could not be applied", task["session_id"])
                self._problem(task["session_id"], "the step could not be applied (see logs/)", 600.0)
            return True
        if now < self.next_at:
            return self.next_at - now <= 30.0        # the pause between two steps is work in motion; a long wait is not
        session = self._next_session()
        if session is None:
            return False
        self._advance(session)
        return self.task is not None

    def _next_session(self) -> sqlite3.Row | None:
        rows = self.conn.execute(f"SELECT * FROM code_sessions WHERE status IN ({', '.join('?' for _ in OPEN)}) "
                                 "ORDER BY session_id", OPEN).fetchall()
        if not rows:
            rows = self._auto()
        waiting = 0
        for row in rows:
            if _mode(row) == "wide":             # its plan runs by itself; the model is asked at checkpoints
                if self.wide.due(row):
                    return row
                waiting += 1
                continue
            if row["status"] == "waiting":
                left = self.conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE code_session = ? AND status IN "
                                         "('queued', 'running')", (row["session_id"],)).fetchone()[0]
                waited = self.conn.execute("SELECT (julianday(?) - julianday(updated_at)) * 1440.0 FROM code_sessions "
                                           "WHERE session_id = ?", (self.e.now_iso(), row["session_id"])).fetchone()[0] or 0.0
                if left and waited < float(self.c("wait_minutes", 90)):
                    waiting += 1
                    continue
            return row
        self.state = f"waiting for the simulations of {waiting} session(s)" if waiting else "idle"
        return None

    def _auto(self) -> list[sqlite3.Row]:
        """`codemode.auto_sessions_per_day`: the agent starts sessions itself, on my active direction or on its focus."""
        per_day = int(self.c("auto_sessions_per_day", 0))
        if per_day <= 0 or not self.e.targets:
            return []
        today = self.conn.execute("SELECT COUNT(*) FROM code_sessions WHERE substr(created_at, 1, 10) = substr(?, 1, 10)",
                                  (self.e.now_iso(),)).fetchone()[0]
        if today >= per_day or not self.chain().ready():
            return []
        direction = directions.pick(self.conn)
        target = self.e.targets[today % len(self.e.targets)]
        goal = direction["text"] if direction else (
            f"Find a new alpha in {target.combo.region} that is different from what this agent already simulated: "
            "look for data fields nobody here has used, and for constructions that worked on similar data.")
        with Transaction(self.conn):       # on my direction, a session the agent starts is what one I start is
            request_session(self.conn, goal, self.e.now_iso(), direction_id=direction["direction_id"] if direction else None,
                            target=target.key, wide=bool(direction and self.c("wide.default", True)))
        return self.conn.execute("SELECT * FROM code_sessions WHERE status = 'requested' ORDER BY session_id").fetchall()

    def _problem(self, session_id: int, message: str, wait: float) -> None:
        self.fails[session_id] = self.fails.get(session_id, 0) + 1
        self.next_at = self.e.clock() + wait
        self.state = f"waiting: {message[:120]}"
        if self.fails[session_id] >= int(self.c("max_failures", 4)):
            with Transaction(self.conn):
                self._close(session_id, "failed", error=message[:400])

    def _close(self, session_id: int, status: str, summary: str | None = None, error: str | None = None) -> None:
        self.conn.execute("UPDATE code_sessions SET status = ?, summary = COALESCE(?, summary), error = ?, updated_at = ? "
                          "WHERE session_id = ?", (status, summary, error, self.e.now_iso(), session_id))
        try:                                         # what a wide search had not queued yet is not queued any more
            widesearch.drop_rows(self.conn, session_id, self.e.now_iso())
        except sqlite3.OperationalError:
            pass
        self.wide.notes.pop(session_id, None)
        self.boxes.pop(session_id, None)
        self.fails.pop(session_id, None)
        self.e.event("info" if status == "done" else "warning",
                     f"code session {session_id} {status}: {(summary or error or '')[:240]}")

    def target_of(self, session: sqlite3.Row) -> "Target | None":
        """Where a session works. The market I chose or named in its goal, also when it is outside the agent's
        focus (I asked for it); with only a region named, that region's target of the focus, else its universe
        with the most data in the vault; with nothing named, the agent's first target."""
        region, delay, universe = session["region"], session["delay"], session["universe"]
        if region and universe and delay is not None:
            for t in self.e.targets:
                if t.key == f"{region}|{delay}|{universe}":
                    return t
            named = self.e.test_target(region, int(delay), universe)
            if named is not None:
                return named
        for t in self.e.targets:
            co = t.combo
            if region in (None, co.region) and delay in (None, co.delay) and universe in (None, co.universe):
                return t
        if region:
            for row in self.conn.execute(
                    "SELECT delay, universe FROM datafields WHERE region = ? AND (? IS NULL OR delay = ?) AND (? IS NULL OR universe = ?) "
                    "GROUP BY 1, 2 ORDER BY (delay = 1) DESC, COUNT(*) DESC", (region, delay, delay, universe, universe)).fetchall():
                named = self.e.test_target(region, int(row[0]), row[1])
                if named is not None:
                    return named
            return None                              # a region I named with no data here: never another region instead
        return self.e.targets[0] if self.e.targets else None

    def _advance(self, session: sqlite3.Row) -> None:
        sid, now = session["session_id"], self.e.clock()
        target = self.target_of(session)
        if target is None:
            named = " ".join(str(x) for x in (session["region"], None if session["delay"] is None else f"delay {session['delay']}",
                                              session["universe"]) if x)
            where = (f"no data fields of {named} are in the vault yet: sync them (vault sync datafields), "
                     "or choose another target" if session["region"] else
                     "the agent has no target to work in (Research tab: where the agent works)")
            with Transaction(self.conn):
                self._close(sid, "failed", error=where)
            return
        co = target.combo
        if not session["steps"] and self.conn.execute(
                "SELECT 1 FROM datafields WHERE region = ? AND delay = ? AND universe = ? LIMIT 1",
                (co.region, co.delay, co.universe)).fetchone() is None:
            with Transaction(self.conn):
                self._close(sid, "failed", error=f"no data fields of {co.region} delay {co.delay} {co.universe} are in the vault "
                                                 "yet: sync them (vault sync datafields), or choose another target")
            return
        wide = _mode(session) == "wide"
        max_steps = self.wide.budget(session)[1] if wide else int(session["max_steps"] or self.c("max_steps", 12))
        if session["steps"] >= max_steps:
            last = self.conn.execute("SELECT thought FROM code_steps WHERE session_id = ? ORDER BY n DESC LIMIT 1", (sid,)).fetchone()
            with Transaction(self.conn):
                self._close(sid, "done", summary=f"Step limit reached ({max_steps}). Last step: {(last[0] if last else '') or ''}"[:600])
            return
        if self.calls_today() >= int(self.c("max_llm_calls_per_day", 60)):
            self.state, self.next_at = "daily call budget of code mode used", now + 600
            return
        chain = self.chain()
        if not chain.ready():
            self.state, self.next_at = "waiting for an LLM provider", now + max(min(chain.retry_in(), 900.0), 60.0)
            return
        co = target.combo
        with Transaction(self.conn):
            self.conn.execute("UPDATE code_sessions SET status = 'running', region = ?, delay = ?, universe = ?, updated_at = ? "
                              "WHERE session_id = ?", (co.region, co.delay, co.universe, self.e.now_iso(), sid))
        share = all(getattr(p, "share_track_record", False) for p in chain.providers
                    if getattr(p, "available", lambda: True)())
        ctx: dict[str, Any] = {"sims": [], "notes": [], "keep": [], "finish": None, "db": None, "deadline": 0.0}
        max_sims = int(session["max_sims"] or self.c("max_sims", 40))
        ctx["sims_left"] = max(0, min(max_sims - session["sims"], int(self.c("sims_per_step", 10)), self.e.quota_left()))
        if wide:
            ctx.update(self.wide.snapshot(session))
        box = self.boxes.get(sid)
        if box is None:
            box = self.boxes[sid] = Sandbox(self.tools(sid, target, ctx, share, wide), max_ops=int(self.c("max_ops", 400_000)),
                                            max_seconds=float(self.c("max_seconds", 20)), max_output=int(self.c("max_output", 6000)))
            box.ctx_holder = ctx                 # the tools of this box read each step's requests from this dict
            for row in self.conn.execute("SELECT name, source FROM code_tools WHERE enabled = 1 ORDER BY name").fetchall():
                problem = box.define(row["source"])
                if problem:
                    logger.warning("code mode: kept tool %s does not load: %s", row["name"], problem)
        else:
            box.ctx_holder.clear()
            box.ctx_holder.update(ctx)
            ctx = box.ctx_holder
        prompt = self._prompt(session, target, box, ctx["sims_left"], max_steps)
        errors: list[tuple[str, str]] = []
        path = next((r[2] for r in self.conn.execute("PRAGMA database_list") if r[1] == "main"), "")
        system = SYSTEM + (widesearch.SYSTEM if wide else "")
        future = beside(self._work, chain, system, prompt, box, ctx, path, share, errors)
        self.task = {"future": future, "session_id": sid, "target": target, "ctx": ctx, "errors": errors, "box": box,
                     "started": now, "deadline": now + float(self.c("call_timeout_seconds", 900))}
        self.state = f"session {sid}: asking for step {session['steps'] + 1}"

    def _work(self, chain: LLMChain, system: str, prompt: str, box: Sandbox, ctx: dict[str, Any], path: str, share: bool,
              errors: list[tuple[str, str]]) -> tuple[Any, Any]:
        """On a thread of its own: the model writes the step, the sandbox runs it against a read-only connection."""
        reply = chain.ask_json(system, prompt, STEP_SCHEMA, "plan",
                               on_error=lambda name, message: errors.append((name, message)))
        code = str((reply.data or {}).get("code") or "")
        if not code.strip():
            return reply, None
        db = None
        try:
            if path:
                db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
                db.row_factory = sqlite3.Row
                db.set_authorizer(reader_rules(share))
                db.set_progress_handler(lambda: 1 if box.clock() > box.deadline else 0, 20_000)
                db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_000_000)      # one text or one row a query may build
                db.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
            ctx["db"] = db
            return reply, box.run(code)
        finally:
            ctx["db"] = None
            if db is not None:
                db.close()

    # -- what a program can call ---------------------------------------------------------------------

    def expression_error(self, expr: str, target: "Target", db: sqlite3.Connection) -> str | None:
        """Why an expression cannot be simulated in this target, before it costs anything."""
        parsed = parse(expr)
        if parsed.errors:
            return "; ".join(parsed.errors)[:300]
        unknown = sorted(set(parsed.operators) - self.e.known_ops)
        if unknown:
            return f"operators not available: {unknown}"
        problem = self.e.platform.signatures.error(expr, set(target.groups) | SUPPORT_FIELDS)
        if problem:
            return problem
        limit = min(int(self.e.c("search.max_operators", 14)), int(self.e.c("guard.max_operators", 10)))
        if sum(parsed.operators.values()) > limit:
            return f"too many operators (at most {limit})"
        co, data = target.combo, 0
        types: dict[str, str | None] = {}
        for name in parsed.fields:
            if name in target.groups:
                continue
            row = db.execute("SELECT type, description FROM datafields WHERE field_id = ? AND region = ? AND delay = ? "
                             "AND universe = ?", (name, co.region, co.delay, co.universe)).fetchone()
            if row is None:
                return f"unknown field {name} in {co.region} delay {co.delay} {co.universe}"
            types[name] = row[0]
            if row[0] == "GROUP":
                continue
            if name not in HELPER_FIELDS and exclusion_reason(name, row[1]):
                return f"{name} is not a signal ({exclusion_reason(name, row[1])})"
            if row[0] == "VECTOR" and not re.search(rf"vec_\w+\(\s*{re.escape(name)}\b", expr):
                return f"vector field {name} must be inside a vec_ operator"
            data += 1
        if not data:
            return "the expression uses no data field"
        if self.e.under_only(co.region, co.delay, co.universe):
            flagged = self.e.under_fields(co.region, co.delay, co.universe)
            other = sorted(n for n in parsed.fields if n not in SUPPORT_FIELDS and n not in flagged)
            if other:
                return (f"{other[0]} is not an under-utilised field: here only under-utilised fields may be used "
                        "(fields() lists them), with the grouping fields")
        analyst = getattr(self.e, "analyst", None)
        if analyst is not None and analyst.c("enabled", True):       # what the platform refuses for certain
            return preflight(expr, set(parsed.fields), types.get, analyst.sigs, set(target.groups) | SUPPORT_FIELDS,
                             analyst.regular_ops)
        return None

    def tidy(self, expr: Any) -> str:
        expr = tidy_expression(str(expr or ""))[:2000]
        known = self.e.known_ops
        for wrong, right in Researcher.ALIASES.items():
            if wrong not in known and right in known and f"{wrong}(" in expr:
                expr = re.sub(rf"\b{wrong}\(", f"{right}(", expr)
        return expr

    def tools(self, sid: int, target: "Target", ctx: dict[str, Any], share: bool,
              wide: bool = False) -> dict[str, Callable[..., Any]]:
        co = target.combo
        market = (co.region, co.delay, co.universe)
        holder = ctx

        def db() -> sqlite3.Connection:
            if holder.get("db") is None:
                raise RuntimeError("the database is not available to this program")
            return holder["db"]

        def rows(query: str, args: tuple = (), limit: int = 500, most: int = 500) -> list[dict[str, Any]]:
            cur = db().execute(query, args)
            names = [d[0] for d in cur.description or []]
            out, size = [], 0
            for r in cur:
                size += sum(len(v) for v in r if isinstance(v, (str, bytes)))
                if size > 2_000_000:
                    raise ValueError("the result is too large: select fewer columns, or use substr()")
                out.append(dict(zip(names, r)))
                if len(out) >= max(1, min(int(limit), most)):     # a wide search reads the fields of a whole dataset
                    break
            return out

        def like(text: Any) -> str:
            return f"%{str(text or '')[:80]}%"

        def target_() -> dict[str, Any]:
            return {"region": co.region, "delay": co.delay, "universe": co.universe, "decay": target.settings.get("decay"),
                    "neutralization": target.settings.get("neutralization"), "truncation": target.settings.get("truncation"),
                    "neutralizations": sorted(target.neutralizations), "groups": list(target.groups)}

        def datasets(search: str = "", category: str = "", limit: int = 30) -> list[dict[str, Any]]:
            return rows("SELECT dataset_id, name, category_id AS category, field_count AS fields, user_count AS users, "
                        "alpha_count AS alphas, coverage, substr(description, 1, 300) AS description FROM datasets "
                        "WHERE region = ? AND delay = ? AND universe = ? AND (dataset_id LIKE ? OR name LIKE ? OR description LIKE ?) "
                        "AND (? = '' OR category_id LIKE ?) ORDER BY alpha_count LIMIT ?",
                        (*market, like(search), like(search), like(search), str(category or ""), like(category), int(limit)), limit)

        only = self.e.under_sql(co)          # under-utilised fields only (my focus, or a theme I follow)

        def fields(search: str = "", dataset: str = "", type: str = "", limit: int = 40) -> list[dict[str, Any]]:  # noqa: A002
            return rows("SELECT field_id, dataset_id, type, coverage, user_count AS users, alpha_count AS alphas, "
                        "underutilized, substr(description, 1, 200) AS description FROM datafields "
                        "WHERE region = ? AND delay = ? AND universe = ? "
                        f"AND (field_id LIKE ? OR description LIKE ?) AND (? = '' OR dataset_id = ?) AND (? = '' OR type = ?){only} "
                        "ORDER BY alpha_count LIMIT ?",
                        (*market, like(search), like(search), str(dataset or ""), str(dataset or ""), str(type or "").upper(),
                         str(type or "").upper(), int(limit)), limit)

        def operators(search: str = "") -> list[dict[str, Any]]:
            return rows("SELECT name, category, definition, substr(description, 1, 240) AS description FROM operators "
                        "WHERE name LIKE ? OR description LIKE ? ORDER BY category, name", (like(search), like(search)), 200)

        def shaped(found: list[dict[str, Any]]) -> list[dict[str, Any]]:
            for r in found:
                try:
                    settings = json.loads(r.pop("settings_json") or "{}")
                except ValueError:
                    settings = {}
                r["decay"], r["neutralization"] = settings.get("decay"), settings.get("neutralization")
            return found

        cols = "expression, status, sharpe, fitness, turnover, returns, drawdown, margin, verdict, fails, dataset_id, settings_json"

        def results(search: str = "", dataset: str = "", min_sharpe: Any = None, limit: int = 40) -> list[dict[str, Any]]:
            floor = float(min_sharpe) if isinstance(min_sharpe, (int, float)) else -1e9
            return shaped(rows(f"SELECT {cols} FROM agent_candidates WHERE status = 'done' AND region = ? AND delay = ? "
                               "AND expression LIKE ? AND (? = '' OR dataset_id = ?) AND COALESCE(sharpe, -1e9) >= ? "
                               "ORDER BY sharpe DESC LIMIT ?",
                               (co.region, co.delay, like(search), str(dataset or ""), str(dataset or ""), floor, int(limit)), limit))

        def sims(limit: int = 1000, best_first: bool = False) -> list[dict[str, Any]]:
            # every simulation of the session: a wide search has up to a thousand, and its reviews must see them all
            order = "COALESCE(sharpe, -1e9) DESC, cand_id" if best_first else "cand_id"
            return shaped(rows(f"SELECT {cols}, substr(error, 1, 160) AS error FROM agent_candidates WHERE code_session = ? "
                               f"ORDER BY {order}", (sid,), limit, 1000))

        def my_alphas(search: str = "", status: str = "", limit: int = 40) -> list[dict[str, Any]]:
            if not share:
                raise RuntimeError(NOT_FOR_PROVIDER)
            return rows("SELECT regular_code AS expression, status, universe, delay, decay, neutralization, is_sharpe AS sharpe, "
                        "is_fitness AS fitness, is_turnover AS turnover, is_returns AS returns, is_drawdown AS drawdown, "
                        "date_created FROM alphas WHERE type = 'REGULAR' AND region = ? AND regular_code LIKE ? "
                        "AND (? = '' OR status = ?) ORDER BY is_sharpe DESC LIMIT ?",
                        (co.region, like(search), str(status or "").upper(), str(status or "").upper(), int(limit)), limit)

        def sql(query: str, *params: Any) -> list[dict[str, Any]]:
            query = str(query)
            if not query.lstrip().lower().startswith(("select", "with")) or ";" in query.rstrip().rstrip(";"):
                raise ValueError("one SELECT statement")
            if UNCHECKED.search(query):
                raise ValueError("write joins with ON: NATURAL, USING and INDEXED BY are not available here")
            return rows(query, tuple(p if isinstance(p, (int, float, str, type(None))) else str(p) for p in params),
                        int(self.c("sql_rows", 300)))

        def tables() -> dict[str, list[str]]:
            out = {}
            for name in (*TABLES, *(OWN_TABLES if share else ())):
                found = [d[0] for d in db().execute(f"SELECT * FROM {name} LIMIT 0").description]
                out[name] = [c for c in found if c not in HIDDEN]
            return out

        def check(expression: str) -> str:
            return self.expression_error(self.tidy(expression), target, db()) or ""

        def simulate(expression: str, decay: Any = None, neutralization: Any = None, why: str = "") -> str:
            expr = self.tidy(expression)
            problem = self.expression_error(expr, target, db())
            if problem:
                return f"refused: {problem}"
            if any(s["expr"] == expr and s["decay"] == decay and s["neutralization"] == neutralization for s in holder["sims"]):  # noqa: E501
                return "refused: asked twice in this step"
            if len(holder["sims"]) >= holder["sims_left"]:
                return "refused: no simulations left for this step (limit per step, per session or per day)"
            holder["sims"].append({"expr": expr, "decay": decay if type(decay) is int else None,
                                   "neutralization": str(neutralization)[:40] if isinstance(neutralization, str) else None,
                                   "why": str(why or "")[:300]})
            return "requested"

        def note(text: str) -> None:
            if len(holder["notes"]) < 20:
                holder["notes"].append(str(text)[:600])

        def keep_tool(name: str, doc: str = "") -> None:
            if len(holder["keep"]) < 10:
                holder["keep"].append((str(name)[:60], str(doc)[:300]))

        def finish(summary: str = "") -> None:
            holder["finish"] = str(summary)[:1500] or "finished"

        own = {"target": target_, "datasets": datasets, "fields": fields, "operators": operators, "results": results,
               "sims": sims, "my_alphas": my_alphas, "sql": sql, "tables": tables, "check": check, "simulate": simulate,
               "note": note, "keep_tool": keep_tool, "finish": finish}
        own.update(self.wide.tools(sid, target, holder, db, rows, wide))      # a wide search plans instead of simulating
        return own

    # -- the prompt ----------------------------------------------------------------------------------

    def _prompt(self, session: sqlite3.Row, target: "Target", box: Sandbox, sims_left: int, max_steps: int) -> str:
        sid, co = session["session_id"], target.combo
        compact = bool(self.e.c("research.compact_prompts", False))
        lines = [f"GOAL OF THIS SESSION: {session['goal']}"]
        direction = directions.text_of(self.conn, session["direction_id"])
        if direction and direction != session["goal"]:
            lines += [f"THE USER'S RESEARCH DIRECTION (it comes first): {direction}"]
        lines += [f"TARGET: region {co.region}, delay {co.delay}, universe {co.universe}."]
        if self.e.under_only(co.region, co.delay, co.universe):
            lines += ["ONLY UNDER-UTILISED FIELDS HERE (the user's focus, or a theme that runs now): fields() lists only those, "
                      "and an expression with any other data field is refused. The grouping fields (industry, sector ...) "
                      "may be used with them."]
        lines += [line for line in programs.prompt_lines(self.e.overlay(), co.region, co.delay) if line]
        wide = _mode(session) == "wide"
        if wide:
            lines += self.wide.prompt_lines(session, box.ctx_holder)
        else:
            lines += [f"BUDGET: step {session['steps'] + 1} of {max_steps}; this step may ask for {sims_left} simulations; "
                      f"{max(0, int(session['max_sims'] or self.c('max_sims', 40)) - session['sims'])} left in the session."]
        kept = [f"- {name}({', '.join(a.arg for a in fn.node.args.args)}): {fn.doc or ''}"[:200]
                for name, fn in sorted(box.functions().items())]
        if kept:
            lines += ["", "FUNCTIONS YOU ALREADY HAVE (yours, from earlier steps and sessions; call them)"] + kept[:40]
        steps = self.conn.execute("SELECT * FROM code_steps WHERE session_id = ? ORDER BY n", (sid,)).fetchall()
        full = 3 if compact else 5
        for step in steps:
            recent = step["n"] > len(steps) - full
            lines += ["", f"--- step {step['n']} ---", f"thought: {(step['thought'] or '')[:300]}"]
            if recent:
                lines += ["code:", (step["code"] or "")[:1500 if compact else 3000]]
            out = (step["output"] or "").rstrip()
            lines += ["output:", out[-(900 if compact else 2500):] if recent else out[:240]] if out else []
            if step["error"]:
                lines += [f"error: {step['error'][:400]}"]
            asked = json.loads(step["sims_json"] or "[]")
            if asked:
                lines += ["simulations asked: " + "; ".join(
                    f"{a['expr'][:70]} -> {'queued' if a.get('cand_id') else 'refused: ' + str(a.get('refused'))[:80]}"
                    for a in asked[:12])]
        done = self.conn.execute(
            "SELECT expression, status, sharpe, fitness, turnover, fails FROM agent_candidates WHERE code_session = ? "
            "ORDER BY cand_id DESC LIMIT ?", (sid, 12 if compact else 30)).fetchall()
        if wide:
            done = self.conn.execute(
                "SELECT expression, status, sharpe, fitness, turnover, fails FROM agent_candidates WHERE code_session = ? "
                "AND status = 'done' ORDER BY sharpe DESC LIMIT ?", (sid, 12 if compact else 25)).fetchall()
        if done:
            lines += ["", ("BEST RESULTS OF THE PLAN SO FAR" if wide else "SIMULATIONS OF THIS SESSION, newest first") + " (expression | status | sharpe | fitness | turnover | failed checks); "
                          "sims() gives all of them to your program"]
            lines += [f"{r['expression'][:110]} | {r['status']} | {r['sharpe']} | {r['fitness']} | {r['turnover']} | {r['fails'] or '-'}"
                      for r in done]
        last = session["steps"] + 1 >= max_steps and not wide
        lines += ["", f"Write step {session['steps'] + 1}."
                  + (" This is the LAST step: do not simulate; set done to true and write the summary." if last else "")]
        return "\n".join(lines)

    # -- applying a step (the engine's thread) -------------------------------------------------------

    def _finish(self, task: dict[str, Any]) -> None:
        sid, ctx, box = task["session_id"], task["ctx"], task["box"]
        session = self.conn.execute("SELECT * FROM code_sessions WHERE session_id = ?", (sid,)).fetchone()
        with Transaction(self.conn):
            for provider, message in task["errors"]:
                self._log(None, message, provider)
        try:
            reply, result = task["future"].result()
        except LLMError as exc:
            self._problem(sid, str(exc), min(max(float(getattr(exc, "retry_in", 120.0)), 60.0), 1800.0))
            return
        if session is None or session["status"] not in OPEN:      # cancelled while the model was writing
            with Transaction(self.conn):
                self._log(reply, None)
            self.boxes.pop(sid, None)
            return
        data = reply.data or {}
        planner = f"{reply.provider}:{reply.model}"
        n = session["steps"] + 1
        with Transaction(self.conn):
            self._log(reply, None)
            asked = []
            wide = _mode(session) == "wide"
            for req in () if wide else ctx["sims"]:
                cand_id, refused = self._queue(sid, task["target"], req)
                asked.append({"expr": req["expr"], "cand_id": cand_id, "refused": refused})
            queued = sum(1 for a in asked if a["cand_id"])
            code = clean(str(data.get("code") or ""))
            kept = [(name, self._keep(sid, box, name, doc)) for name, doc in ctx["keep"]]
            for name in box.functions():
                if re.search(rf"\b{re.escape(name)}\(", code) and f"def {name}(" not in code:
                    self.conn.execute("UPDATE code_tools SET uses = uses + 1 WHERE name = ?", (name,))
            findings = json.loads(session["findings_json"] or "[]") + ctx["notes"]
            output = (result.output if result else "")[:int(self.c("max_output", 6000)) + 100]
            if result is not None and result.shown and not result.error:
                output += f"{result.shown}\n"
            for name, problem in kept:
                output += f"[keep_tool] {name}: {'kept' if problem is None else 'NOT kept: ' + problem}\n"
            self.conn.execute(
                "INSERT INTO code_steps(session_id, n, thought, code, output, error, sims_json, ops, ms, planner, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (sid, n, clean(str(data.get("thought") or ""))[:1000], code[:24_000], output,
                 (result.error or "")[:2000] or None if result else (None if data.get("done") else "the step had no program"),
                 json.dumps(asked), result.ops if result else 0, result.ms if result else 0, planner, self.e.now_iso()))
            ended = bool(data.get("done")) or ctx["finish"] is not None
            status, stopped = ("done" if ended and not queued else "waiting" if queued else "running"), None
            if wide:                                 # the plan: what was picked, planned, dropped, launched
                status, said, stopped = self.wide.apply(session, ctx, ended, bool(result is not None and result.error))
                self.conn.execute("UPDATE code_steps SET output = output || ? WHERE session_id = ? AND n = ?",
                                  ("".join(f"{line}\n" for line in said), sid, n))
            self.conn.execute("UPDATE code_sessions SET steps = ?, sims = sims + ?, status = ?, planner = ?, findings_json = ?, "
                              "updated_at = ? WHERE session_id = ?",
                              (n, queued, "running" if status == "failed" else status, planner, json.dumps(findings[-30:]),
                               self.e.now_iso(), sid))
            if status == "failed":
                self._close(sid, "failed", error=stopped)
            if status == "done":
                summary = ctx["finish"] or str(data.get("summary") or "") or str(data.get("thought") or "")
                self._close(sid, "done", summary=clean(summary)[:1500])
                if self.c("notes_as_lessons", True):
                    for text in findings[-3:]:
                        self.conn.execute("INSERT INTO lessons(created_at, session_id, dataset_id, category, region, tags, text, confidence) "
                                          "VALUES (?, NULL, NULL, NULL, ?, 'code-mode', ?, 0.4)",
                                          (self.e.now_iso(), session["region"], text[:500]))
        self.fails.pop(sid, None)                    # only now: the step is stored
        self.state = f"session {sid}: step {n} done" + (f", {queued} simulations queued" if queued else "")
        self.next_at = self.e.clock() + float(self.c("step_gap_seconds", 5))

    def _log(self, reply: Any, error: str | None, provider: str | None = None) -> None:
        self.conn.execute(
            "INSERT INTO llm_calls(ts, day, purpose, model, ok, duration_ms, input_tokens, output_tokens, error, provider) "
            "VALUES (?, ?, 'code', ?, ?, ?, ?, ?, ?, ?)",
            (self.e.now_iso(), self.e.today(), reply.model if reply else "", int(reply is not None),
             reply.duration_ms if reply else None, reply.input_tokens if reply else None,
             reply.output_tokens if reply else None, (error or "")[:300] or None, (reply.provider if reply else provider) or None))

    def _queue(self, sid: int, target: "Target", req: dict[str, Any],
               priority: float | None = None) -> tuple[int | None, str | None]:
        problem = self.expression_error(req["expr"], target, self.conn)
        if problem:
            return None, problem
        if self.e.quota_left() <= 0:
            return None, "today's simulations are used up"
        settings = dict(target.settings)
        neut = str(req.get("neutralization") or "").upper()
        if neut and neut in target.neutralizations:
            settings["neutralization"] = neut
        decay = req.get("decay")
        if isinstance(decay, int) and not isinstance(decay, bool) and 0 <= decay <= 512:
            settings["decay"] = decay
        co = target.combo
        names = [f for f in parse(req["expr"]).fields if f not in target.groups and f not in HELPER_FIELDS]
        row = self.conn.execute("SELECT dataset_id FROM datafields WHERE field_id = ? AND region = ? AND delay = ? AND universe = ?",
                                (names[0], co.region, co.delay, co.universe)).fetchone() if names else None
        dataset_id, theme = (row[0] if row else None), None
        if dataset_id:
            settings, theme = self.e.platform.apply_theme(settings, dataset_id, co.region, co.delay, co.universe,
                                                          sorted(target.neutralizations))
        ok = self.e.enqueue(req["expr"], settings, stage="hypothesis", idea_id=None, target=target, dataset_id=dataset_id,
                            round_=1, priority=85 + self.e.rng.random() if priority is None else priority,
                            why=req.get("why") or None, theme=theme)
        if not ok:
            return None, self.e.last_refusal or "already simulated"
        cand_id = self.conn.execute("SELECT MAX(cand_id) FROM agent_candidates").fetchone()[0]
        self.conn.execute("UPDATE agent_candidates SET code_session = ? WHERE cand_id = ?", (sid, cand_id))
        return cand_id, None

    def _keep(self, sid: int, box: Sandbox, name: str, doc: str) -> str | None:
        """Store a function of the program as a tool for later sessions. Returns why not, or None when it is kept."""
        fn = box.functions().get(name)
        if fn is None or not fn.source.startswith("def "):
            return "there is no function of that name (define it with def, at the top level of the program)"
        if not re.fullmatch(r"[a-z][a-z0-9_]{2,40}", name):
            return "a tool's name is 3 to 41 small letters, digits or underscores"
        problem = Sandbox(dict.fromkeys(box.tools)).define(fn.source)      # does it load on its own, running nothing?
        if problem:
            return problem
        have = self.conn.execute("SELECT COUNT(*) FROM code_tools WHERE name != ?", (name,)).fetchone()[0]
        if have >= int(self.c("max_tools", 40)):
            return "the tool library is full (delete one on the Code mode tab)"
        now = self.e.now_iso()
        self.conn.execute(
            "INSERT INTO code_tools(name, doc, source, session_id, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(name) DO UPDATE SET doc = excluded.doc, source = excluded.source, updated_at = excluded.updated_at",
            (name, clean(doc or fn.doc or "")[:300], clean(fn.source), sid, now, now))
        return None


def _mode(session: Any) -> str | None:
    """A session's kind; a database from before the wide search has no such column."""
    try:
        return session["mode"]
    except (IndexError, KeyError):
        return None


# SQLite asks the rule below about every column a query names. It does not ask about the columns a NATURAL join
# or a USING clause merges, and INDEXED BY orders rows by a column without reading it: with those, a query could
# read what the rule hides. The words cannot be written in another way in SQL, so they are refused as words.
UNCHECKED = re.compile(r"\b(natural|using|indexed)\b", re.IGNORECASE)


def reader_rules(share: bool) -> Callable[..., int]:
    """What a program's query may read: the research tables, never a platform identifier."""
    allowed = set(TABLES) | (set(OWN_TABLES) if share else set())
    read, select, function = sqlite3.SQLITE_READ, sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION
    recursive = getattr(sqlite3, "SQLITE_RECURSIVE", 33)

    def rule(action: int, arg1: Any, arg2: Any, _db: Any, _source: Any) -> int:
        if action in (select, recursive):
            return sqlite3.SQLITE_OK
        if action == function:
            return sqlite3.SQLITE_DENY if str(arg2).lower() in ("load_extension", "readfile", "writefile") else sqlite3.SQLITE_OK
        if action == read:
            if arg1 not in allowed:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_IGNORE if arg2 in HIDDEN else sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    return rule


__all__ = ["CodeMode", "request_session", "reader_rules", "OPEN"]
