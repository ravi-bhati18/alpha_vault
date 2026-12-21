"""Hypothesis-driven research: the part of the agent that decides WHAT to simulate.

One *session* studies one dataset in one target (region / delay / universe):

1. Agenda picks the dataset from evidence, not at random: how well that data category has worked
   in your own submitted alphas, where your book is thin, the platform's value / pyramid scores,
   and the LLM's rating of whether the dataset has a plausible return mechanism. Daily caps per
   dataset and per category keep the budget spread.
2. Field filter removes things that cannot be signals (identifiers, data-quality flags, embedding
   coordinates, raw dates, fields with no description) and shortlists the rest.
3. The LLM researcher reads the dataset and field descriptions, your own evidence and the lessons
   learned so far, and writes hypotheses: mechanism, fields, expected sign, what would refute it,
   and a handful of expressions per hypothesis.
4. Every expression is validated (operators you have, fields that exist in the target, vector
   fields reduced, the dataset actually used) before a simulation is spent on it.
5. When the simulations are in, the LLM reviewer judges each hypothesis, may ask for a few
   targeted follow-ups, and writes lessons. Lessons are stored and shown to later sessions.
6. At most one finalist per hypothesis goes on to correlation screening, so variants of one
   idea cannot flood the ready list.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from vault.agent import regions
from vault.agent import directions
from vault.agent import programs
from vault.agent import playbook as pb
from vault.agent.llm import LLMChain, LLMError, LLMReply
from vault.agent.retrieval import Retriever
from vault.agent.platform_rules import SUPPORT_FIELDS
from vault.analysis.expr import parse
from vault.storage.db import Transaction

if TYPE_CHECKING:  # pragma: no cover
    from vault.agent.engine import Engine, Target

logger = logging.getLogger(__name__)

HELPER_FIELDS = ("close", "open", "high", "low", "vwap", "volume", "adv20", "returns", "cap", "sharesout")

# (pattern on "field_id | description", reason). Lower-cased text.
EXCLUDE_RULES: tuple[tuple[re.Pattern, str], ...] = tuple((re.compile(p), reason) for p, reason in (
    (r"\b(gv_?key|gvkey|cusip|sedol|isin|permno|figi|lei)\b", "identifier code"),
    (r"\b(identifier|unique id|id code|primary key|entity id|company id)\b", "identifier code"),
    (r"(bad users|data quality|quality indicator|quality flag|flagged as)", "data-quality flag"),
    (r"(embedding|embed_?coord|coord_\d+|latent dimension)", "embedding coordinate"),
    (r"\b(timestamp|time stamp|datetime)\b", "timestamp"),
    (r"\b(currency code|country code|iso code|exchange code|sic code|naics code)\b", "classification code"),
    (r"\b(status code|record status|type or category|instrument type|security type|record type)\b", "classification code"),
    (r"(history wizard|fiscal (year|quarter) and period|period end date|fiscal period indicator|reporting period code)", "date / period metadata"),
    (r"(signed |unsigned )?integer code for|\bcode for the (relationship|type|category)", "classification code"),
))

ID_TOKENS = {"ticker", "symbol", "sedol", "cusip", "isin", "gvkey", "permno", "figi", "lei", "ric"}

KINDS = "price, volume/liquidity, fundamental level, fundamental flow, ratio, analyst estimate, estimate revision, " \
        "surprise, sentiment score, news/event count, positioning (short interest, holdings, insiders), " \
        "option-implied, risk/model factor, model score, macro, other"


_VEC_OUTSIDE = re.compile(r"\b(vec_\w+)\(\s*ts_backfill\(\s*(\w+)\s*,\s*(\d+)\s*\)\s*\)")


def tidy_expression(expr: str) -> str:
    """Whitespace, and the one slip models make often: vec_avg(ts_backfill(f, n)) instead of
    ts_backfill(vec_avg(f), n). Same meaning, valid order."""
    return _VEC_OUTSIDE.sub(r"ts_backfill(\1(\2), \3)", _SCIENTIFIC.sub(_decimal, " ".join(str(expr or "").split())))


_SCIENTIFIC = re.compile(r"(?<![\w.])(?:\d+\.?\d*|\.\d+)[eE][-+]?\d{1,2}(?![\w.])")


def _decimal(match: "re.Match[str]") -> str:
    """1e-4 -> 0.0001: the platform does not accept scientific notation, and models write it for small constants."""
    try:
        text = format(Decimal(match.group(0)), "f")
    except ArithmeticError:
        return match.group(0)
    return text if len(text) <= 24 else match.group(0)


def exclusion_reason(field_id: str, description: str | None) -> str | None:
    description = (description or "").strip()
    if len(description) < 4 or description.lower() == field_id.lower():
        return "no description"
    text = f"{field_id} | {description}".lower()
    # identifier names inside a field id (mdl313_ticker): \b does not split on "_", so check the id's own parts
    if set(re.split(r"[^a-z0-9]+", field_id.lower())) & ID_TOKENS:
        return "identifier code"
    for pattern, reason in EXCLUDE_RULES:
        if pattern.search(text):
            return reason
    return None


def shortlist_fields(conn: sqlite3.Connection, target: "Target", dataset_id: str, limit: int,
                     scorer: Any = None, tried: Any = None, family_tries: int = 2, place: Any = None,
                     only: str = "") -> list[dict[str, Any]]:
    """Usable fields of a dataset, at most two per name family. With a scorer (your field records,
    coverage, crowding, novelty, out-of-sample record of the category) the best scored come first;
    without one, the best covered.

    `tried(field_id) -> (simulations, signals)` is the coverage ledger. With it the list rotates: fields that
    showed a signal come first, then fields nobody tried; a field tried without a signal is left out, and so
    is a whole name family once `family_tries` of its members showed nothing. A second visit to a dataset
    therefore sees other fields than the first.

    `place(field_id) -> 0..1` is this installation's own order among fields (variety.py): with it the cut to
    `limit` keeps other fields than on another installation, where the list would otherwise be identical.

    `only` is one more WHERE piece (the engine's under-utilised rule: " AND underutilized = 1")."""
    co = target.combo
    rows = conn.execute(
        "SELECT field_id, type, description, coverage, user_count, alpha_count FROM datafields "
        f"WHERE region = ? AND delay = ? AND universe = ? AND dataset_id = ? AND type IN ('MATRIX', 'VECTOR'){only} "
        "ORDER BY COALESCE(coverage, 0) DESC, COALESCE(user_count, 0) DESC, field_id",
        (co.region, co.delay, co.universe, dataset_id)).fetchall()
    mine = {r[0] for r in conn.execute(
        "SELECT DISTINCT af.field_id FROM alpha_datafields af JOIN alphas a USING (alpha_id) "
        "WHERE af.dataset_id = ? AND af.region = ? AND af.part = 'regular' AND a.date_submitted IS NOT NULL",
        (dataset_id, co.region))}
    state: dict[str, tuple[int, int]] = {}
    dull_stems: dict[str, int] = {}
    live_stems: set[str] = set()
    if tried is not None:
        for field_id, *_ in rows:
            state[field_id] = n, hits = tried(field_id)
            stem = re.sub(r"\d+", "#", field_id)
            if hits:
                live_stems.add(stem)
            elif n:
                dull_stems[stem] = dull_stems.get(stem, 0) + 1
    out, per_stem, left_out = [], {}, 0
    for field_id, field_type, description, coverage, users, alphas in rows:
        if exclusion_reason(field_id, description):
            continue
        stem = re.sub(r"\d+", "#", field_id)
        n, hits = state.get(field_id, (0, 0))
        if tried is not None and not hits and (n or (stem not in live_stems and dull_stems.get(stem, 0) >= family_tries)):
            left_out += 1
            continue
        per_stem[stem] = per_stem.get(stem, 0) + 1
        if per_stem[stem] > 2:
            continue
        out.append({"field_id": field_id, "type": field_type, "description": (description or "")[:110],
                    "coverage": coverage, "users": users, "alphas": alphas, "mine": field_id in mine,
                    "tried": n, "signal": bool(hits)})
        if scorer is None and tried is None and place is None and len(out) >= limit:
            break
    if scorer is not None:
        for f in out:
            f["fit"], f["why"] = scorer(f)
        out.sort(key=lambda f: (not f["signal"], -f["fit"] * (0.5 + place(f["field_id"]) if place else 1.0)))
    elif place is not None:
        out.sort(key=lambda f: (not f["signal"], place(f["field_id"])))
    elif tried is not None:
        out.sort(key=lambda f: not f["signal"])
    out = out[:limit]
    if out:
        out[0]["left_out"] = left_out
    return out


# -- prompts ---------------------------------------------------------------------------------

SYSTEM_PLAN = f"""You are a quantitative researcher designing alphas for WorldQuant BRAIN.
You are given one dataset, its usable fields, the operators available, the user's own track record
and lessons from earlier research. Design hypotheses that make economic sense, then express them.

How to think:
- Start from the mechanism: who is slow to react, what risk is being paid for, what behaviour or
  constraint creates the mispricing, and over what horizon. If the dataset has no plausible
  mechanism, say so (worth_researching = false) instead of forcing ideas.
- Pick fields because of what they measure. Classify each field you use: {KINDS}.
- Take what a field measures from its description, not from its name. What the description does not say
  (a previous-period value? a number of analysts? the day it becomes known?) is unknown: do not build a
  hypothesis on it, or say in the mechanism that it rests on that assumption.
- A mechanism is worth testing only if a result could refute it: say in the mechanism what you would expect to
  see if it were wrong (for example: no effect outside the smallest names, or the same result with the sign turned).
- Choose the transformation for the kind of data: slow fundamentals -> ratios to size (cap, assets,
  sales), year-over-year change (about 252 days), comparison with industry peers; analyst estimates
  -> revisions over 1-3 months, dispersion, surprise; sentiment / news / events -> short horizons,
  decay, trade only when something happened; positioning -> level relative to float or volume;
  option-implied -> differences and spreads. The window must match how often the data changes.
- State the expected sign before testing. Write every expression so that a HIGHER value means
  "expect higher return" (put the minus sign in the expression if the relation is inverse).
- Keep expressions simple. A good hypothesis needs few operators.
- Do not fit. Use standard windows (5, 21, 63, 126, 252) chosen from how often the data changes,
  never tuned numbers. The last part of every simulation is a hidden test period, and each finalist
  is re-simulated with its windows scaled down and up: an effect that needs one exact window, one
  exact neutralization or one lucky year will be rejected. Out-of-sample performance is what counts.

Hard syntax rules:
- Use only the listed operators and the listed fields (plus the helper price/volume fields and group fields).
- A field of type VECTOR must be reduced first, e.g. vec_avg(field), vec_sum(field), vec_count(field).
  The vec_ operator goes directly around the field: ts_backfill(vec_avg(field), 120), never
  vec_avg(ts_backfill(field, 120)).
- Sparse data should be wrapped as ts_backfill(x, 120) before time-series operators.
- Every expression must use at least one field of this dataset.
- Expressions within a hypothesis are alternative implementations of the same idea (different
  window, normalisation or peer group), not unrelated ideas. The first one is the plainest form (the control);
  each other one changes ONE thing from it, so that a difference in the result can be attributed.
- Wrapping the same thing in rank, quantile or signed_power is a change of shape, not a new source of
  information: do not offer it as another implementation.
Reply with JSON only."""

_EXPR = {
    "type": "object",
    "properties": {
        "expr": {"type": "string"},
        "why": {"type": "string"},
        "neutralization": {"type": "string", "description": "a neutralization setting, or empty to keep the default"},
        "decay": {"type": "integer", "description": "decay setting, or -1 to keep the default"},
    },
    "required": ["expr", "why", "neutralization", "decay"],
    "additionalProperties": False,
}

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "dataset_view": {
            "type": "object",
            "properties": {"mechanism": {"type": "string"}, "horizon": {"type": "string"},
                           "prior": {"type": "integer", "description": "1 (no plausible edge) to 5 (strong, clear mechanism)"},
                           "worth_researching": {"type": "boolean"}},
            "required": ["mechanism", "horizon", "prior", "worth_researching"],
            "additionalProperties": False,
        },
        "hypotheses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "mechanism": {"type": "string"},
                    "fields": {"type": "array", "items": {
                        "type": "object",
                        "properties": {"field_id": {"type": "string"}, "kind": {"type": "string"},
                                       "measures": {"type": "string"}},
                        "required": ["field_id", "kind", "measures"], "additionalProperties": False}},
                    "expected_sign": {"type": "string", "enum": ["positive", "negative"]},
                    "expected_turnover": {"type": "string", "enum": ["low", "medium", "high"]},
                    "refute_if": {"type": "string"},
                    "expressions": {"type": "array", "items": _EXPR},
                },
                "required": ["title", "mechanism", "fields", "expected_sign", "expected_turnover", "refute_if", "expressions"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["dataset_view", "hypotheses"],
    "additionalProperties": False,
}

SYSTEM_REPAIR = """You are a quantitative researcher on WorldQuant BRAIN. Some expressions you wrote for your
hypotheses were refused before simulation, each for the reason given. Write replacements.
- Fix what the reason says. "needs N inputs" or "takes inputs by position": use the operator the way its
  listed inputs say, or use another operator. "operators not available": use only listed operators.
- "already simulated": that exact expression has been run before. A new window on the same construction is
  the same idea: change the construction (another operator family, another field of the dataset, a ratio or
  a difference with a second field, another peer group), keeping the hypothesis.
- Use only the listed fields and operators. A VECTOR field goes directly inside a vec_ operator.
- Every expression must use at least one field of this dataset.
Reply with JSON only."""

REPAIR_SCHEMA = {
    "type": "object",
    "properties": {"expressions": {"type": "array", "items": {
        "type": "object",
        "properties": {"hypothesis": {"type": "integer", "description": "the hypothesis number given in the prompt"},
                       **_EXPR["properties"]},
        "required": ["hypothesis", *_EXPR["required"]], "additionalProperties": False}}},
    "required": ["expressions"],
    "additionalProperties": False,
}

SYSTEM_REVIEW = """You are reviewing the results of alpha experiments on WorldQuant BRAIN.
For each hypothesis you get its mechanism, expected sign and the simulation results of its
expressions (sharpe, fitness, turnover, score = min(sharpe/limit, fitness/limit), failed checks).
The sharpe shown is for the TRAIN part of the window. The test period is hidden from you on
purpose and is checked afterwards; do not try to guess it and do not reward the single best number.

You are the reviewer, not a generator of new alphas. Check the hypothesis against its expressions (a
hypothesis about a change that is tested with a level is not tested), what the fields really measure, whether a
control exists, and whether the result could come from the data's coverage rather than from economics. A result
that is not shown to you is unknown, not passed: never write that a check passed unless you see it.
Every objection you write in a note must name the smallest test that could settle it.

Judge like a sceptical researcher:
- confirmed: several implementations agree in sign and are reasonably strong; the mechanism holds.
- mixed: real signal but a specific, fixable problem (turnover, weight concentration, sub-universe).
- refuted: weak or inconsistent across implementations.
- suspect: one lucky variant among weak ones, a result that only works with the sign opposite to
  the hypothesis, or anything that looks like an artefact of the data rather than economics.
Follow-ups (only for confirmed or mixed) must target the stated problem: high turnover -> decay,
ts_decay_linear, hump, trade_when; low fitness -> lower turnover or stronger normalisation; low
sub-universe sharpe -> neutralise within size buckets or groups; concentrated weight -> rank,
winsorize, lower truncation; near-miss sharpe -> a better peer group or neutralization.
Never propose a follow-up just to flip a sign.
Before you repair a failed check, name the explanations that compete: the data's coverage (the effect lives only
in the names that have the data), a mismatch of scale (two legs or fields of different size, so one dominates), or
the mechanism itself being wrong. Say in the note which one you think it is and why. The first follow-up is the
smallest test that tells the two most likely ones apart (the same expression on the names both legs cover; both
legs brought to a comparable scale; the plain control without the added part); a repair comes after it.
An improvement counts only against the matched control: say what changed, and do not call a check repaired
when only its cutoff moved (a lower Sharpe lowers the sub-universe bar) while the measured value stayed.
When follow-ups of earlier rounds did not move the same failed check, stop repairing: status refuted or
dataset_status exhausted is the useful answer, and the lesson says what was tried.
Variants whose results are almost the same are one family: count them as one piece of evidence, not several.
Follow-ups must be a different treatment of the problem, not the same expression with another
window: parameter tuning is the main source of results that fail out of sample.
Lessons must generalise beyond this one dataset (what kind of data responds to what kind of
transformation, what failed and why). Do not restate numbers. If earlier lessons are listed, vote
on each one these results speak to: supported or contradicted. Reply with JSON only."""

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "hypotheses": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "hyp_id": {"type": "integer"},
                "status": {"type": "string", "enum": ["confirmed", "mixed", "refuted", "suspect"]},
                "note": {"type": "string"},
                "follow_ups": {"type": "array", "items": _EXPR},
            },
            "required": ["hyp_id", "status", "note", "follow_ups"], "additionalProperties": False}},
        "lessons": {"type": "array", "items": {
            "type": "object",
            "properties": {"text": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}},
                           "confidence": {"type": "number"}},
            "required": ["text", "tags", "confidence"], "additionalProperties": False}},
        "lesson_votes": {"type": "array", "items": {
            "type": "object",
            "properties": {"lesson_id": {"type": "integer"},
                           "vote": {"type": "string", "enum": ["supported", "contradicted"]}},
            "required": ["lesson_id", "vote"], "additionalProperties": False}},
        "dataset_status": {"type": "string", "enum": ["continue", "exhausted"]},
        "summary": {"type": "string"},
    },
    "required": ["hypotheses", "lessons", "lesson_votes", "dataset_status", "summary"],
    "additionalProperties": False,
}

SYSTEM_TRIAGE = """You rate datasets for equity alpha research on WorldQuant BRAIN.
For each dataset decide how plausible it is that it predicts cross-sectional stock returns, from
its name, category and description alone. prior: 1 = no plausible mechanism or not a signal
(identifiers, metadata, classifications), 3 = plausible but generic or heavily mined, 5 = a clear,
specific mechanism. Give the mechanism in one sentence and the horizon (days, weeks, months).
Reply with JSON only."""

TRIAGE_SCHEMA = {
    "type": "object",
    "properties": {"datasets": {"type": "array", "items": {
        "type": "object",
        "properties": {"dataset_id": {"type": "string"}, "prior": {"type": "integer"},
                       "mechanism": {"type": "string"}, "horizon": {"type": "string"}},
        "required": ["dataset_id", "prior", "mechanism", "horizon"], "additionalProperties": False}}},
    "required": ["datasets"],
    "additionalProperties": False,
}


class Researcher:
    """Runs research sessions for the engine. LLM calls happen in one worker thread; every
    database write happens on the engine's thread when the reply is applied."""

    def __init__(self, engine: "Engine", llm: Any):
        self.e = engine
        self.conn = engine.conn
        if not isinstance(llm, LLMChain):          # a single provider (tests, custom objects)
            for attr, value in (("name", "llm"), ("kind", "custom"), ("share_track_record", True)):
                if not hasattr(llm, attr):
                    setattr(llm, attr, value)
            llm = LLMChain([llm], engine.clock)
        self.llm: LLMChain = llm
        self.playbook = pb.load_playbook()
        self.retriever = Retriever(self.conn)
        self.offline_sessions = 0
        self._down_since: float | None = None
        self._llm_ok = True
        self._stats_cache: dict[str, tuple[float, list[str]]] = {}
        self._exhausted: dict[tuple[str, str], float] = {}    # (dataset, region) -> when every field had been tried
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="llm")
        self.task: dict[str, Any] | None = None
        self.blocked_until = 0.0
        self.state = "idle"
        self._category_evidence: dict[str, float] | None = None
        self._last_problem: str | None = None

    def c(self, key: str, default: Any) -> Any:
        return self.e.c(f"research.{key}", default)

    # -- bookkeeping -------------------------------------------------------------------------

    def calls_today(self) -> int:
        """Answered calls today. Failed calls cost nothing and must not use up the budget."""
        return self.conn.execute("SELECT COUNT(*) FROM llm_calls WHERE day = ? AND ok = 1 AND purpose NOT LIKE 'team:%' "
                                 "AND purpose NOT IN ('code', 'aqp')",      # the AI team, code mode and the labs: own budgets
                                 (self.e.today(),)).fetchone()[0]

    def _over_cap(self) -> set[str]:
        """Providers that reached their own daily cap (`max_calls_per_day` in research.providers)."""
        caps = {str(p.get("name")): p.get("max_calls_per_day") for p in (self.c("providers", None) or [])
                if isinstance(p, dict) and p.get("max_calls_per_day") is not None}
        if not caps:
            return set()
        used = dict(self.conn.execute("SELECT provider, COUNT(*) FROM llm_calls WHERE day = ? AND ok = 1 GROUP BY 1",
                                      (self.e.today(),)).fetchall())
        return {name for name, cap in caps.items() if used.get(name, 0) >= int(cap)}

    def _log_call(self, purpose: str, model: str, reply: LLMReply | None, error: str | None,
                  provider: str | None = None) -> None:
        self.conn.execute(
            "INSERT INTO llm_calls(ts, day, purpose, model, ok, duration_ms, input_tokens, output_tokens, error, provider) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (self.e.now_iso(), self.e.today(), purpose, reply.model if reply else model, int(reply is not None),
             reply.duration_ms if reply else None, reply.input_tokens if reply else None,
             reply.output_tokens if reply else None, (error or "")[:300] or None,
             (reply.provider if reply else provider) or None))

    def active(self) -> bool:
        """True while there is research in motion (an LLM call or a session with work left)."""
        if self.task is not None:
            return True
        return self.conn.execute("SELECT 1 FROM research_sessions WHERE status = 'running' LIMIT 1").fetchone() is not None

    def summary(self) -> dict[str, Any]:
        return {"state": self.state, "llm_calls_today": self.calls_today(),
                "llm_calls_cap": int(self.c("max_llm_calls_per_day", 60)), "problem": self._last_problem,
                "providers": self.llm.snapshot(), "offline_fallback": bool(self.c("offline_fallback", True)),
                "offline_sessions": self.offline_sessions}

    # -- main step ---------------------------------------------------------------------------

    def step(self) -> bool:
        if self.task is not None:
            future: Future = self.task["future"]
            if not future.done():
                self.state = f"asking the LLM ({self.task['kind']})"
                return True
            task, self.task = self.task, None
            with Transaction(self.conn):
                for provider, message in task["errors"]:        # every provider that failed on the way
                    self._log_call(task["kind"], "", None, message, provider)
            try:
                reply = future.result()
            except LLMError as exc:
                # Nothing was stored for this task: it is asked again once a provider is back, or
                # handled offline below if the outage is a long one (a spent quota, no key).
                self._problem(str(exc), float(getattr(exc, "retry_in", 120.0)))
                if task["kind"] == "repair":      # the plan stands as it was applied: close what stayed empty
                    with Transaction(self.conn):
                        self._finish_plan(task["ctx"])
            else:
                self._last_problem = None
                task["ctx"]["planner"] = f"{reply.provider}:{reply.model}"
                with Transaction(self.conn):
                    self._log_call(task["kind"], reply.model, reply, None)
                    getattr(self, f"_apply_{task['kind']}")(reply.data, task["ctx"])
            return True

        now = self.e.clock()
        budget_used = self.calls_today() >= int(self.c("max_llm_calls_per_day", 60))
        self._llm_ok = now >= self.blocked_until and bool(self.llm.ready(self._over_cap())) and not budget_used
        if self._llm_ok:
            self._down_since = None
        else:
            if self._down_since is None:
                self._down_since = now
            # Offline work is for long outages. A short hiccup is simply waited out, because a plan
            # from the LLM is better than one from the playbook.
            patience = float(self.c("offline_after_seconds", 300))
            long_outage = (budget_used or self.blocked_until - now > patience or now - self._down_since > patience
                           or not self.llm.providers)
            if not (self.c("offline_fallback", True) and long_outage):
                self.state = "daily LLM call budget used" if budget_used else "waiting for an LLM provider"
                return False

        session = self._session_to_review()
        if session is not None:
            self._start("review", SYSTEM_REVIEW, self._review_prompt(session), REVIEW_SCHEMA,
                        {"session_id": session["session_id"]})
            return True

        # Only the research lane's own queue counts: the style lane keeps the total queue full.
        queued = self.conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE status = 'queued' AND lane = 'research'").fetchone()[0]
        low_water = int(self.e.c("simulation.batch_size", 10)) * max(self.e.pool.limit, 1)
        if queued >= low_water or self.e.quota_left() <= queued:
            self.state = "simulating"
            return False

        open_sessions = self.conn.execute("SELECT COUNT(*) FROM research_sessions WHERE status = 'running'").fetchone()[0]
        if open_sessions >= int(self.c("max_open_sessions", 4)):
            self.state = "simulating"
            return False
        ranked = self._rank_datasets() or self._rank_datasets(relax=True)
        if not ranked:
            self.state = ("every dataset in the focus was studied recently or is at today's caps; research waits "
                          "(the explorer and the other lanes keep the slots busy)")
            return False
        uncarded = [r for r in self._interleave(ranked)[:int(self.c("triage_batch", 40))] if r["prior"] is None]
        if len(uncarded) >= 10 and self._llm_ok:      # rating datasets is optional: skipped while offline
            self._start("triage", SYSTEM_TRIAGE, self._triage_prompt(uncarded), TRIAGE_SCHEMA,
                        {"ids": [r["dataset_id"] for r in uncarded]})
            return True
        pick = self._pick(ranked)
        target = pick["target"]
        co = target.combo
        ledger = self.e.explorer.ledger
        rotate = (lambda name: (ledger.touched(co.region, co.delay, name), ledger.hits(co.region, co.delay, name))) \
            if self.c("rotate_fields", False) else None
        variety = self.e.variety
        only = self.e.under_sql(target.combo)
        fields = shortlist_fields(self.conn, target, pick["dataset_id"], int(self.c("fields_shown", 120)), self.scorer(pick),
                                  rotate, int(self.e.c("explorer.family_tries", 2)),
                                  place=(lambda field_id: variety.place("field", field_id)) if variety.on else None)
        if len(fields) < 2:
            with Transaction(self.conn):
                if rotate is None or len(shortlist_fields(self.conn, target, pick["dataset_id"], 3, only=only)) < 2:
                    self._card(pick["dataset_id"], skip=1, reason="no usable fields after filtering")
                else:        # every field was tried without a signal: nothing left to study here for now
                    self._exhausted[(pick["dataset_id"], co.region)] = self.e.clock()
            return True
        prompt, private = self._plan_prompt(pick, fields)
        self._start("plan", SYSTEM_PLAN, prompt, PLAN_SCHEMA,
                    {"pick": pick, "fields": fields, "direction_id": getattr(self, "_plan_direction", None)}, private)
        return True

    def scorer(self, pick: dict[str, Any]) -> Any:
        """Field score for the shortlist, from your field records (None until the style is learned)."""
        style = self.e.style
        if style is None:
            return None
        co = pick["target"].combo
        kept = self.e.retention.category_score(pick["category"]) if pick.get("category") else None
        return lambda f: style.field_score(f["field_id"], co.region, co.delay, pick["dataset_id"], f["coverage"],
                                           f["alphas"], f["mine"], kept)

    def _start(self, kind: str, system: str, prompt: str, schema: dict[str, Any], ctx: dict[str, Any],
               private: str = "", purpose: str | None = None) -> None:
        if not getattr(self, "_llm_ok", True):
            self._offline(kind, ctx)
            return
        self.state = f"asking the LLM ({kind})"
        errors: list[tuple[str, str]] = []
        future = self.pool.submit(self.llm.ask_json, system, prompt, schema, purpose or kind, private=private,
                                  skip=self._over_cap(), on_error=lambda name, message: errors.append((name, message)))
        self.task = {"kind": kind, "future": future, "ctx": ctx, "errors": errors}

    def _problem(self, message: str, wait: float) -> None:
        offline = bool(self.c("offline_fallback", True)) and wait > float(self.c("offline_after_seconds", 300))
        if message != self._last_problem:
            with Transaction(self.conn):
                self.e.event("warning", f"LLM not available: {message[:300]}"
                             + (" Continuing offline with the playbook." if offline else f" Trying again in {wait:.0f} s."))
        self._last_problem = message
        self.blocked_until = self.e.clock() + max(wait, 30.0)
        self.state = "working offline (playbook)" if offline else "waiting for an LLM provider"

    def _offline(self, kind: str, ctx: dict[str, Any]) -> None:
        """No LLM reachable: plan from the playbook and review by rules, so work never stops."""
        self.state = "working offline (playbook)"
        ctx["planner"] = "playbook"
        with Transaction(self.conn):
            if kind == "triage":
                return
            if kind == "plan":
                pick, target = ctx["pick"], ctx["pick"]["target"]
                used = {r[0] for r in self.conn.execute(
                    "SELECT h.title FROM hypotheses h JOIN research_sessions s USING (session_id) WHERE s.dataset_id = ?",
                    (pick["dataset_id"],))}
                group = "industry" if "industry" in target.groups else (target.groups[0] if target.groups else "market")
                data = pb.offline_plan(ctx["fields"], pick["category"], self.playbook, self.e.c("atoms", {}) or {}, group,
                                       int(self.c("hypotheses_per_session", 6)), int(self.c("expressions_per_hypothesis", 5)), used)
                self.offline_sessions += 1
                self._apply_plan(data, ctx)
                return
            session = self.conn.execute("SELECT * FROM research_sessions WHERE session_id = ?", (ctx["session_id"],)).fetchone()
            hyps = []
            for (hyp_id,) in self.conn.execute("SELECT hyp_id FROM hypotheses WHERE session_id = ?", (ctx["session_id"],)).fetchall():
                rows = [dict(r) for r in self.conn.execute(
                    "SELECT expression, COALESCE(train_sharpe, sharpe) AS sharpe, score, turnover, fails FROM agent_candidates "
                    "WHERE hyp_id = ? AND status = 'done'", (hyp_id,))]
                hyps.append({"hyp_id": hyp_id, "rows": rows})
            self._apply_review(pb.offline_review(hyps, session["round"] < int(self.c("max_rounds", 2))), ctx)

    # -- agenda ------------------------------------------------------------------------------

    def _evidence_by_category(self) -> dict[str, float]:
        """0..1 per data category: how much and how well it has worked in your submitted alphas."""
        if self._category_evidence is None:
            rows = self.conn.execute(
                """SELECT d.category_id, COUNT(DISTINCT af.alpha_id), AVG(a.is_sharpe)
                   FROM alpha_datafields af JOIN alphas a USING (alpha_id)
                   JOIN (SELECT DISTINCT dataset_id, category_id FROM datasets) d ON d.dataset_id = af.dataset_id
                   WHERE af.part = 'regular' AND a.date_submitted IS NOT NULL GROUP BY 1""").fetchall()
            top_n = max((r[1] for r in rows), default=1) or 1
            best = max((r[2] or 0 for r in rows), default=1) or 1
            # Half: how much you used the category. Half: how well it kept its Sharpe OUT of sample
            # in your book (falls back to in-sample Sharpe while there is too little OS history).
            kept = self.e.retention.category_score
            self._category_evidence = {
                r[0]: 0.5 * (r[1] / top_n) ** 0.5 + 0.5 * (kept(r[0]) if kept(r[0]) is not None else (r[2] or 0) / best)
                for r in rows}
        return self._category_evidence

    def _rank_datasets(self, relax: bool = False) -> list[dict[str, Any]]:
        """Datasets worth a session now, best first.

        A dataset is not studied again and again: after each session without a confirmed hypothesis it waits
        twice as long as before (`research.revisit_backoff`; 1, 2, 4, 8 ... days, at most
        `research.revisit_max_days`). Measured on 16 Nov - 3 Dec 2026: the same datasets came back five to
        seven times within two to five days.

        `relax` is the second pass, when nothing is left under the once-a-day rule. It used to let any dataset
        back in so that research would not go idle; idle slots are the explorer's job now, so with the backoff
        on it only lets back in what gives a reason: a dataset whose last session confirmed something, or one
        where the explorer found a signal that no session has looked at yet."""
        quota = max(int(self.e.c("quota.simulations_per_day", 5000)), 1)
        day = self.e.today()
        by_dataset = dict(self.conn.execute(
            "SELECT dataset_id, COUNT(*) FROM agent_candidates WHERE sim_day = ? GROUP BY 1", (day,)).fetchall())
        by_category = dict(self.conn.execute(
            """SELECT d.category_id, COUNT(*) FROM agent_candidates c JOIN (SELECT DISTINCT dataset_id, category_id
               FROM datasets) d ON d.dataset_id = c.dataset_id WHERE c.sim_day = ? GROUP BY 1""", (day,)).fetchall())
        cap_dataset = float(self.c("max_share_per_dataset", 0.12)) * quota
        cap_category = float(self.c("max_share_per_category", 0.4)) * quota
        cards = {r[0]: (r[1], r[2]) for r in self.conn.execute("SELECT dataset_id, prior, skip FROM dataset_cards")}
        history = {(r[0], r[1]): (r[2], r[3], r[4]) for r in self.conn.execute(
            "SELECT dataset_id, region, COUNT(*), MAX(created_at), MAX(session_id) FROM research_sessions GROUP BY 1, 2")}
        sessions = {key: v[0] for key, v in history.items()}
        productive = {r[0] for r in self.conn.execute(
            "SELECT DISTINCT session_id FROM hypotheses WHERE status IN ('confirmed', 'mixed')")}
        backoff = bool(self.c("revisit_backoff", False))
        max_days = float(self.c("revisit_max_days", 14))
        lead_weight = float(self.c("lead_weight", 0.5))
        now = self.e.now()
        leads_by_target: dict[str, dict[str, float]] = {}
        # Breadth first: a dataset already studied in the last 20 hours waits for another day.
        since = (self.e.now() - timedelta(hours=20)).isoformat(timespec="seconds")
        recent = {(r[0], r[1], r[2]): r[3] for r in self.conn.execute(
            "SELECT dataset_id, region, universe, COUNT(*) FROM research_sessions WHERE created_at >= ? GROUP BY 1, 2, 3",
            (since,))}
        per_day = int(self.c("sessions_per_dataset_per_day", 1))
        revisits = int(self.c("revisits_per_day", 0))
        running = {tuple(r) for r in self.conn.execute(
            "SELECT dataset_id, region, universe FROM research_sessions WHERE status = 'running'")}
        book = {(r[0], r[1]): r[2] for r in self.conn.execute(
            "SELECT region, data_category_id, alpha_count FROM diversity_snapshots WHERE delay != -1 AND "
            "snapshot_date = (SELECT MAX(snapshot_date) FROM diversity_snapshots)")}
        typical = sorted(book.values())[len(book) // 2] if book else 1
        evidence = self._evidence_by_category()
        include = set(self.e.c("scope.include_categories", []) or [])
        exclude = set(self.e.c("scope.exclude_categories", []) or [])
        skip_ids = set(self.e.c("scope.exclude_datasets", []) or [])
        ranked = []
        for target in self.e.targets:
            co = target.combo
            leads = leads_by_target.setdefault(target.key, self.e.explorer.lead_datasets(co.region, co.delay))
            only = ("AND EXISTS (SELECT 1 FROM datafields f WHERE f.dataset_id = datasets.dataset_id AND f.region = "
                    "datasets.region AND f.delay = datasets.delay AND f.universe = datasets.universe AND f.underutilized = 1)"
                    if self.e.under_only(co.region, co.delay, co.universe) else "")
            for dataset_id, name, category, value_score, pyramid, field_count in self.conn.execute(
                    "SELECT dataset_id, name, category_id, value_score, pyramid_multiplier, field_count FROM datasets "
                    f"WHERE region = ? AND delay = ? AND universe = ? AND field_count > 0 {only}",
                    (co.region, co.delay, co.universe)).fetchall():
                prior, skip = cards.get(dataset_id, (None, 0))
                n_sessions, last_at, last_id = history.get((dataset_id, co.region), (0, None, None))
                held_up = last_id in productive
                # an explorer signal no session has seen yet (the signal is newer than the last session)
                lead = leads.get(dataset_id, 0.0)
                fresh_lead = lead > 0 and self._lead_is_new(dataset_id, co.region, co.delay, last_at)
                done_at = self._exhausted.get((dataset_id, co.region))
                if done_at is not None and self.e.clock() - done_at < 6 * 3600 and not fresh_lead:
                    continue             # every field of it was tried without a signal
                if backoff and n_sessions and not held_up and not fresh_lead:
                    try:
                        age_days = (now - datetime.fromisoformat(last_at)).total_seconds() / 86400.0
                    except (TypeError, ValueError):
                        age_days = 1e9
                    if age_days < min(2.0 ** (n_sessions - 1), max_days):
                        continue
                if backoff and relax and not (held_up or fresh_lead):
                    continue
                profile = self.e.playbook(co.region, co.delay)
                weight = self.e.dataset_weight(profile, co, dataset_id, category)
                first = regions.always_in_scope(profile, dataset_id)
                if ((skip or dataset_id in skip_ids) and not first) or category in exclude or weight == 0 or (
                        include and category not in include and not first):
                    continue
                if by_dataset.get(dataset_id, 0) >= cap_dataset or by_category.get(category, 0) >= cap_category:
                    continue
                if not relax and recent.get((dataset_id, co.region, co.universe), 0) >= per_day:
                    continue
                if relax and ((dataset_id, co.region, co.universe) in running
                              or recent.get((dataset_id, co.region, co.universe), 0) >= per_day + revisits):
                    continue
                ev = evidence.get(category, 0.15)
                gap = 1.0 / (1.0 + book.get((co.region, category), 0) / max(typical, 1))
                base = 0.35 * ev + 0.25 * gap + 0.2 * ((value_score or 3.0) / 10.0) + 0.2 * (((pyramid or 1.0) - 1.0) / 0.9)
                theme = self.e.platform.dataset_theme_multiplier(dataset_id, co.region, co.delay, co.universe)
                base *= 1.0 + float(self.c("theme_weight", 0.25)) * (theme - 1.0)
                base *= weight      # a region playbook: verified datasets first, weak categories later
                score = base * (0.4 + (prior if prior is not None else 3.0) / 5.0) * 0.5 ** sessions.get((dataset_id, co.region), 0)
                # this installation's own preference (variety.py); 1.0 when variety is off
                score *= self.e.variety.taste("dataset", dataset_id) * self.e.variety.taste("category", category)
                if fresh_lead:           # the explorer found something here: worth a reasoned look
                    score *= 1.0 + lead_weight * min(lead, 2.0)
                ranked.append({"target": target, "dataset_id": dataset_id, "name": name, "category": category,
                               "prior": prior, "score": score, "field_count": field_count,
                               "why": f"{category}: your track record {ev:.2f}, gap in your {co.region} book {gap:.2f}, "
                                      f"value score {value_score}, pyramid x{pyramid}"
                                      + (f", theme x{theme}" if theme > 1.0 else "") + ", plausibility "
                                      f"{prior if prior is not None else 'not rated yet'}"
                                      + (f"; a first look by the explorer scored {lead:.2f} here" if fresh_lead else "")})
        ranked.sort(key=lambda r: -r["score"])
        return ranked

    def _lead_is_new(self, dataset_id: str, region: str, delay: int, last_session_at: str | None) -> bool:
        if last_session_at is None:
            return True
        row = self.conn.execute(
            "SELECT 1 FROM agent_candidates WHERE lane = 'explore' AND status = 'done' AND region = ? AND delay = ? "
            "AND dataset_id = ? AND finished_at > ? AND ABS(COALESCE(score, 0)) >= ? LIMIT 1",
            (region, delay, dataset_id, last_session_at, self.e.explorer.ledger.hit_score())).fetchone()
        return row is not None

    @staticmethod
    def _by_target(ranked: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in ranked:
            groups.setdefault(row["target"].key, []).append(row)
        return groups

    def _interleave(self, ranked: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Best of each target in turn, so one region cannot fill the head of the list."""
        groups = list(self._by_target(ranked).values())
        out = []
        for i in range(max((len(g) for g in groups), default=0)):
            out += [g[i] for g in groups if i < len(g)]
        return out

    def _pick(self, ranked: list[dict[str, Any]]) -> dict[str, Any]:
        """Target first (the one with the least work today), then a weighted draw among its best datasets."""
        groups = self._by_target(ranked)
        today = dict(self.conn.execute(
            "SELECT region || '|' || delay || '|' || universe, COUNT(*) FROM agent_candidates WHERE sim_day = ? "
            "GROUP BY 1", (self.e.today(),)).fetchall())
        open_ = dict(self.conn.execute(
            "SELECT region || '|' || delay || '|' || universe, COUNT(*) FROM research_sessions WHERE status = 'running' "
            "GROUP BY 1").fetchall())
        key = min(groups, key=lambda k: (open_.get(k, 0), today.get(k, 0), self.e.rng.random()))
        top = groups[key][:8]
        return self.e.rng.choices(top, weights=[r["score"] for r in top], k=1)[0]

    def _card(self, dataset_id: str, prior: float | None = None, mechanism: str | None = None,
              horizon: str | None = None, skip: int | None = None, reason: str | None = None) -> None:
        self.conn.execute(
            """INSERT INTO dataset_cards(dataset_id, prior, mechanism, horizon, skip, reason, updated_at)
               VALUES (?, ?, ?, ?, COALESCE(?, 0), ?, ?)
               ON CONFLICT(dataset_id) DO UPDATE SET prior = COALESCE(excluded.prior, prior),
                   mechanism = COALESCE(excluded.mechanism, mechanism), horizon = COALESCE(excluded.horizon, horizon),
                   skip = COALESCE(?, skip), reason = COALESCE(excluded.reason, reason), updated_at = excluded.updated_at""",
            (dataset_id, prior, mechanism, horizon, skip, reason, self.e.now_iso(), skip))

    # -- triage ------------------------------------------------------------------------------

    def _triage_prompt(self, rows: list[dict[str, Any]]) -> str:
        lines = ["Rate these datasets.", ""]
        seen = set()
        for r in rows:
            if r["dataset_id"] in seen:
                continue
            seen.add(r["dataset_id"])
            description = self.conn.execute("SELECT description FROM datasets WHERE dataset_id = ? AND description "
                                            "IS NOT NULL LIMIT 1", (r["dataset_id"],)).fetchone()
            lines.append(f"- {r['dataset_id']} | {r['category']} | {r['name']} | {r['field_count']} fields | "
                         f"{(description[0] if description else '')[:260]}")
        return "\n".join(lines)

    def _apply_triage(self, data: dict[str, Any], ctx: dict[str, Any]) -> None:
        rated = set()
        for item in data.get("datasets") or []:
            if item.get("dataset_id") in ctx["ids"]:
                prior = max(1, min(5, int(item.get("prior") or 3)))
                self._card(item["dataset_id"], prior, item.get("mechanism"), item.get("horizon"),
                           skip=1 if prior <= 1 else 0, reason="no plausible mechanism" if prior <= 1 else None)
                rated.add(item["dataset_id"])
        for dataset_id in set(ctx["ids"]) - rated:   # never ask about the same dataset forever
            self._card(dataset_id, 3.0)
        self.e.event("info", f"research: rated {len(rated)} datasets for economic plausibility")

    # -- plan --------------------------------------------------------------------------------

    def _my_evidence(self, category: str, dataset_id: str, region: str) -> list[str]:
        lines = []
        ops = self.conn.execute(
            """SELECT ao.operator, COUNT(DISTINCT ao.alpha_id) FROM alpha_operators ao JOIN alphas a USING (alpha_id)
               WHERE ao.kind = 'call' AND ao.part = 'regular' AND a.date_submitted IS NOT NULL AND ao.alpha_id IN (
                   SELECT af.alpha_id FROM alpha_datafields af JOIN (SELECT DISTINCT dataset_id, category_id FROM datasets) d
                   ON d.dataset_id = af.dataset_id WHERE d.category_id = ?)
               GROUP BY 1 ORDER BY 2 DESC LIMIT 12""", (category,)).fetchall()
        if ops:
            lines.append("Operators in your submitted alphas on this data category: "
                         + ", ".join(f"{o} ({n})" for o, n in ops))
        examples = self.conn.execute(
            """SELECT a.regular_code, a.is_sharpe, a.is_fitness, a.region FROM alphas a
               WHERE a.date_submitted IS NOT NULL AND a.type = 'REGULAR' AND LENGTH(a.regular_code) < 220 AND a.alpha_id IN (
                   SELECT af.alpha_id FROM alpha_datafields af JOIN (SELECT DISTINCT dataset_id, category_id FROM datasets) d
                   ON d.dataset_id = af.dataset_id WHERE d.category_id = ? AND af.part = 'regular')
               ORDER BY (a.alpha_id IN (SELECT alpha_id FROM alpha_datafields WHERE dataset_id = ?)) DESC,
                        a.is_fitness DESC LIMIT 6""", (category, dataset_id)).fetchall()
        for code, sharpe, fitness, reg in examples:
            lines.append(f"  your alpha ({reg}, sharpe {sharpe}, fitness {fitness}): {' '.join(code.split())}")
        return lines

    def _lessons(self, dataset_id: str, category: str, limit: int = 12, ids: bool = False) -> list[str]:
        """Lessons still standing, most trusted first. Confidence moves with later evidence."""
        rows = self.conn.execute(
            "SELECT text, confidence, dataset_id, lesson_id, support, contra FROM lessons WHERE retired = 0 AND "
            "(dataset_id = ? OR category = ?) ORDER BY (dataset_id = ?) DESC, confidence DESC, lesson_id DESC LIMIT ?",
            (dataset_id, category, dataset_id, limit)).fetchall()
        return [f"- {'[lesson_id=' + str(r[3]) + '] ' if ids else ''}({'this dataset' if r[2] == dataset_id else 'same category'}, "
                f"confidence {r[1] or 0:.1f}, supported {r[4]}x, contradicted {r[5]}x) {r[0]}" for r in rows]

    def _track_stats(self, category: str) -> list[str]:
        """What the agent's own experiments in this data category have shown so far, by kind of field."""
        cached = self._stats_cache.get(category)
        if cached and self.e.clock() - cached[0] < 600:
            return cached[1]
        rows = self.conn.execute(
            """SELECT h.fields_json, h.status FROM hypotheses h JOIN research_sessions s USING (session_id)
               JOIN (SELECT DISTINCT dataset_id, category_id FROM datasets) d ON d.dataset_id = s.dataset_id
               WHERE d.category_id = ? AND h.status IN ('confirmed', 'mixed', 'refuted', 'suspect')""", (category,)).fetchall()
        tally: dict[str, list[int]] = {}
        for fields_json, status in rows:
            try:
                kinds = {str(f.get("kind") or "other").lower() for f in json.loads(fields_json or "[]")} or {"other"}
            except ValueError:
                kinds = {"other"}
            for kind in kinds:
                t = tally.setdefault(kind, [0, 0])
                t[0] += 1
                t[1] += status in ("confirmed", "mixed")
        lines = [f"- {kind}: {good} of {n} hypotheses held up" for kind, (n, good) in sorted(tally.items(), key=lambda kv: -kv[1][0])][:8]
        guard = self.conn.execute(
            """SELECT c.verdict, COUNT(*) FROM agent_candidates c JOIN (SELECT DISTINCT dataset_id, category_id FROM datasets) d
               ON d.dataset_id = c.dataset_id WHERE d.category_id = ? AND c.verdict IN ('overfit', 'fragile', 'unstable', 'ready')
               GROUP BY 1""", (category,)).fetchall()
        if guard:
            lines.append("- finalists so far: " + ", ".join(f"{n} {v}" for v, n in guard)
                         + " (overfit = failed the hidden test period or the luck test, fragile = broke when windows changed, "
                           "unstable = profit from few years)")
        self._stats_cache[category] = (self.e.clock(), lines)
        return lines

    def _plan_prompt(self, pick: dict[str, Any], fields: list[dict[str, Any]]) -> tuple[str, str]:
        """(prompt, private). `private` holds your own alpha expressions; it is only sent to providers
        marked share_track_record (Claude on your plan by default), never to free third-party services."""
        target: "Target" = pick["target"]
        co = target.combo
        ds = self.conn.execute(
            "SELECT name, description, category_id, subcategory_name FROM datasets WHERE dataset_id = ? AND region = ? "
            "AND delay = ? AND universe = ?", (pick["dataset_id"], co.region, co.delay, co.universe)).fetchone()
        helpers = [r[0] for r in self.conn.execute(
            f"SELECT field_id FROM datafields WHERE region = ? AND delay = ? AND universe = ? AND field_id IN "
            f"({', '.join('?' for _ in HELPER_FIELDS)})", (co.region, co.delay, co.universe, *HELPER_FIELDS))]
        n_hyp, n_expr = int(self.c("hypotheses_per_session", 6)), int(self.c("expressions_per_hypothesis", 5))
        # `research.compact_prompts`: the same sections, each cut to what a model needs to plan. A free key counts
        # tokens per minute and per day, and a small model reads a short prompt better than a long one.
        compact = bool(self.c("compact_prompts", False))
        direction = directions.pick(self.conn)        # what I asked for on the Research tab, one direction per session
        self._plan_direction = direction["direction_id"] if direction else None
        previous = self.conn.execute(
            "SELECT h.title, h.status, h.note FROM hypotheses h JOIN research_sessions s USING (session_id) "
            "WHERE s.dataset_id = ? ORDER BY h.hyp_id DESC LIMIT ?", (pick["dataset_id"], 6 if compact else 12)).fetchall()
        lines = [
            f"TARGET: region {co.region}, universe {co.universe}, delay {co.delay}. Default settings: "
            f"neutralization {target.settings.get('neutralization')}, decay {target.settings.get('decay')}, "
            f"truncation {target.settings.get('truncation')}. Valid neutralizations: {', '.join(sorted(target.neutralizations))}.",
            "",
            f"DATASET: {pick['dataset_id']} - {ds[0] if ds else ''} (category {ds[2] if ds else ''}"
            f"{', ' + ds[3] if ds and ds[3] else ''})",
            f"{(ds[1] if ds and ds[1] else '')[:400 if compact else 900]}",
            f"Why this dataset was chosen: {pick['why']}",
            *directions.plan_lines(direction["text"] if direction else None),
            *programs.prompt_lines(self.e.overlay(), target.combo.region, target.combo.delay),
            "",
            "FIELDS (id | type | coverage | users on platform | alphas on platform | description | fit). "
            "Fields marked * are already in your submitted alphas; prefer new ones. 'fit' ranks fields for a new, "
            "uncorrelated alpha from the user's own record on the field and its name family, coverage, how crowded it is "
            "on the platform and how its data category held up out of sample; the list is sorted by it.",
        ]
        free = self.e.platform.free_fields(co.region, co.delay, co.universe) if self.e.platform.free_enabled() else set()
        lines += [f"{'*' if f['mine'] else ''}{f['field_id']} | {f['type']} | {f['coverage']} | {f['users']} | "
                  f"{f['alphas']} | {f['description'][:80] if compact else f['description']}"
                  + (f" | {f['why']}" if f.get("why") and not compact else "")
                  + (" | free=yes" if f["field_id"] in free else "") for f in fields]
        lines += ["", f"HELPER FIELDS (price / volume, type MATRIX): {', '.join(helpers)}",
                  f"GROUP FIELDS: {', '.join(target.groups)}", "", "OPERATORS (name: definition)"]
        lines += [f"{r[0]}: {((r[1] or '').splitlines() or [''])[0][:56 if compact else 95]}" for r in self.conn.execute(
            "SELECT name, definition FROM operators ORDER BY category, name")]
        kinds = sorted({pb.guess_kind(f["field_id"], f["description"], pick["category"]) for f in fields})
        recipes = pb.prompt_lines(self.playbook, kinds)
        if recipes:
            lines += ["", "PLAYBOOK (documented mechanisms for the kinds of field in this dataset; use, adapt or reject them)"] + recipes
        kept = self.e.retention.lines(pick["category"], co.region)
        if kept:
            lines += ["", "WHAT HOLDS UP OUT OF SAMPLE IN THE USER'S OWN BOOK (aim for the kind of alpha that survives)"] + kept
        stats = self._track_stats(pick["category"])
        if stats:
            lines += ["", "THIS AGENT'S RESULTS SO FAR IN THIS DATA CATEGORY"] + stats
        evidence = self._my_evidence(pick["category"], pick["dataset_id"], co.region)
        public = [e for e in evidence if not e.startswith("  your alpha")]
        if public:
            lines += ["", "YOUR TRACK RECORD"] + public
        lessons = self._lessons(pick["dataset_id"], pick["category"], limit=6 if compact else 12)
        shown = {r[0] for r in self.conn.execute("SELECT lesson_id FROM lessons WHERE dataset_id = ? OR category = ?",
                                                 (pick["dataset_id"], pick["category"]))}
        query = f"{ds[0] if ds else ''} {(ds[1] if ds and ds[1] else '')[:400]} {' '.join(kinds)} " + \
                " ".join(f["description"] for f in fields[:30])
        lessons += self.retriever.lessons(query, shown)
        if lessons:
            lines += ["", "LESSONS FROM EARLIER RESEARCH"] + lessons
        if previous:
            lines += ["", "ALREADY TESTED ON THIS DATASET (do not repeat)"] + [f"- {t} -> {s}: {(n or '')[:140]}" for t, s, n in previous]
        shown_sims = int(self.c("simulated_shown", 0))
        if shown_sims > 0:
            # `research.simulated_shown`: titles alone did not stop a model from writing the same expressions again
            # (public edition, 9-11 Dec 2026: sessions with 20 of 20 expressions refused as "already simulated").
            done = self.conn.execute(
                "SELECT expression, sharpe, status FROM agent_candidates WHERE dataset_id = ? AND region = ? AND delay = ? "
                "AND status IN ('done', 'queued', 'running', 'failed') ORDER BY cand_id DESC LIMIT ?",
                (pick["dataset_id"], co.region, co.delay, shown_sims)).fetchall()
            if done:
                lines += ["", "EXPRESSIONS ALREADY SIMULATED ON THIS DATASET (an identical one is refused, and the same "
                              "construction with another window is the same idea: write a different construction, use "
                              "other fields, or relate two fields)"]
                lines += [f"- {str(e)[:150]} -> " + (f"sharpe {sh:+.2f}" if sh is not None else st) for e, sh, st in done]
        leads = self.e.explorer.leads(co.region, co.delay, pick["dataset_id"])
        if leads:
            lines += ["", "FIRST LOOKS BY THE AGENT'S EXPLORER ON THIS DATASET (one cheap simulation each, no hypothesis behind "
                          "them; score = sharpe and fitness against the platform's limits, negative = wrong sign). A signal "
                          "is a place to look for a mechanism, not a result: explain it or drop it, do not just re-tune it."]
            lines += [f"- {r['field_id']} | {r['expression'][:120]} | score {r['score']:+.2f} | sharpe {r['sharpe']} | "
                      f"turnover {r['turnover']}" for r in leads]
        left_out = fields[0].get("left_out", 0) if fields else 0
        if left_out:
            lines += ["", f"NOT SHOWN: {left_out} fields of this dataset that were already simulated without a signal, and "
                          "their name families. Do not ask for them."]
        platform = self.e.platform.digest(pick["dataset_id"], co.region, co.delay, co.universe, pick["category"])
        if platform:
            lines += ["", "PLATFORM (themes, pyramids and limits from the user's BRAIN account)"] + [f"- {x}" for x in platform]
        docs = self.retriever.docs(query, int(self.c("docs_passages", 3)))
        if docs:
            lines += ["", "BRAIN LEARN PAGES (most relevant passages; platform guidance, not the user's results)"] + docs
        angles = self.e.variety.lenses(pick["dataset_id"], co.region, self.e.today())
        if angles:
            lines += ["", "RESEARCH ANGLES FOR THIS SESSION (start from these two; many people study this dataset, and an "
                          "idea everybody has is worth little. Another angle is welcome where the data clearly supports it)"]
            lines += [f"- {a}" for a in angles]
        lines += ["", f"TASK: up to {n_hyp} hypotheses, up to {n_expr} expressions each, at most "
                      f"{self._max_operators()} operators per expression."]
        own = [e for e in evidence if e.startswith("  your alpha")]
        parts = []
        if own:
            parts += ["EXAMPLES OF THE USER'S SUBMITTED ALPHAS ON THIS DATA CATEGORY (do not copy them)"] + own
        closest = self.retriever.closest_alphas(pick["dataset_id"], co.region)
        if closest:
            parts += ["", "THE USER'S OWN SIMULATIONS ON THIS DATASET (what worked and what did not)"] + closest
        styled = self.e.style.lines_for(kinds, co.region) if self.e.style else []
        if styled:
            parts += ["", "THE USER'S OWN PATTERNS THAT WORKED ON THESE KINDS OF DATA ({x} = a field; hit rate = share of "
                          "recent simulations at the bar). This is the user's research style: prefer these forms where "
                          "they fit the mechanism"] + styled
        notes = self.retriever.notes(query)
        if notes:
            parts += ["", "THE USER'S OWN RESEARCH NOTES (most relevant passages)"] + notes
        private = ("\n\n" + "\n".join(parts)) if parts else ""
        return "\n".join(lines), private

    def _max_operators(self) -> int:
        return min(int(self.e.c("search.max_operators", 14)), int(self.e.c("guard.max_operators", 10)))

    def _field_type(self, target: "Target", field_id: str) -> tuple[str, str | None, str | None] | None:
        co = target.combo
        row = self.conn.execute(
            "SELECT type, dataset_id, description FROM datafields WHERE field_id = ? AND region = ? AND delay = ? "
            "AND universe = ?", (field_id, co.region, co.delay, co.universe)).fetchone()
        return (row[0], row[1], row[2]) if row else None

    def expression_error(self, expr: str, target: "Target", dataset_id: str) -> str | None:
        parsed = parse(expr)
        if parsed.errors:
            return "; ".join(parsed.errors)
        unknown = sorted(set(parsed.operators) - self.e.known_ops)
        if unknown:
            return f"operators not available: {unknown}"
        problem = self.e.platform.signatures.error(expr, set(target.groups) | SUPPORT_FIELDS)
        if problem:
            return problem
        if sum(parsed.operators.values()) > self._max_operators():
            return "too many operators"
        uses_dataset = False
        for name in parsed.fields:
            if name in target.groups:
                continue
            info = self._field_type(target, name)
            if info is None:
                return f"unknown field {name}"
            field_type, field_dataset, description = info
            if field_type == "GROUP":
                continue
            if name not in HELPER_FIELDS and exclusion_reason(name, description):
                return f"{name} is not a signal ({exclusion_reason(name, description)})"
            if field_type == "VECTOR" and not re.search(rf"vec_\w+\(\s*{re.escape(name)}\b", expr):
                return f"vector field {name} must be inside a vec_ operator"
            uses_dataset = uses_dataset or field_dataset == dataset_id
        return None if uses_dataset else "does not use a field of this dataset"

    ALIASES = {"negate": "reverse", "neg": "reverse", "ts_stddev": "ts_std_dev", "ts_average": "ts_mean",
               "ts_avg": "ts_mean", "absolute": "abs"}

    def _alias(self, expr: str) -> str:
        """negate(x) is reverse(x) on BRAIN. A known other spelling is rewritten when the name asked for does not
        exist and the one meant does; nothing else is touched."""
        known = self.e.known_ops
        for wrong, right in self.ALIASES.items():
            if wrong != right and wrong not in known and right in known and f"{wrong}(" in expr:
                expr = re.sub(rf"\b{wrong}\(", f"{right}(", expr)
        return expr

    def _queue(self, item: dict[str, Any], target: "Target", dataset_id: str, hyp_id: int, round_: int) -> str | None:
        expr = self._alias(tidy_expression(item.get("expr")))
        error = self.expression_error(expr, target, dataset_id)
        if error:
            return error
        settings = dict(target.settings)
        neut = str(item.get("neutralization") or "").upper()
        if neut and neut in target.neutralizations:
            settings["neutralization"] = neut
        decay = item.get("decay")
        if isinstance(decay, int) and 0 <= decay <= 512:
            settings["decay"] = decay
        co = target.combo
        settings, theme = self.e.platform.apply_theme(settings, dataset_id, co.region, co.delay, co.universe,
                                                      sorted(target.neutralizations))
        ok = self.e.enqueue(expr, settings, stage="hypothesis", idea_id=None, target=target, dataset_id=dataset_id,
                            round_=round_, priority=80 + self.e.rng.random(), hyp_id=hyp_id,
                            why=item.get("why"), theme=theme)
        return None if ok else (self.e.last_refusal or "already simulated")

    def _apply_plan(self, data: dict[str, Any], ctx: dict[str, Any]) -> None:
        pick, target = ctx["pick"], ctx["pick"]["target"]
        dataset_id, co, now = pick["dataset_id"], target.combo, self.e.now_iso()
        view = data.get("dataset_view") or {}
        worth = bool(view.get("worth_researching", True))
        if ctx.get("planner") != "playbook":      # an offline plan says nothing about the dataset's merit
            self._card(dataset_id, max(1, min(5, int(view.get("prior") or 3))), view.get("mechanism"), view.get("horizon"),
                       skip=0 if worth else 1, reason=None if worth else "researcher: no plausible mechanism")
        session_id = self.conn.execute(
            "INSERT INTO research_sessions(region, delay, universe, dataset_id, status, why, thesis, created_at, updated_at, "
            "planner, direction_id) VALUES (?, ?, ?, ?, 'running', ?, ?, ?, ?, ?, ?)",
            (co.region, co.delay, co.universe, dataset_id, pick["why"], view.get("mechanism"), now, now,
             ctx.get("planner"), None if ctx.get("planner") == "playbook" else ctx.get("direction_id"))).lastrowid
        queued, rejected, hyps, refused = 0, [], [], []
        for hyp in (data.get("hypotheses") or []) if worth else []:
            hyp_id = self.conn.execute(
                "INSERT INTO hypotheses(session_id, title, mechanism, fields_json, expected_sign, expected_turnover, "
                "refute_if, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (session_id, str(hyp.get("title"))[:200], hyp.get("mechanism"), json.dumps(hyp.get("fields") or []),
                 -1 if hyp.get("expected_sign") == "negative" else 1, hyp.get("expected_turnover"),
                 hyp.get("refute_if"), now)).lastrowid
            for card in hyp.get("fields") or []:
                if not card.get("field_id"):
                    continue
                self.conn.execute(
                    "INSERT OR REPLACE INTO field_cards(dataset_id, field_id, kind, measures, source, usable, updated_at) "
                    "VALUES (?, ?, ?, ?, 'llm', 1, ?)", (dataset_id, card.get("field_id"), card.get("kind"), card.get("measures"), now))
            accepted = 0
            for item in (hyp.get("expressions") or [])[:int(self.c("expressions_per_hypothesis", 5))]:
                error = self._queue(item, target, dataset_id, hyp_id, 1)
                if error:
                    rejected.append(f"{str(item.get('expr'))[:80]}: {error}")
                    refused.append((len(hyps) + 1, str(item.get("expr"))[:200], error))
                else:
                    accepted += 1
            queued += accepted
            hyps.append({"hyp_id": hyp_id, "title": str(hyp.get("title"))[:200], "mechanism": str(hyp.get("mechanism") or "")[:300]})
        ctx.update(session_id=session_id, hyps=hyps, worth=worth)
        asked = sum(min(len(h.get("expressions") or []), int(self.c("expressions_per_hypothesis", 5)))
                    for h in (data.get("hypotheses") or [])) if worth else 0
        # `research.repair_rounds`: when half or more of a plan was refused, the model is told why and writes
        # replacements, once. Without it the refused expressions were only counted (and a session could end empty).
        if (refused and int(self.c("repair_rounds", 0)) > 0 and ctx.get("planner") != "playbook"
                and queued * 2 <= asked and getattr(self, "_llm_ok", True)):
            ctx["repaired"] = True
            self._start("repair", SYSTEM_REPAIR, self._repair_prompt(ctx, refused), REPAIR_SCHEMA, ctx, purpose="plan")
        else:
            self._finish_plan(ctx)
        self.e.event("info", f"research session {session_id} [{ctx.get('planner') or 'llm'}]: {dataset_id} ({co.region}) - "
                             f"{len(data.get('hypotheses') or []) if worth else 0} hypotheses, {queued} simulations queued"
                             + (f", {len(rejected)} expressions rejected before simulation" if rejected else ""))
        for reason in rejected[:5]:
            logger.info("rejected expression: %s", reason)

    def _finish_plan(self, ctx: dict[str, Any]) -> None:
        """A hypothesis with nothing to simulate is refuted as "no valid expression"; a session with nothing is done."""
        now, session_id = self.e.now_iso(), ctx.get("session_id")
        if session_id is None:
            return
        total = 0
        for hyp in ctx.get("hyps") or []:
            n = self.conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE hyp_id = ?", (hyp["hyp_id"],)).fetchone()[0]
            total += n
            if not n:
                self.conn.execute("UPDATE hypotheses SET status = 'refuted', note = 'no valid expression', reviewed_at = ? "
                                  "WHERE hyp_id = ? AND status = 'open'", (now, hyp["hyp_id"]))
        if not total:
            self.conn.execute(
                "UPDATE research_sessions SET status = 'done', summary = ?, updated_at = ? WHERE session_id = ? AND status = 'running'",
                ("nothing testable" if ctx.get("worth", True) else "researcher judged the dataset not worth testing", now, session_id))

    def _repair_prompt(self, ctx: dict[str, Any], refused: list[tuple[int, str, str]]) -> str:
        pick, target = ctx["pick"], ctx["pick"]["target"]
        co = target.combo
        per = int(self.c("expressions_per_hypothesis", 5))
        lines = [f"TARGET: region {co.region}, universe {co.universe}, delay {co.delay}. DATASET: {pick['dataset_id']}.", "",
                 "FIELDS OF THIS DATASET (id | type)"]
        lines += [f"- {f['field_id']} | {f.get('type') or 'MATRIX'}" for f in (ctx.get("fields") or [])[:80]]
        lines += ["", "GROUP FIELDS: " + ", ".join(sorted(target.groups)),
                  "", "OPERATORS AVAILABLE: " + ", ".join(sorted(self.e.known_ops)),
                  "", "YOUR HYPOTHESES"]
        lines += [f"{i}. {h['title']}: {h['mechanism'][:200]}" for i, h in enumerate(ctx.get("hyps") or [], 1)]
        lines += ["", "REFUSED EXPRESSIONS (hypothesis number | expression | why)"]
        lines += [f"- {n} | {expr} | {why}" for n, expr, why in refused[:30]]
        lines += ["", f"TASK: for each hypothesis that lost expressions, write up to {per} replacements that avoid the "
                      "problem named. Give the hypothesis number with each."]
        return "\n".join(lines)

    def _apply_repair(self, data: dict[str, Any], ctx: dict[str, Any]) -> None:
        pick, target = ctx["pick"], ctx["pick"]["target"]
        hyps, per = ctx.get("hyps") or [], int(self.c("expressions_per_hypothesis", 5))
        taken: dict[int, int] = {}
        added, again = 0, 0
        for item in data.get("expressions") or []:
            try:
                number = int(item.get("hypothesis"))
            except (TypeError, ValueError):
                continue
            if not 1 <= number <= len(hyps) or taken.get(number, 0) >= per:
                continue
            taken[number] = taken.get(number, 0) + 1
            if self._queue(item, target, pick["dataset_id"], hyps[number - 1]["hyp_id"], 1) is None:
                added += 1
            else:
                again += 1
        self._finish_plan(ctx)
        self.e.event("info", f"research session {ctx.get('session_id')}: the model was told why its expressions were "
                             f"refused and wrote replacements - {added} more simulations queued"
                             + (f", {again} refused again" if again else ""))

    # -- review ------------------------------------------------------------------------------

    def _session_to_review(self) -> sqlite3.Row | None:
        return self.conn.execute(
            """SELECT s.* FROM research_sessions s WHERE s.status = 'running'
               AND EXISTS (SELECT 1 FROM agent_candidates c JOIN hypotheses h USING (hyp_id) WHERE h.session_id = s.session_id)
               AND NOT EXISTS (SELECT 1 FROM agent_candidates c JOIN hypotheses h USING (hyp_id)
                               WHERE h.session_id = s.session_id AND c.status IN ('queued', 'running'))
               ORDER BY s.session_id LIMIT 1""").fetchone()

    def _review_prompt(self, session: sqlite3.Row) -> str:
        lines = [f"DATASET {session['dataset_id']} in {session['region']} / {session['universe']} / delay {session['delay']}",
                 f"Researcher's view: {session['thesis'] or ''}", f"Round {session['round']} of "
                 f"{int(self.c('max_rounds', 2))}. Follow-ups allowed per hypothesis: "
                 f"{int(self.c('follow_ups_per_hypothesis', 4)) if session['round'] < int(self.c('max_rounds', 2)) else 0}.", ""]
        for hyp in self.conn.execute("SELECT * FROM hypotheses WHERE session_id = ? ORDER BY hyp_id", (session["session_id"],)):
            lines += [f"HYPOTHESIS hyp_id={hyp['hyp_id']}: {hyp['title']}",
                      f"  mechanism: {hyp['mechanism']}",
                      f"  expected: {'positive' if hyp['expected_sign'] > 0 else 'negative'} relation, "
                      f"{hyp['expected_turnover']} turnover; refuted if: {hyp['refute_if']}",
                      "  results (expression | neutralization, decay | train sharpe | fitness | turnover | score | failed checks):"]
            for c in self.conn.execute("SELECT * FROM agent_candidates WHERE hyp_id = ? AND status IN ('done', 'failed') "
                                       "ORDER BY cand_id", (hyp["hyp_id"],)):
                settings = json.loads(c["settings_json"])
                if c["status"] == "failed":
                    lines.append(f"    {c['expression']} | simulation failed: {(c['error'] or '')[:80]}")
                else:
                    lines.append(f"    {c['expression']} | {settings.get('neutralization')}, {settings.get('decay')} | "
                                 f"{c['train_sharpe'] if c['train_sharpe'] is not None else c['sharpe']} | {c['fitness']} | {c['turnover']} | "
                                 f"{c['score'] if c['score'] is None else round(c['score'], 2)} | {c['fails'] or '-'}")
            lines.append("")
        category = self.conn.execute("SELECT category_id FROM datasets WHERE dataset_id = ? LIMIT 1",
                                     (session["dataset_id"],)).fetchone()
        lessons = self._lessons(session["dataset_id"], category[0] if category else "", limit=8, ids=True)
        if lessons:
            lines += ["EARLIER LESSONS (vote supported / contradicted where these results speak to one)"] + lessons
        lines += directions.review_lines(directions.text_of(self.conn, session["direction_id"]))
        return "\n".join(lines)

    def _apply_review(self, data: dict[str, Any], ctx: dict[str, Any]) -> None:
        session = self.conn.execute("SELECT * FROM research_sessions WHERE session_id = ?", (ctx["session_id"],)).fetchone()
        if session is None:
            return
        now = self.e.now_iso()
        target = next((t for t in self.e.targets if (t.combo.region, t.combo.delay, t.combo.universe)
                       == (session["region"], session["delay"], session["universe"])), None)
        own = {r[0] for r in self.conn.execute("SELECT hyp_id FROM hypotheses WHERE session_id = ?", (session["session_id"],))}
        may_follow = target is not None and session["round"] < int(self.c("max_rounds", 2))
        follow = 0
        for item in data.get("hypotheses") or []:
            hyp_id = item.get("hyp_id")
            if hyp_id not in own:
                continue
            status = item.get("status") if item.get("status") in ("confirmed", "mixed", "refuted", "suspect") else "refuted"
            self.conn.execute("UPDATE hypotheses SET status = ?, note = ?, reviewed_at = ? WHERE hyp_id = ?",
                              (status, item.get("note"), now, hyp_id))
            if may_follow and status in ("confirmed", "mixed"):
                for extra in (item.get("follow_ups") or [])[:int(self.c("follow_ups_per_hypothesis", 4))]:
                    follow += self._queue(extra, target, session["dataset_id"], hyp_id, session["round"] + 1) is None
        # Anything the reviewer did not mention stays unproven.
        self.conn.execute("UPDATE hypotheses SET status = 'refuted', note = COALESCE(note, 'not judged by the reviewer'), "
                          "reviewed_at = ? WHERE session_id = ? AND status = 'open'", (now, session["session_id"]))
        category = self.conn.execute("SELECT category_id FROM datasets WHERE dataset_id = ? LIMIT 1",
                                     (session["dataset_id"],)).fetchone()
        for vote in data.get("lesson_votes") or []:
            column = {"supported": "support", "contradicted": "contra"}.get(str(vote.get("vote")))
            if column and isinstance(vote.get("lesson_id"), int):
                # Confidence follows the evidence; a lesson contradicted clearly more often than supported retires.
                self.conn.execute(
                    f"UPDATE lessons SET {column} = {column} + 1 WHERE lesson_id = ? AND session_id != ?",
                    (vote["lesson_id"], session["session_id"]))
                self.conn.execute(
                    "UPDATE lessons SET confidence = (support + 1.0) / (support + contra + 2.0), "
                    "retired = (contra >= support + 2) WHERE lesson_id = ? AND (support + contra) > 0", (vote["lesson_id"],))
        known = {r[0] for r in self.conn.execute("SELECT text FROM lessons WHERE category IS ?", (category[0] if category else None,))}
        for lesson in (data.get("lessons") or [])[:6]:
            if lesson.get("text") and str(lesson["text"])[:600] not in known:
                self.conn.execute(
                    "INSERT INTO lessons(created_at, session_id, dataset_id, category, region, tags, text, confidence) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (now, session["session_id"], session["dataset_id"], category[0] if category else None,
                     session["region"], ",".join(str(t) for t in lesson.get("tags") or []), str(lesson["text"])[:600],
                     float(lesson.get("confidence") or 0.5)))
        if data.get("dataset_status") == "exhausted":
            self._card(session["dataset_id"], skip=1, reason="reviewer: exhausted")
        if follow:
            self.conn.execute("UPDATE research_sessions SET round = round + 1, summary = ?, updated_at = ? WHERE session_id = ?",
                              (data.get("summary"), now, session["session_id"]))
            self.e.event("info", f"research session {session['session_id']} reviewed: {follow} follow-up simulations queued")
            return
        finalists = self._finalists(session["session_id"])
        self.conn.execute("UPDATE research_sessions SET status = 'done', summary = ?, updated_at = ? WHERE session_id = ?",
                          (data.get("summary"), now, session["session_id"]))
        for (hyp_id,) in self.conn.execute("SELECT hyp_id FROM hypotheses WHERE session_id = ? AND status IN ('confirmed', 'mixed')",
                                           (session["session_id"],)).fetchall():
            self.e.lanes.expand(hyp_id)
        self.e.event("info", f"research session {session['session_id']} ({session['dataset_id']}, {session['region']}) done: "
                             f"{finalists} finalist(s). {str(data.get('summary') or '')[:160]}")

    def _finalists(self, session_id: int) -> int:
        """At most one finalist per confirmed / mixed hypothesis; the rest are siblings or vetoed.

        The finalist is chosen on TRAIN sharpe and then gets exactly one shot at the overfitting
        guard (hidden test period, luck test, support). If it fails, no second variant of the same
        hypothesis is tried: picking again after looking at the test period would defeat it."""
        count = 0
        support_min = float(self.e.c("guard.support_min_score", 0.5))
        for hyp_id, status in self.conn.execute("SELECT hyp_id, status FROM hypotheses WHERE session_id = ?", (session_id,)).fetchall():
            ranked = self.e.quality.order(self.conn.execute(
                "SELECT * FROM agent_candidates WHERE hyp_id = ? AND verdict = 'candidate' AND lane = 'research'", (hyp_id,)).fetchall())
            if not ranked:
                continue
            best = ranked[0]             # best train Sharpe; among near-equals the higher margin
            if status in ("confirmed", "mixed"):
                supporting = self.conn.execute(
                    "SELECT COUNT(*) FROM agent_candidates WHERE hyp_id = ? AND status = 'done' AND sharpe > 0 AND score >= ?",
                    (hyp_id, support_min)).fetchone()[0]
                self.conn.execute("UPDATE agent_candidates SET verdict = 'sibling' WHERE hyp_id = ? AND verdict = 'candidate' "
                                  "AND lane = 'research' AND cand_id != ?", (hyp_id, best["cand_id"]))
                count += self.e.promote(best, supporting)
            else:
                self.conn.execute("UPDATE agent_candidates SET verdict = 'vetoed' WHERE hyp_id = ? AND verdict = 'candidate' "
                                  "AND lane = 'research'", (hyp_id,))
        return count
