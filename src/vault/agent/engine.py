"""The alpha agent's engine: plan -> simulate -> evaluate -> refine -> screen -> ready.

Design (see docs/agent.md for the reasoning and sources):
- Staged search. Every new data field gets a few cheap *probes*; fields with signal get the wider
  *expand* grid; promising alphas get *refine* variants chosen by which platform checks they fail.
- A bandit over datasets (Thompson sampling) decides where the next probes go, with a bonus for
  datasets you never used, so the budget flows to fertile and uncrowded data.
- Pass / fail is never invented here: the score is the alpha's sharpe and fitness divided by the
  limits the platform reports in that alpha's own checks, and "passing" means no FAIL check.
- Before an alpha is called ready: local PnL correlation against your submitted alphas and the
  other ready ones, then the platform's own check (self and production correlation).
- Nothing is simulated twice (signature over expression + settings, also against your history).
"""

from __future__ import annotations

from collections import Counter

import hashlib
import json
import logging
import math
import os
import random
import sqlite3
import time

import requests
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from vault.agent import guard
from vault.agent import quality as quality_mod
from vault.agent.correlation import CorrelationBook
from vault.agent.ideas import Idea, load_ideas, save_ideas_to_db
from vault.agent import style as style_mod
from vault.agent.describe import Describer
from vault.agent.lanes import LANED_STAGES, Lanes
from vault.agent.team import Team
from vault.agent.codemode import CodeMode
from vault.agent.variety import Variety
from vault.agent import regions
from vault.agent import programs as programs_mod
from vault.agent.platform_rules import SUPPORT_FIELDS, Platform
from vault.config import code_stamp
from vault.agent.llm import build_chain, chain_signature
from vault.agent.research import Researcher, exclusion_reason
from vault.agent.settings import get_path, load_agent_config, load_rules
from vault.agent.simulator import SimResult, SimulationPool
from vault.agent.superalpha import SuperLab
from vault.agent.robustlab import RobustLab
from vault.agent.osmosis import OsmosisLab
from vault.agent.corrcheck import CorrChecker
from vault.agent.diversity import Diversity, _balanced_wrap, core as expression_core
from vault.agent.analyst import TRANSIENT, ErrorAnalyst, classify
from vault.agent.explorer import NOT_DATA, Explorer, data_fields
from vault.agent.memory import IdeaMemory
from vault.agent.quota import QuotaBook
from vault.agent.scheduler import Scheduler
from vault.notify import desktop as desktop_notify
from vault.analysis.analyze import analyze
from vault.analysis.expr import parse
from vault.client.auth import AuthError
from vault.client.brain import ApiError, BrainClient, RetryExhaustedError
from vault.client.throttle import parse_retry_after
from vault.jobs.scope import Combo, combos
from vault.jobs.sync import store_alphas
from vault.storage.db import Transaction

logger = logging.getLogger(__name__)

SIG_KEYS = ("region", "universe", "delay", "decay", "neutralization", "truncation", "pasteurization",
            "nanHandling", "maxTrade")
HISTORY_COLUMNS = {"neutralization": "neutralization", "decay": "decay", "truncation": "truncation",
                   "pasteurization": "pasteurization", "nanHandling": "nan_handling",
                   "unitHandling": "unit_handling", "maxTrade": "max_trade", "testPeriod": "test_period"}
CORRELATION_CHECKS = ("SELF_CORRELATION", "PROD_CORRELATION")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _norm(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return f"{float(value):g}"
    return str(value)


def signature(expression: str, settings: dict[str, Any]) -> str:
    text = "".join(expression.split()) + "|" + "|".join(_norm(settings.get(k)) for k in SIG_KEYS)
    return hashlib.sha1(text.encode()).hexdigest()


@dataclass
class Evaluation:
    sharpe: float | None
    fitness: float | None
    turnover: float | None
    returns: float | None
    drawdown: float | None
    margin: float | None
    score: float | None
    fails: list[str]
    warnings: list[str]
    passing: bool


RA_REGION = "ALL"       # Region Agnostic simulations: settings region ALL, universe LARGE / MEDIUM / SMALL, delay 1
RA_CHILDREN = 4         # one child alpha per region: USA, EUR, ASI, GLB


def ra_pick(parent: dict[str, Any], children: list[dict[str, Any]],
            fallback_limits: tuple[float | None, float | None]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """The child a Region Agnostic candidate is judged on, and what each region showed.

    The platform's rule (Learn page "Region Agnostic Alpha", Submission Tests): at least two child alphas must
    pass. So the candidate is as good as its second best region: with one region only, that one (and it cannot
    pass). Children are ordered by passing first, then by score."""
    seen = []
    for child in children:
        if not isinstance(child, dict):
            continue
        ev = evaluate(child, fallback_limits)
        settings = child.get("settings") or {}
        seen.append((bool(ev.passing), ev.score if ev.score is not None else -9.0, child,
                     {"region": settings.get("region"), "universe": settings.get("universe"), "alpha_id": child.get("id"),
                      "sharpe": ev.sharpe, "fitness": ev.fitness, "passing": bool(ev.passing), "fails": list(ev.fails)}))
    seen.sort(key=lambda item: (item[0], item[1]), reverse=True)
    info = {"parent": parent.get("id"), "passing": sum(1 for item in seen if item[0]), "regions": [item[3] for item in seen]}
    if not seen:
        return None, info
    return seen[min(1, len(seen) - 1)][2], info


def evaluate(alpha: dict[str, Any], fallback_limits: tuple[float | None, float | None] = (None, None)) -> Evaluation:
    """Score an alpha with the limits the platform itself reports in its checks."""
    is_ = alpha.get("is") or {}
    checks = {c["name"]: c for c in (is_.get("checks") or []) if isinstance(c, dict) and c.get("name")}
    fails = [n for n, c in checks.items() if c.get("result") == "FAIL"]
    warnings = [n for n, c in checks.items() if c.get("result") == "WARNING"]
    sharpe, fitness = is_.get("sharpe"), is_.get("fitness")
    s_lim = (checks.get("LOW_SHARPE") or {}).get("limit") or fallback_limits[0]
    f_lim = (checks.get("LOW_FITNESS") or {}).get("limit") or fallback_limits[1]
    score = None
    if isinstance(sharpe, (int, float)):
        parts = [abs(sharpe) / s_lim if s_lim else abs(sharpe)]
        if isinstance(fitness, (int, float)):
            parts.append(abs(fitness) / f_lim if f_lim else abs(fitness))
        score = math.copysign(min(parts), sharpe)
    passing = bool(checks) and not fails and isinstance(sharpe, (int, float)) and sharpe > 0
    return Evaluation(sharpe, fitness, is_.get("turnover"), is_.get("returns"), is_.get("drawdown"),
                      is_.get("margin"), score, fails, warnings, passing)


@dataclass
class Target:
    combo: Combo
    settings: dict[str, Any]
    groups: list[str]
    neutralizations: set[str]
    tests: tuple[str, ...] = ()      # my testing universes for this target (same region and delay)

    @property
    def key(self) -> str:
        return f"{self.combo.region}|{self.combo.delay}|{self.combo.universe}"


CODE = code_stamp()      # the code this process started with


class Engine:
    def __init__(self, conn: sqlite3.Connection, client: BrainClient, *,
                 config: dict[str, Any] | None = None, ideas: list[Idea] | None = None,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
                 rng: random.Random | None = None, echo: Callable[[str], None] = print,
                 now: Callable[[], datetime] = utc_now, llm: Any = None,
                 notifier: Callable[[str, str], Any] | None = None):
        self.conn = conn
        self.client = client
        self.clock = clock
        self.sleep = sleep
        self.rng = rng or random.Random()
        self.echo = echo
        self.now = now
        self._fixed_config = config
        self.cfg = config if config is not None else load_agent_config(conn)
        self.known_ops = {r[0] for r in conn.execute("SELECT name FROM operators")}
        if ideas is None:
            ideas, problems = load_ideas(self.known_ops)
            for problem in problems:
                self.event("warning", f"idea skipped: {problem}")
        self.ideas = ideas
        self.pool = SimulationPool(
            client, conn, int(self.c("simulation.max_concurrent", 5)), float(self.c("simulation.poll_seconds", 6)),
            float(self.c("simulation.timeout_minutes", 60)), clock, self.now_iso)
        self.book = CorrelationBook(conn, client, float(self.c("finalize.corr_years", 4)),
                                    int(self.c("finalize.min_overlap_days", 120)))
        self.targets: list[Target] = []
        self.arm_weight: dict[str, float] = {}
        self.arm_target: dict[str, Target] = {}
        self.known_sigs: set[str] = set()
        self.limits: dict[int, tuple[float | None, float | None]] = {}
        self.submitted = 0
        self.max_sims: int | None = None
        self._check: dict[str, Any] | None = None
        self._loops = 0
        self._status = "starting"
        self._idea_stats: dict[str, tuple[int, int]] | None = None
        self._idea_stats_at = 0.0
        # research = an LLM plans hypotheses and reviews results; templates = the old template search.
        self.mode = str(self.c("mode", "templates"))
        self._llm = llm
        self.researcher: Researcher | None = None
        self.retention = guard.RetentionBook()
        self.style: style_mod.Style | None = None
        self._style_stamp: str | None = None
        self.variety = Variety(self)             # this installation's own order of research (off unless configured)
        self.lanes = Lanes(self)
        self.rules = load_rules()
        self.platform = Platform(self)
        self.describer = Describer(conn)
        self._props_off_until = 0.0
        self._focus_sig = ""
        self._neut_valid: dict[str, set[str]] = {}
        self._neut_use: Counter = Counter()
        self._overrides_at: str | None = None
        self._auth_warned = False
        self._session_notified = False
        self._notifier = notifier if notifier is not None else desktop_notify
        self.regular = True        # False = SuperAlpha lab only (vault agent run --super-only)
        self.superlab = SuperLab(self)
        self.robustlab = RobustLab(self)    # the last check before I submit by hand (docs/robustness.md)
        self.osmosis = OsmosisLab(self)     # which submitted alphas get Osmosis points (docs/osmosis.md); it only suggests
        self.corr = CorrChecker(self)    # every self-correlation check, one alpha at a time
        self.diversity = Diversity(self)
        self.known_cores: set[str] = set()
        self._test_targets: dict[tuple[str, int, str], Target | None] = {}
        self._overlay: tuple[float, str, programs_mod.Overlay] | None = None     # themes and competitions I follow
        self._my_markets: list[tuple[str, int, str]] = []      # the targets I set myself, without what a program adds
        self._under: dict[tuple[str, int, str], tuple[float, frozenset[str]]] = {}
        self._under_warned: set[tuple[str, int, str]] = set()
        self._programs_said: set[str] | None = None
        self.last_refusal: str | None = None     # why the last enqueue() said no
        self.quota = QuotaBook(self)             # the platform's own count of the daily limit; is "free" free?
        self.analyst = ErrorAnalyst(self)        # static checks and rules learned from failed simulations
        self.memory = IdeaMemory(self)           # dull ideas are not tested again with another window
        self.explorer = Explorer(self)           # first looks at data fields nobody tried, family by family
        self._fixes: dict[str, Any] | None = None             # single-change fixes: the budget per field and day
        self._repair_records: dict[tuple[str, int], tuple[float, dict]] = {}
        self._gate_records: dict[tuple[str, int, str], tuple[float, dict]] = {}
        self._max_trade: str | None = None       # the max trade choice the queue was last brought in line with
        self._retag_at = -1e18
        self._cat_retag_at = -1e18
        self.fix_notes: Counter = Counter()      # why an alpha got no fix (this run)
        self.scheduler = Scheduler(self)         # which work gets a slot; keeps the queues full
        self.quality = quality_mod.Quality(self) # margin and turnover: is the return thin per dollar traded?
        self.codemode = CodeMode(self)           # sessions in which a model writes programs (docs/codemode.md)
        self.team = Team(self)                   # scout, smith, coach: LLM roles in worker threads, never in the way
        self.loop_stats = {"loops": 0, "ms": 0.0, "max_ms": 0.0, "starved": 0}   # is the queue ever the reason a slot waits?
        self._flip_at = -1e18
        self._flip_wait: dict[int, str] = {}     # cand_id -> day its sign-turned form hit a daily cap
        self.flips: Counter = Counter()          # this run: queued | backlog | waiting
        self.extra_errors: Counter = Counter()   # this run: failures of an extra step, by name

    # -- small helpers -----------------------------------------------------------------------

    def c(self, path: str, default: Any = None) -> Any:
        return get_path(self.cfg, path, default)

    def now_iso(self) -> str:
        return self.now().isoformat(timespec="seconds")

    def today(self) -> str:
        offset = float(self.c("quota.day_utc_offset_hours", -5))
        return (self.now() + timedelta(hours=offset)).date().isoformat()

    def event(self, level: str, message: str) -> None:
        getattr(logger, level if level in ("info", "warning", "error") else "info")(message)
        self.conn.execute("INSERT INTO agent_events(ts, level, message) VALUES (?, ?, ?)",
                          (self.now_iso(), level, message))

    def get_state(self, key: str, default: str | None = None) -> str | None:
        row = self.conn.execute("SELECT value FROM agent_state WHERE key = ?", (key,)).fetchone()
        return row[0] if row else default

    def set_state(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO agent_state(key, value, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
            (key, value, self.now_iso()))

    def sims_today(self) -> int:
        """Simulations counted in the platform's daily limit, as the platform counts them: the successful ones
        (Learn page "Understanding simulation limits"), so finished + still running; free ones (only
        Alphas = 0 fields) are not counted. Until 3 Dec 2026 failed simulations and every retry were counted
        here too: on 19 Nov the agent believed 2,725 were used while the platform had counted 1,636.
        `quota.count_failed: true` brings that old, stricter count back."""
        day = self.today()
        strict = bool(self.c("quota.count_failed", False))
        status = "" if strict else "AND status IN ('done', 'running') "
        # a Region Agnostic simulation (region ALL) counts once per child, taken as all four regions
        paid = self.conn.execute(f"SELECT COALESCE(SUM(CASE WHEN region = '{RA_REGION}' THEN {RA_CHILDREN} ELSE 1 END), 0) "
                                 f"FROM agent_candidates WHERE sim_day = ? AND free = 0 {status}", (day,)).fetchone()[0]
        if self.c("superalpha.count_in_quota", True):      # SuperAlpha simulations count too
            paid += self.conn.execute(f"SELECT COUNT(*) FROM super_candidates WHERE sim_day = ? {status}", (day,)).fetchone()[0]
        return paid + (int(self.get_state(f"retried:{day}", "0") or 0) if strict else 0)

    def paid_running(self) -> int:
        """Counted simulations in flight (the platform has not finished counting them yet)."""
        return self.conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE status = 'running' AND free = 0").fetchone()[0]

    def free_today(self, key: tuple[str, int, str] | None = None) -> int:
        """Free simulations started today (in one universe, or in all)."""
        if key is None:
            return self.conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE sim_day = ? AND free = 1",
                                     (self.today(),)).fetchone()[0]
        return self.conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE sim_day = ? AND free = 1 AND region = ? "
                                 "AND delay = ? AND universe = ?", (self.today(), *key)).fetchone()[0]

    def queued_free(self, key: tuple[str, int, str]) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE status = 'queued' AND free = 1 AND region = ? "
                                 "AND delay = ? AND universe = ?", key).fetchone()[0]

    def quota_left(self) -> int:
        """Counted simulations the agent may still start today: my own cap, and the platform's own number
        whenever a response carried it."""
        return self.quota.left()

    def free_left(self) -> int:
        if not self.platform.free_enabled():
            return 0
        return int(self.c("quota.free_max_per_day", 5000)) - self.free_today()

    def free_keys(self) -> dict[tuple[str, int, str], int]:
        """Universes with queued free simulations that may still start today -> how many."""
        if not self.platform.free_enabled():
            return {}
        out = {}
        for region, delay, universe, n in self.conn.execute(
                "SELECT region, delay, universe, COUNT(*) FROM agent_candidates WHERE status = 'queued' AND free = 1 "
                "GROUP BY 1, 2, 3").fetchall():
            allowed = self.quota.free_allowance((region, delay, universe))
            if allowed > 0:
                out[(region, delay, universe)] = min(n, allowed)
        return out

    def runs_free(self, row: sqlite3.Row) -> bool:
        """Is this queued candidate one the platform will not count, as things stand now?"""
        return bool(row["free"]) and self.platform.free_enabled() \
            and not self.quota.suspended((row["region"], row["delay"], row["universe"]))

    def free_counted(self, keys: list[str]) -> None:
        """The platform's count showed that "free" simulations are counted in these universes ("REGION|DELAY|UNIVERSE"):
        what is queued there for free is dropped (first looks) or counted from now on (everything else)."""
        for text in keys:
            region, delay, universe = text.split("|")
            where = "status = 'queued' AND free = 1 AND region = ? AND delay = ? AND universe = ?"
            args = (region, int(delay), universe)
            self.conn.execute(f"UPDATE agent_candidates SET status = 'cancelled', error = 'free simulations are counted "
                              f"in this universe' WHERE {where} AND lane = 'explore'", args)
            self.conn.execute(f"UPDATE agent_candidates SET free = 0 WHERE {where}", args)
        self.scheduler.invalidate()

    # -- setup -------------------------------------------------------------------------------

    def setup(self) -> None:
        """Everything that needs the vault's data: analysis, targets, arms, known signatures."""
        n_alphas = self.conn.execute("SELECT COUNT(*) FROM alphas").fetchone()[0]
        n_analyzed = self.conn.execute("SELECT COUNT(*) FROM alpha_analysis").fetchone()[0]
        if n_alphas != n_analyzed:
            analyze(self.conn, only_new=n_analyzed > 0)
        with Transaction(self.conn):
            save_ideas_to_db(self.conn, self.ideas, self.now_iso())
        disabled = {r[0] for r in self.conn.execute("SELECT idea_id FROM agent_ideas WHERE enabled = 0")}
        self.ideas = [i for i in self.ideas if i.id not in disabled]
        self._load_limits()
        self._load_known_signatures()
        self.targets = self._resolve_targets()
        self._ensure_arms()
        self.retention = guard.RetentionBook.build(self.conn)
        self._load_style(build_if_stale=True)
        self._focus_sig = self._focus_signature()
        self.cancel_other_neutralizations()
        self._rescreen()
        self.universe_backfill()
        self.explorer.setup()                 # the coverage ledger: every field any candidate ever used
        self.quality.setup()                  # what turnover and margin my submitted alphas have
        self.team.setup()                     # the retrieval index is built in the background
        remembered = self.memory.load()
        rules = self.analyst.refresh(force=True)
        if remembered or rules:
            self.event("info", f"memory: {remembered:,} ideas that showed nothing are not tested again with another window; "
                               f"error analyst: {rules} blocking rule(s) from failed simulations")
        if self.mode == "research":
            llm = self._llm or build_chain(self.c("research", {}) or {}, self.clock)
            self._chain_sig = chain_signature(self.c("research", {}) or {})
            self.researcher = Researcher(self, llm)
            dropped = self.conn.execute("UPDATE agent_candidates SET status = 'cancelled' WHERE status = 'queued' "
                                        "AND COALESCE(lane, 'template') = 'template'").rowcount
            if dropped:
                self.event("info", f"research mode: cancelled {dropped} queued template simulations")
        self.apply_feedback()
        self.event("info", "targets: " + ", ".join(str(t.combo) for t in self.targets)
                   + f"; ideas: {len(self.ideas)}; arms: {len(self.arm_weight)}")

    def _load_limits(self) -> None:
        """Most common LOW_SHARPE / LOW_FITNESS limits per delay, as reported by the platform on your alphas."""
        for delay, in self.conn.execute("SELECT DISTINCT delay FROM alphas WHERE delay IS NOT NULL").fetchall():
            pair = []
            for name in ("LOW_SHARPE", "LOW_FITNESS"):
                row = self.conn.execute(
                    "SELECT k.limit_value FROM alpha_checks k JOIN alphas a USING (alpha_id) WHERE k.name = ? "
                    "AND a.delay = ? AND k.limit_value IS NOT NULL GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 1",
                    (name, delay)).fetchone()
                pair.append(row[0] if row else None)
            self.limits[delay] = (pair[0], pair[1])

    def _load_known_signatures(self) -> None:
        self.known_sigs = {r[0] for r in self.conn.execute("SELECT sig FROM agent_candidates")}
        # The same alpha behind wrappers that change nothing (rank(rank(x)), zscore(rank(x))) counts as known.
        self.known_cores = set()
        for expression, settings_json in self.conn.execute(
                "SELECT expression, settings_json FROM agent_candidates WHERE status != 'cancelled'"):
            try:
                self.known_cores.add(signature(expression_core(expression), json.loads(settings_json)))
            except ValueError:
                continue
        rows = self.conn.execute(
            "SELECT regular_code, region, universe, delay, decay, neutralization, truncation, pasteurization, "
            "nan_handling, max_trade FROM alphas WHERE regular_code IS NOT NULL")
        for r in rows:
            settings = {"region": r[1], "universe": r[2], "delay": r[3], "decay": r[4], "neutralization": r[5],
                        "truncation": r[6], "pasteurization": r[7], "nanHandling": r[8], "maxTrade": r[9]}
            self.known_sigs.add(signature(r[0], settings))

    def _resolve_targets(self) -> list[Target]:
        valid = {(c.region, c.delay, c.universe): c for c in combos(self.conn)}
        wanted = self.c("scope.targets", "auto")
        chosen: list[Combo] = []
        tests: dict[tuple[str, int, str], list[str]] = {}
        if isinstance(wanted, list):
            for t in wanted:
                key = (str(t.get("region")), int(t.get("delay", 1)), str(t.get("universe")))
                if key in valid:
                    chosen.append(valid[key])
                    tests[key] = [str(u) for u in (t.get("test_universes") or [])]
                else:
                    self.event("warning", f"target {key} is not a valid combination for your account; skipped")
        else:
            rows = self.conn.execute("SELECT region, delay, universe, COUNT(*) FROM alphas WHERE type = 'REGULAR' "
                                     "GROUP BY 1, 2, 3 ORDER BY 4 DESC").fetchall()
            for region, delay, universe, _ in rows:
                if (region, delay, universe) in valid:
                    chosen.append(valid[(region, delay, universe)])
                if len(chosen) >= int(self.c("scope.auto_top_n", 4)):
                    break
            if not chosen and valid:
                # No alphas yet to tell: USA TOP3000 delay 1 where the account has it, else the first region that is
                # not ALL (region ALL = Region Agnostic simulations, four regions at once: a choice, never a default).
                usual = valid.get(("USA", 1, "TOP3000"))
                rest = sorted(c for c in valid.values() if c.region != RA_REGION) or sorted(valid.values())
                chosen = [usual or rest[0]]
        self._my_markets = [(c.region, c.delay, c.universe) for c in chosen]
        self._overlay = None                 # read again with the targets I have now
        for key in self.overlay().targets:   # a theme or competition I follow: its markets, while it runs
            if key in valid and valid[key] not in chosen:
                chosen.append(valid[key])
        targets = []
        for combo in chosen:
            target = self._target(combo)
            mine = tests.get((combo.region, combo.delay, combo.universe), [])
            target.tests = tuple(dict.fromkeys(
                u for u in mine if u != combo.universe and (combo.region, combo.delay, u) in valid))
            targets.append(target)
        self._test_targets = {}
        return targets

    # -- themes and competitions that run now (vault.agent.programs) ----------------------------

    def overlay(self) -> programs_mod.Overlay:
        """What the themes and competitions I follow add to the focus today. Read again every few minutes, and at
        once when I switch one on or off; when a program's last day is over it is not in here any more."""
        today = self.today()
        key = json.dumps([today, self.c("programs.enabled", True), self.c("programs.follow", "ask"), self.c("programs.on", []),
                          self.c("programs.off", []), self._my_markets], default=str)
        kept = self._overlay
        if kept is not None and kept[1] == key and self.clock() - kept[0] < float(self.c("programs.refresh_minutes", 10)) * 60:
            return kept[2]
        try:
            found = programs_mod.overlay(self.conn, programs_mod.collect(self.conn, today), self.c, today, self._my_markets) \
                if self.c("programs.enabled", True) else programs_mod.Overlay()
        except Exception:                  # reading an announcement must never stop the agent
            logger.exception("themes and competitions could not be read")
            found = kept[2] if kept is not None else programs_mod.Overlay()
        self._overlay = (self.clock(), key, found)
        now = {p.key for p in found.programs}
        if self._programs_said is not None and now != self._programs_said:
            titles = {p.key: p for p in found.programs}
            for k in sorted(now - self._programs_said):
                self.event("info", f"following the {titles[k].kind} \"{titles[k].title}\" until {titles[k].end}: "
                                   f"{programs_mod.describe(titles[k])}")
            if self._programs_said - now:
                self.event("info", f"{len(self._programs_said - now)} theme or competition is over or switched off: "
                                   "the agent is back on the focus you set")
        self._programs_said = now
        return found

    def under_only(self, region: str, delay: int, universe: str) -> bool:
        """Only under-utilised fields in this market: my switch on the Research tab, or a theme I follow that asks
        for them. A theme's rule waits until the vault has BRAIN's flags for the market (it could only stop the
        agent); my own switch holds at once, and the agent says when the flags are missing."""
        if bool(self.c("scope.underutilized_only", False)):
            return True
        return self.overlay().under_only(region, delay) and bool(self.under_fields(region, delay, universe))

    def under_fields(self, region: str, delay: int, universe: str) -> frozenset[str]:
        """Fields BRAIN marks Underutilized in a market (GET /data-fields), as the vault last downloaded them."""
        key = (region, delay, universe)
        kept = self._under.get(key)
        if kept is None or self.clock() - kept[0] > 600:
            try:
                names = frozenset(r[0] for r in self.conn.execute(
                    "SELECT field_id FROM datafields WHERE region = ? AND delay = ? AND universe = ? AND underutilized = 1", key))
            except sqlite3.OperationalError:       # a database from before the flag
                names = frozenset()
            kept = self._under[key] = (self.clock(), names)
            if not names and bool(self.c("scope.underutilized_only", False)) and key not in self._under_warned:
                self._under_warned.add(key)
                self.event("warning", f"under-utilised fields only is on, but the vault has no Underutilized flags for {region} "
                                      f"delay {delay} {universe} yet: the agent downloads its data fields again in the "
                                      "background (or run: vault sync datafields --full). Until then nothing is queued there.")
        return kept[1]

    def under_sql(self, co: Combo, alias: str = "") -> str:
        """A WHERE piece for a field query in a market: nothing, or only the flagged fields."""
        return f" AND {alias}underutilized = 1" if self.under_only(co.region, co.delay, co.universe) else ""

    def _target(self, combo: Combo) -> Target:
        settings = dict(self.c("simulation.default_settings", {}) or {})
        if self.c("simulation.settings_from_history", True):
            columns = ", ".join(HISTORY_COLUMNS.values())
            row = self.conn.execute(
                f"SELECT {columns}, COUNT(*) n FROM alphas WHERE type = 'REGULAR' AND region = ? AND delay = ? "
                f"AND universe = ? GROUP BY {columns} ORDER BY n DESC LIMIT 1",
                (combo.region, combo.delay, combo.universe)).fetchone()
            if row:
                for key, value in zip(HISTORY_COLUMNS, row):
                    if value is not None:
                        settings[key] = value
        settings.update({"instrumentType": combo.instrument_type, "region": combo.region,
                         "universe": combo.universe, "delay": combo.delay})
        settings.setdefault("language", "FASTEXPR")
        settings.setdefault("visualization", False)
        neutralizations = {r[0] for r in self.conn.execute(
            "SELECT value FROM settings_options WHERE option = 'neutralization' AND region = ?", (combo.region,))}
        chosen = self.allowed_neutralizations(combo.region)
        if chosen:                  # my choice on the dashboard: the lanes and the LLM only see these
            neutralizations = set(chosen)
        if neutralizations and settings.get("neutralization") not in neutralizations:
            settings["neutralization"] = "NONE" if "NONE" in neutralizations else sorted(neutralizations)[0]
        groups = list(self.c("scope.groups", ["subindustry", "industry", "sector", "market"]))
        if combo.region in (self.c("scope.country_group_regions", []) or []):
            groups.append("country")
        profile = self.playbook(combo.region, combo.delay)
        if profile:                 # the region's playbook: its baseline settings, groups and neutralization order
            settings.update(self.playbook_settings(profile))
            groups = list(profile.get("groups") or groups)
            order = profile.get("neutralization") or {}
            if not chosen:          # nothing ticked on the dashboard: the playbook's own lists, without the "watch" ones
                listed = {n for key in ("start", "diversity", "robust_trap") for n in order.get(key) or []}
                neutralizations = (neutralizations & listed) or (neutralizations - set(order.get("watch") or [])) or neutralizations
            best = regions.preferred_neutralization(profile, neutralizations)
            if best:
                settings["neutralization"] = best
        return Target(combo, settings, groups, neutralizations)

    def playbook(self, region: str, delay: int) -> dict[str, Any] | None:
        """The region's playbook (knowledge/regions/<REGION>.yaml) when `playbooks.regions` lists the region."""
        if not self.c("playbooks.enabled", True):
            return None
        if str(region).upper() not in [str(r).upper() for r in (self.c("playbooks.regions", ["ASI"]) or [])]:
            return None
        return regions.load(region, delay)

    def playbook_settings(self, profile: dict[str, Any]) -> dict[str, Any]:
        """The playbook's baseline settings, with max trade (daily position-change control) as I chose it:
        `playbooks.max_trade` true = ON (the ASI guide's baseline), false = OFF."""
        base = dict(profile.get("settings") or {})
        if "maxTrade" in base:
            base["maxTrade"] = "ON" if self.c("playbooks.max_trade", True) else "OFF"
        return base

    def apply_max_trade_choice(self) -> int:
        """When the choice changes: queued simulations of a playbook region with the other value are cancelled
        (the lanes queue new ones). Fixes, neighbours and universe tests keep the settings of their alpha."""
        choice = "ON" if self.c("playbooks.max_trade", True) else "OFF"
        if choice == self._max_trade:
            return 0
        first, self._max_trade = self._max_trade is None, choice
        cancelled = 0
        for t in self.targets:
            if "maxTrade" in ((self.playbook(t.combo.region, t.combo.delay) or {}).get("settings") or {}):
                t.settings["maxTrade"] = choice
        for region in {t.combo.region for t in self.targets if self.playbook(t.combo.region, t.combo.delay)
                       and "maxTrade" in (self.playbook(t.combo.region, t.combo.delay).get("settings") or {})}:
            cancelled += self.conn.execute(
                "UPDATE agent_candidates SET status = 'cancelled', error = ? WHERE status = 'queued' AND region = ? "
                "AND stage NOT IN ('fix', 'robust', 'universe') AND COALESCE(json_extract(settings_json, '$.maxTrade'), '') != ?",
                (f"max trade is now {choice}", region, choice)).rowcount
        if cancelled or not first:
            self.event("info", f"max trade (daily position-change control) is {choice} for new simulations in playbook regions"
                               + (f"; {cancelled} queued simulations with the other value cancelled" if cancelled else ""))
        return cancelled

    def apply_playbook(self, profile: dict[str, Any], expression: str, settings: dict[str, Any], stage: str,
                       dataset_id: str | None) -> tuple[str, dict[str, Any], str | None]:
        """(expression, settings, reason it is not simulated). A port keeps its expression: it is the unchanged baseline."""
        if regions.dataset_weight(profile, dataset_id, None) == 0:
            return expression, settings, "playbook: dataset too sparse in this region"
        settings = dict(settings)
        base = self.playbook_settings(profile)
        # My choice on the dashboard (playbooks.max_trade). With it OFF a fix may still switch it ON: that is the
        # guide's single-change fix for investability and turnover.
        if "maxTrade" in base and not (stage == "fix" and base["maxTrade"] == "OFF"):
            settings["maxTrade"] = base["maxTrade"]
        if stage != "fix" and "truncation" in base:
            settings["truncation"] = base["truncation"]
        low, high = profile.get("decay_range") or [0, 512]
        settings["decay"] = int(min(max(int(settings.get("decay") or 0), low), high))
        if stage != "port" and profile.get("country_rank"):
            expression = regions.country_rank(expression)
        if profile.get("power_pool") and regions.pp_counts(expression, self.rules)["ok"] is False:
            return expression, settings, "playbook: over the Power Pool limits"
        if stage != "port" and profile.get("currency_safe") and not regions.currency_safe(expression, regions.data_fields(expression)):
            return expression, settings, "playbook: raw currency level across countries"
        return expression, settings, None

    def repair(self, row: sqlite3.Row, profile: dict[str, Any], facts: dict[str, Any], sharpe: Any) -> int:
        """An alpha with an edge that failed a gate of its region: queue the playbook's single-change fixes."""
        depth = int(row["round"] or 0) if row["stage"] == "fix" else 0
        minimum = (self.rules.get("power_pool") or {}).get("min_sharpe")
        if depth >= int(profile.get("repair_depth", 2)) or not regions.can_repair(facts, sharpe, minimum):
            return 0
        target = self._target_for(row)
        if target is None:
            return 0
        budget = regions.repair_budget(profile)
        if depth and not self._fix_helped(row, facts):
            self.fix_notes["a fix that did not move its gate is not fixed again"] += 1
            return 0
        fields = sorted(regions.data_fields(row["expression"]), key=row["expression"].index)
        state = self._fix_state()
        keys = [(row["region"], row["delay"], row["universe"], f) for f in fields if f not in NOT_DATA]
        used = max((state["fields"][k] for k in keys), default=0)
        room = min(int(budget["per_field"]) - used,
                   int(float(budget["share_per_day"]) * max(int(self.c("quota.simulations_per_day", 5000)), 1)) - state["today"])
        if room <= 0:
            self.fix_notes["fix budget of the field used up" if used >= int(budget["per_field"]) else "fix budget of the day used up"] += 1
            if used >= int(budget["per_field"]) and keys and keys[0] not in state["told"]:
                state["told"].add(keys[0])
                self.event("info", f"{keys[0][3]} ({row['region']}): {used} single-change fixes spent on this field, no more; "
                                   f"the simulations go to other fields")
            return 0
        why = ", ".join(facts["failed_gates"]) or "turnover above the target"
        plans = regions.repairs(profile, row["expression"], json.loads(row["settings_json"]), facts,
                                sorted(target.neutralizations), self.rules, record=self.repair_record(row["region"], row["delay"]))
        if not plans:
            self.fix_notes[f"no fix known to clear {why}"] += 1
            return 0
        queued = 0
        for expression, settings, label in plans[:room]:
            if self.enqueue(expression, settings, stage="fix", idea_id=f"fix: {label}"[:120], target=target,
                            field_id=row["field_id"] or (fields[0] if fields else None), dataset_id=row["dataset_id"],
                            parent_id=row["cand_id"], round_=depth + 1, priority=float(budget["priority"]) + self.rng.random(),
                            pattern=row["pattern"], why=f"{label}; the version before failed {why}"):
                queued += 1
                state["today"] += 1
                for k in keys:
                    state["fields"][k] += 1
        if queued:
            self.event("info", f"{row['alpha_id']} ({row['region']}) sharpe {sharpe} failed {why}: {queued} single-change fixes queued")
        return queued

    def dataset_weight(self, profile: dict[str, Any] | None, co: Combo, dataset_id: str | None, category: str | None) -> float:
        """The playbook's weight of a dataset, times what its alphas did on the region's gates here so far:
        data whose alphas with an edge keep failing Japan or the robust universe is drawn less, data that passes more."""
        weight = regions.dataset_weight(profile, dataset_id, category)
        if weight and dataset_id and self.overlay().recommended(co.region, dataset_id):
            weight *= float(self.c("programs.dataset_boost", 2.0))     # a theme I follow recommends it
        if not profile or weight == 0:
            return weight
        key, now = (co.region, co.delay, co.universe), self.clock()
        kept = self._gate_records.get(key)
        if kept is None or now - kept[0] > 1800:
            minimum = (self.rules.get("power_pool") or {}).get("min_sharpe")
            since = (self.now() - timedelta(days=float(regions.repair_budget(profile)["window_days"]))).isoformat(timespec="seconds")
            record = regions.gate_record(self.conn, *key, minimum, since) if isinstance(minimum, (int, float)) else {}
            kept = (now, record)
            self._gate_records[key] = kept
        return weight * regions.gate_factor(kept[1], dataset_id, profile)

    def repair_record(self, region: str, delay: int) -> dict[tuple[str, str], dict[str, Any]]:
        """What each fix did to each gate in this region lately (regions.repair_record), kept for ten minutes."""
        key, now = (region, delay), self.clock()
        kept = self._repair_records.get(key)
        if kept is None or now - kept[0] > 600:
            days = float(regions.repair_budget(self.playbook(region, delay)).get("window_days", 45))
            since = (self.now() - timedelta(days=days)).isoformat(timespec="seconds")
            kept = (now, regions.repair_record(self.conn, region, delay, since))
            self._repair_records[key] = kept
        return kept[1]

    def _fix_state(self) -> dict[str, Any]:
        """Fix simulations per data field (ever) and today: the budget the fixes are held to."""
        day = self.today()
        state = self._fixes
        if state is None or state["day"] != day:
            told = state["told"] if state else set()
            state = {"day": day, "fields": Counter(), "today": 0, "told": told}
            for region, delay, universe, expression, sim_day, status in self.conn.execute(
                    "SELECT region, delay, universe, expression, sim_day, status FROM agent_candidates "
                    "WHERE stage = 'fix' AND status != 'cancelled'"):
                for name in regions.data_fields(expression):
                    if name not in NOT_DATA:
                        state["fields"][(region, delay, universe, name)] += 1
                state["today"] += int(sim_day == day or (status == "queued" and sim_day is None))
            self._fixes = state
        return state

    def _fix_helped(self, row: sqlite3.Row, facts: dict[str, Any]) -> bool:
        """A fixed version earns another fix only when the first one helped: fewer failed gates, or a failed
        gate's value moved toward what it needs."""
        parent = self.conn.execute("SELECT region_json FROM agent_candidates WHERE cand_id = ?", (row["parent_id"],)).fetchone()
        try:
            before = json.loads(parent[0]) if parent and parent[0] else None
        except ValueError:
            before = None
        if not before:
            return True
        if len(facts["failed_gates"]) < len(before.get("failed_gates") or []):
            return True
        for gate in facts["failed_gates"]:
            name = regions.GATE_VALUE.get(gate, (None,))[0]
            now, was = facts.get(name) if name else None, before.get(name) if name else None
            if isinstance(now, (int, float)) and isinstance(was, (int, float)) and now > was + 0.01:
                return True
        return False

    def _ensure_arms(self) -> None:
        include = set(self.c("scope.include_categories", []) or [])
        exclude = set(self.c("scope.exclude_categories", []) or [])
        skip_datasets = set(self.c("scope.exclude_datasets", []) or [])
        novelty = float(self.c("search.novelty_bonus", 0.6))
        used = {(r[0], r[1]) for r in self.conn.execute(
            "SELECT DISTINCT af.region, af.dataset_id FROM alpha_datafields af JOIN alphas a USING (alpha_id) "
            "WHERE af.part = 'regular' AND af.dataset_id IS NOT NULL AND a.date_submitted IS NOT NULL")}
        self.arm_weight.clear()
        self.arm_target.clear()
        with Transaction(self.conn):
            for target in self.targets:
                co = target.combo
                only = ("AND EXISTS (SELECT 1 FROM datafields f WHERE f.dataset_id = datasets.dataset_id AND f.region = "
                        "datasets.region AND f.delay = datasets.delay AND f.universe = datasets.universe AND f.underutilized = 1)"
                        if self.under_only(co.region, co.delay, co.universe) else "")
                rows = self.conn.execute(
                    "SELECT dataset_id, category_id, value_score, pyramid_multiplier FROM datasets WHERE region = ? "
                    f"AND delay = ? AND universe = ? AND field_count > 0 {only}", (co.region, co.delay, co.universe)).fetchall()
                for dataset_id, category, value_score, pyramid in rows:
                    if dataset_id in skip_datasets or category in exclude or (include and category not in include):
                        continue
                    arm = f"{target.key}|{dataset_id}"
                    self.conn.execute(
                        "INSERT OR IGNORE INTO agent_arms(arm, region, delay, universe, dataset_id, updated_at) "
                        "VALUES (?, ?, ?, ?, ?, ?)", (arm, co.region, co.delay, co.universe, dataset_id, self.now_iso()))
                    weight = (pyramid or 1.0) * (0.75 + 0.05 * (value_score or 3.0))
                    if (co.region, dataset_id) not in used:
                        weight *= 1.0 + novelty
                    if self.overlay().recommended(co.region, dataset_id):
                        weight *= float(self.c("programs.dataset_boost", 2.0))
                    self.arm_weight[arm] = weight
                    self.arm_target[arm] = target

    def reload_config(self) -> None:
        if self._fixed_config is not None:
            return
        self.cfg = load_agent_config(self.conn)
        self.pool.max_concurrent = int(self.c("simulation.max_concurrent", 5))
        self.pool.poll_seconds = float(self.c("simulation.poll_seconds", 6))
        if self._focus_signature() != self._focus_sig:
            self.apply_focus()
        row = self.conn.execute("SELECT updated_at FROM agent_state WHERE key = 'style_built'").fetchone()
        if row and row[0] != self._style_stamp:       # rebuilt by the daily sync: use the new knowledge
            self.retention = guard.RetentionBook.build(self.conn)
            self._load_style()
            self.apply_feedback()
            self.event("info", "reloaded your style model and out-of-sample book after a sync")
        if self.researcher is not None and self._llm is None:
            sig = chain_signature(self.c("research", {}) or {})
            if sig != getattr(self, "_chain_sig", sig):     # providers, models or keys changed on the dashboard
                from vault.agent.llm import LLMChain
                chain: LLMChain = build_chain(self.c("research", {}) or {}, self.clock)
                self.researcher.llm = chain
                self.researcher.blocked_until = 0.0
                self.event("info", "LLM providers changed: now " + (", ".join(chain.names()) or "none"))
            self._chain_sig = sig
        self.maybe_learn()

    # -- learning loop: your newest alphas and out-of-sample results ----------------------------

    def maybe_learn(self) -> None:
        """Once a day, start `vault learn` in the background: sync your newest and submitted alphas,
        re-analyse them and rebuild the style model. The agent reloads the result by itself."""
        if not self.c("feedback.daily_learn", True) or self._fixed_config is not None:
            return
        hours = float(self.c("feedback.every_hours", 24))
        last = self.get_state("learn_started")
        if last and (self.now() - datetime.fromisoformat(last)).total_seconds() < hours * 3600:
            return
        self.set_state("learn_started", self.now_iso())
        import subprocess
        import sys
        from vault.config import PROJECT_ROOT
        logs = PROJECT_ROOT / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        flags = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW) if os.name == "nt" else 0
        with open(logs / "learn.log", "a", encoding="utf-8") as out:
            subprocess.Popen([sys.executable, "-m", "vault.cli", "learn", "--background"], cwd=str(PROJECT_ROOT),
                             stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=flags)
        self.event("info", "daily learning started in the background: syncing your newest alphas and rebuilding your style "
                           "(log: logs/learn.log)")

    def apply_feedback(self) -> int:
        """Alphas you submitted from the agent that now have out-of-sample results move the confidence
        of the lessons from the session that found them."""
        rows = self.conn.execute(
            """SELECT c.alpha_id, a.os_is_sharpe_ratio, h.session_id FROM agent_candidates c
               JOIN alphas a ON a.alpha_id = c.alpha_id LEFT JOIN hypotheses h ON h.hyp_id = c.hyp_id
               WHERE a.date_submitted IS NOT NULL AND a.os_is_sharpe_ratio IS NOT NULL
               AND c.alpha_id NOT IN (SELECT alpha_id FROM feedback_applied)""").fetchall()
        good, bad = float(self.c("feedback.os_kept_good", 0.5)), float(self.c("feedback.os_kept_bad", 0.1))
        with Transaction(self.conn):
            for alpha_id, ratio, session_id in rows:
                column = "support" if ratio >= good else "contra" if ratio < bad else None
                if column and session_id is not None:
                    self.conn.execute(f"UPDATE lessons SET {column} = {column} + 1 WHERE session_id = ?", (session_id,))
                    self.conn.execute("UPDATE lessons SET confidence = (support + 1.0) / (support + contra + 2.0), "
                                      "retired = (contra >= support + 2) WHERE session_id = ?", (session_id,))
                self.conn.execute("INSERT OR IGNORE INTO feedback_applied(alpha_id, os_ratio, applied_at) VALUES (?, ?, ?)",
                                  (alpha_id, ratio, self.now_iso()))
                self.event("info", f"out-of-sample result for {alpha_id}: kept {ratio:.0%} of its in-sample Sharpe"
                                   + (f"; lessons of session {session_id} {'supported' if column == 'support' else 'contradicted'}"
                                      if column and session_id is not None else ""))
        return len(rows)

    def _load_style(self, build_if_stale: bool = False) -> None:
        """Your patterns, field records and scoring model (built from your alphas when missing or stale)."""
        if build_if_stale and self.c("style.rebuild_when_stale", True) and self._fixed_config is None and style_mod.stale(self.conn):
            self.event("info", "learning your research style from your alphas (patterns, field records, scoring model) ...")
            summary = style_mod.build(self.conn, self.c("style", {}) or {},
                                      recent_count=int(self.c("style.recent_count", 50000)))
            self.event("info", f"style learned: {summary['patterns']} patterns, {summary['fields']} field records; "
                               f"model ranks your newest alphas with AUC {summary['holdout_auc'] or 0:.2f}")
        row = self.conn.execute("SELECT updated_at FROM agent_state WHERE key = 'style_built'").fetchone()
        self._style_stamp = row[0] if row else None
        model = style_mod.StyleModel.load(self._style_model_path())
        self.style = style_mod.Style(self.conn, model) if model.ready else None
        self.lanes._fields.clear()

    def _style_model_path(self):
        configured = self.c("style.model_path")
        return Path(configured) if configured else style_mod.MODEL_PATH

    def _settings_changed(self) -> bool:
        """True when the dashboard saved settings since the last look (checked on every loop)."""
        row = self.conn.execute("SELECT updated_at FROM agent_state WHERE key = 'overrides'").fetchone()
        stamp = row[0] if row else None
        changed = stamp != self._overrides_at and self._overrides_at is not None
        self._overrides_at = stamp or ""
        return changed

    # -- research focus (regions and data categories chosen by the user) ------------------------

    def _focus_signature(self) -> str:
        return json.dumps([self.c("scope.targets", "auto"), self.c("scope.auto_top_n", 4),
                           sorted(self.c("scope.include_categories", []) or []),
                           sorted(self.c("scope.exclude_categories", []) or []),
                           sorted(str(n).upper() for n in (self.c("simulation.neutralizations", []) or [])),
                           bool(self.c("scope.underutilized_only", False)), self.overlay().signature()],
                          sort_keys=True, default=str)

    def apply_focus(self) -> None:
        """The focus changed while running: switch targets and drop queued work outside it."""
        self.targets = self._resolve_targets()
        self._focus_sig = self._focus_signature()
        self._under.clear()
        self._under_warned.clear()
        if getattr(self, "lanes", None) is not None:
            self.lanes._fields.clear()             # the field lists of the lanes were made for the old focus
        self._ensure_arms()
        self.cancel_other_neutralizations()
        include = set(self.c("scope.include_categories", []) or [])
        exclude = set(self.c("scope.exclude_categories", []) or [])
        keys = {t.key for t in self.targets}
        tested = {f"{t.combo.region}|{t.combo.delay}|{u}" for t in self.targets for u in t.tests}
        self.explorer.reset()
        scouted = keys | self.explorer.scout_keys()      # free first looks also run in sibling universes
        try:              # a market I named for a code-mode session stays, also when it is outside the focus
            keys |= {f"{r[0]}|{r[1]}|{r[2]}" for r in self.conn.execute(
                "SELECT region, delay, universe FROM code_sessions WHERE status IN ('requested', 'running', 'waiting')")}
        except sqlite3.OperationalError:
            pass
        free_all = str(self.c("explorer.free_scope", "all")) != "focus"
        category = dict(self.conn.execute("SELECT DISTINCT dataset_id, category_id FROM datasets").fetchall())

        def wide(r: sqlite3.Row) -> bool:      # a free first look is not bound to the data categories in focus
            return r["stage"] == "explore" and bool(r["free"]) and free_all

        def other_field(r: sqlite3.Row) -> bool:      # under-utilised fields only, and this one uses another
            if r["stage"] == "universe" or not self.under_only(r["region"], r["delay"], r["universe"]):
                return False
            flagged = self.under_fields(r["region"], r["delay"], r["universe"])
            names = [n for n in (r["fields"] or "").split(",") if n] if r["fields"] is not None \
                else data_fields(parse(r["expression"]).fields)
            return any(n not in SUPPORT_FIELDS and n not in flagged for n in names)

        # a test of a finished alpha in a testing universe stays whatever the data categories are now
        outside = [r["cand_id"] for r in self.conn.execute(
            "SELECT cand_id, stage, region, delay, universe, dataset_id, free, fields, expression, "
            "json_extract(settings_json, '$.neutralization') AS neut "
            "FROM agent_candidates WHERE status = 'queued' AND stage != 'robust'").fetchall()
            if other_field(r) or f"{r['region']}|{r['delay']}|{r['universe']}" not in (
                tested if r["stage"] == "universe" else scouted if r["stage"] == "explore" else keys)
            or r["neut"] not in (self.allowed_neutralizations(r["region"]) or [r["neut"]])
            or (r["stage"] != "universe" and not wide(r) and ((include and category.get(r["dataset_id"]) not in include)
                                                              or category.get(r["dataset_id"]) in exclude))
            or (wide(r) and category.get(r["dataset_id"]) in exclude)]
        now = self.now_iso()
        with Transaction(self.conn):
            for cand_id in outside:
                self.conn.execute("UPDATE agent_candidates SET status = 'cancelled' WHERE cand_id = ?", (cand_id,))
            # A session left with nothing simulated has nothing to review: close it without an LLM call.
            empty = [r[0] for r in self.conn.execute(
                """SELECT s.session_id FROM research_sessions s WHERE s.status = 'running' AND NOT EXISTS (
                       SELECT 1 FROM agent_candidates c JOIN hypotheses h USING (hyp_id)
                       WHERE h.session_id = s.session_id AND c.status IN ('queued', 'running', 'done'))""")]
            for session_id in empty:
                self.conn.execute("UPDATE research_sessions SET status = 'done', summary = 'stopped: outside the research focus', "
                                  "updated_at = ? WHERE session_id = ?", (now, session_id))
                self.conn.execute("UPDATE hypotheses SET status = 'dropped', reviewed_at = ? WHERE session_id = ? AND status = 'open'",
                                  (now, session_id))
            self.event("info", "research focus changed: targets " + (", ".join(str(t.combo) for t in self.targets) or "none")
                       + (f"; categories {', '.join(sorted(include))}" if include else "; all categories")
                       + ("; under-utilised fields only" if self.c("scope.underutilized_only", False) else "")
                       + (f"; {len(outside)} queued simulations outside the focus cancelled" if outside else ""))
        self.universe_backfill()

    # -- overfitting guard --------------------------------------------------------------------

    def g(self, key: str, default: Any) -> Any:
        return self.c(f"guard.{key}", default)

    def _years(self, alpha_id: str | None) -> float:
        row = self.conn.execute("SELECT start_date, end_date FROM alphas WHERE alpha_id = ?", (alpha_id,)).fetchone() if alpha_id else None
        try:
            return max((datetime.fromisoformat(row[1][:10]) - datetime.fromisoformat(row[0][:10])).days / 365.25, 1.0)
        except (TypeError, ValueError):
            return 10.0

    def _category_of(self, dataset_id: str | None) -> str | None:
        row = self.conn.execute("SELECT category_id FROM datasets WHERE dataset_id = ? LIMIT 1", (dataset_id,)).fetchone()
        return row[0] if row else None

    def guard_static(self, row: sqlite3.Row, supporting: int | None) -> tuple[str | None, dict[str, Any]]:
        """Checks that need no extra simulation: hidden test period, luck test, support, expected retention."""
        # Effective number of independent tries on this dataset: distinct fields and hypotheses, plus a
        # quarter of the other simulations (variants of one idea are correlated, not independent).
        raw, distinct = self.conn.execute(
            "SELECT COUNT(*), COUNT(DISTINCT field_id) + COUNT(DISTINCT hyp_id) FROM agent_candidates WHERE status = 'done' "
            "AND COALESCE(lane, '') != 'robust' AND stage != 'robust' AND region = ? AND COALESCE(dataset_id, '') = COALESCE(?, '')",
            (row["region"], row["dataset_id"])).fetchone()
        trials = max(1, int(round(distinct + 0.25 * max(raw - distinct, 0))))
        facts: dict[str, Any] = {"trials": trials, "train_sharpe": row["train_sharpe"], "test_sharpe": row["test_sharpe"]}
        problem = guard.period_problem(row["train_sharpe"], row["test_sharpe"], float(self.g("min_test_sharpe", 0.5)),
                                       float(self.g("min_test_train_ratio", 0.4)))
        if row["sharpe"] is not None:
            facts["dsr"] = round(guard.deflated_sharpe_prob(row["sharpe"], max(trials, 1), self._years(row["alpha_id"])), 3)
            if problem is None and facts["dsr"] < float(self.g("min_deflated_sharpe_prob", 0.95)):
                problem = (f"after {trials} tries on this dataset a sharpe of {row['sharpe']:.2f} is within reach of luck "
                           f"(deflated-Sharpe probability {facts['dsr']:.2f})")
        if supporting is not None:
            facts["supporting"] = supporting
            if problem is None and supporting < int(self.g("min_supporting_variants", 2)):
                problem = f"only {supporting} implementation(s) of the hypothesis show the effect"
        expected = self.retention.expect(
            sharpe=row["sharpe"], fitness=row["fitness"], turnover=row["turnover"], train=row["train_sharpe"],
            test=row["test_sharpe"], region=row["region"], categories=[self._category_of(row["dataset_id"])])
        if expected is not None:
            facts["expected_retention"], facts["negative_os_chance"] = round(expected[0], 2), round(expected[1], 2)
            if problem is None and expected[0] < float(self.g("min_expected_retention", 0.3)):
                problem = (f"alphas like this kept only {expected[0]:.0%} of their Sharpe out of sample in your own book "
                           f"(your average is {self.retention.mean:.0%})")
        return (problem if self.g("enabled", True) else None), facts

    def promote(self, row: sqlite3.Row, supporting: int | None) -> int:
        """A finalist meets the guard. Returns 1 if it goes on (to the neighbour test or to screening)."""
        problem, facts = self.guard_static(row, supporting)
        if problem:
            verdict = "overfit"
        else:
            if self.g("enabled", True):
                started = self.start_robust(row)
            else:
                started = 0
                self.start_universe_tests(row)      # guard off: still simulated in my testing universes
            verdict = "robust_test" if started else "passing"
            facts["neighbours_started"] = started
        self.conn.execute(
            "UPDATE agent_candidates SET verdict = ?, dsr = ?, exp_retention = ?, guard_json = ?, error = ? WHERE cand_id = ?",
            (verdict, facts.get("dsr"), facts.get("expected_retention"), json.dumps(facts), problem, row["cand_id"]))
        if problem:
            self.event("info", f"{row['alpha_id']} rejected by the overfitting guard: {problem}")
        return int(problem is None)

    def start_robust(self, row: sqlite3.Row) -> int:
        target = self._target_for(row) or next(
            (self._target(c) for c in combos(self.conn, [row["region"]])
             if (c.delay, c.universe) == (row["delay"], row["universe"])), None)
        if target is None:
            return 0
        started = 0
        for expression, settings, label in guard.neighbours(row["expression"], json.loads(row["settings_json"]),
                                                            int(self.g("neighbours", 3))):
            started += self.enqueue(expression, settings, stage="robust", idea_id=label, target=target,
                                    dataset_id=row["dataset_id"], parent_id=row["cand_id"], round_=row["round"],
                                    priority=90 + self.rng.random())
        if self.tests_for(row):      # my own testing universes take the place of the automatic neighbours
            started += self.start_universe_tests(row)
        elif self.g("universe_checks", True) and row["stage"] != "universe":
            # the same alpha in the next smaller and the next wider universe
            settings = json.loads(row["settings_json"])
            available = {c.universe for c in combos(self.conn, [row["region"]]) if c.delay == row["delay"]}
            for kind, universe in guard.universe_neighbours(row["universe"], available):
                started += self.enqueue(row["expression"], {**settings, "universe": universe}, stage="robust",
                                        idea_id=f"{kind} {universe}", target=target, dataset_id=row["dataset_id"],
                                        parent_id=row["cand_id"], round_=row["round"], priority=90 + self.rng.random())
        return started

    # -- testing universes (chosen next to the primary universe on the dashboard) ----------------

    def tests_for(self, row: sqlite3.Row) -> tuple[str, ...]:
        """My testing universes for the target this alpha was found in. None for a test itself or a neighbour."""
        if row["stage"] in ("robust", "universe"):
            return ()
        target = self._target_for(row)
        return target.tests if target else ()

    def test_target(self, region: str, delay: int, universe: str) -> Target | None:
        key = (region, delay, universe)
        if key not in self._test_targets:
            combo = next((c for c in combos(self.conn, [region]) if (c.delay, c.universe) == (delay, universe)), None)
            self._test_targets[key] = self._target(combo) if combo else None
        return self._test_targets[key]

    def start_universe_tests(self, row: sqlite3.Row) -> int:
        """The same expression with the same settings in each testing universe: a validator of the result in the
        primary universe (the guard reads it), and an alpha of its own when it passes there."""
        started = 0
        settings = json.loads(row["settings_json"])
        for universe in self.tests_for(row):
            target = self.test_target(row["region"], row["delay"], universe)
            if target is None:
                continue
            mine = {**settings, "universe": universe}
            revived = self.conn.execute(      # cancelled earlier (the universe was unticked, then ticked again)
                "UPDATE agent_candidates SET status = 'queued', error = NULL WHERE sig = ? AND status = 'cancelled' "
                "AND stage = 'universe'", (signature(row["expression"], mine),)).rowcount
            started += revived or self.enqueue(
                row["expression"], mine, stage="universe", idea_id=f"test of {row['alpha_id'] or row['cand_id']}",
                target=target, field_id=row["field_id"], dataset_id=row["dataset_id"], parent_id=row["cand_id"],
                round_=row["round"], priority=85 + self.rng.random())
        return started

    def universe_backfill(self) -> int:
        """Good alphas found before I ticked a testing universe: test them there too, best first."""
        cap, started, parents = int(self.c("scope.universe_backfill", 200)), 0, 0
        with Transaction(self.conn):
            for target in self.targets:
                co = target.combo
                if not target.tests:
                    continue
                rows = self.conn.execute(
                    "SELECT * FROM agent_candidates WHERE region = ? AND delay = ? AND universe = ? AND status = 'done' "
                    "AND verdict IN ('ready', 'unverified', 'checking', 'passing') AND stage NOT IN ('robust', 'universe') "
                    "ORDER BY (verdict = 'ready') DESC, score DESC", (co.region, co.delay, co.universe)).fetchall()
                for row in rows:
                    if started >= cap:
                        break
                    have = {r[0] for r in self.conn.execute(
                        "SELECT universe FROM agent_candidates WHERE parent_id = ? AND stage = 'universe' "
                        "AND status != 'cancelled'", (row["cand_id"],))}
                    if set(target.tests) <= have:
                        continue
                    new = self.start_universe_tests(row)
                    started, parents = started + new, parents + bool(new)
        if started:
            self.event("info", f"testing universes: {started} simulation(s) queued for {parents} good alpha(s) you already have")
        return started

    def _alpha_as_row(self, alpha_id: str) -> dict[str, Any] | None:
        """One of my REGULAR alphas that the agent did not simulate (made by hand), in the shape of a candidate."""
        columns = ", ".join(HISTORY_COLUMNS.values())
        row = self.conn.execute(
            f"SELECT regular_code, instrument_type, region, delay, universe, {columns} FROM alphas WHERE alpha_id = ? "
            # a child of a Region Agnostic alpha is a regular alpha of its region (Learn page "Region Agnostic Alpha")
            f"AND type IN ('REGULAR', 'RA_CHILD') AND regular_code IS NOT NULL", (alpha_id,)).fetchone()
        if row is None:
            return None
        out: dict[str, Any] = {"region": row["region"], "delay": row["delay"], "universe": row["universe"], "stage": "manual",
                               "cand_id": None, "alpha_id": alpha_id, "expression": row["regular_code"], "field_id": None,
                               "dataset_id": None, "round": 0}
        target = self._target_for(out)       # type: ignore[arg-type]
        settings = dict(target.settings) if target else {}
        for key, column in HISTORY_COLUMNS.items():       # its own settings, as the platform stored them
            if row[column] is not None:
                settings[key] = row[column]
        settings.update({"instrumentType": row["instrument_type"], "region": row["region"], "universe": row["universe"],
                         "delay": row["delay"]})
        out["settings_json"] = json.dumps(settings)
        return out

    def universe_requests(self) -> int:
        """Alpha ids typed on the dashboard ("test these in the ticked universes"): any REGULAR alpha of mine, made
        by hand or by the agent, that sits in the primary universe of a target with testing universes."""
        row = self.conn.execute("SELECT value FROM agent_state WHERE key = 'universe_requests'").fetchone()
        try:
            wanted = [str(a) for a in json.loads(row[0])] if row and row[0] else []
        except ValueError:
            wanted = []
        if not wanted:
            return 0
        started = 0
        with Transaction(self.conn):
            self.conn.execute("DELETE FROM agent_state WHERE key = 'universe_requests'")
            for alpha_id in wanted:
                cand = self.conn.execute("SELECT * FROM agent_candidates WHERE alpha_id = ? AND stage NOT IN ('robust', 'universe')",
                                         (alpha_id,)).fetchone()
                source = cand if cand is not None else self._alpha_as_row(alpha_id)
                if source is None:
                    self.event("warning", f"universe test: {alpha_id} is not a REGULAR alpha in the vault (sync alphas, then ask again)")
                    continue
                if not self.tests_for(source):       # type: ignore[arg-type]
                    self.event("warning", f"universe test: {alpha_id} is in {source['region']} {source['universe']}; choose that as a "
                                          "primary universe and tick testing universes for it first")
                    continue
                new = self.start_universe_tests(source)       # type: ignore[arg-type]
                started += new
                self.event("info", f"universe test: {alpha_id} queued in {new} testing universe(s)" if new else
                           f"universe test: nothing new for {alpha_id} (already simulated there, or the agent cannot read its expression)")
        return started

    def _family(self, row: sqlite3.Row) -> set[str]:
        """Alpha ids of the same alpha in my other universes: its tests, or its original and the other tests."""
        root = row["parent_id"] if row["stage"] == "universe" else row["cand_id"]
        return {r[0] for r in self.conn.execute(
            "SELECT alpha_id FROM agent_candidates WHERE alpha_id IS NOT NULL AND (cand_id = ? OR (parent_id = ? "
            "AND stage = 'universe'))", (root, root))}

    def guard_step(self) -> None:
        """Finalists whose neighbour simulations are all in: do they sit on a plateau or on a peak?"""
        for row in self.conn.execute("SELECT * FROM agent_candidates WHERE verdict = 'robust_test'").fetchall():
            kids = self.conn.execute("SELECT cand_id, status, sharpe, idea_id, stage, universe FROM agent_candidates "
                                     "WHERE parent_id = ? AND stage IN ('robust', 'universe')", (row["cand_id"],)).fetchall()
            if any(k["status"] in ("queued", "running") for k in kids):
                continue
            finished = [k for k in kids if k["status"] == "done" and k["sharpe"] is not None]
            tests = [k for k in finished if k["stage"] == "universe"]      # my testing universes
            other = [k for k in finished if k["stage"] == "robust"
                     and (k["idea_id"] or "").startswith(("sub-universe ", "super-universe "))]
            done = [k for k in finished if k not in other and k not in tests]
            problem = guard.plateau_problem(row["sharpe"] or 0.0, [k["sharpe"] for k in done], float(self.g("neighbour_keep", 0.7)))
            universes = [(*k["idea_id"].split(" ", 1), k["sharpe"]) for k in other]
            universes += [(guard.universe_kind(row["universe"], k["universe"]), k["universe"], k["sharpe"]) for k in tests]
            if self.g("universe_checks", True):
                problem = problem or guard.universe_problem(row["sharpe"] or 0.0, row["universe"], universes,
                                                            float(self.g("sub_universe_factor", 0.75)),
                                                            float(self.g("super_universe_keep", 0.5)),
                                                            float(self.g("test_universe_keep", 0.5)))
            facts = json.loads(row["guard_json"] or "{}")
            facts["neighbours"] = [{"change": k["idea_id"], "sharpe": k["sharpe"]} for k in done]
            if universes:
                facts["universes"] = [{"kind": kind, "universe": name, "sharpe": sharpe} for kind, name, sharpe in universes]
            with Transaction(self.conn):
                self.conn.execute("UPDATE agent_candidates SET verdict = ?, guard_json = ?, error = ? WHERE cand_id = ?",
                                  ("fragile" if problem else "passing", json.dumps(facts), problem, row["cand_id"]))
                if problem:
                    self.event("info", f"{row['alpha_id']} rejected by the overfitting guard: {problem}")
                else:
                    self.event("info", f"{row['alpha_id']} survived {len(done)} parameter changes"
                                       + (f" and {len(universes)} other universe(s)" if universes else "")
                                       + "; on to correlation screening")

    def _rescreen(self) -> None:
        """Alphas listed before the guard existed get the checks that need no simulation."""
        rows = self.conn.execute("SELECT * FROM agent_candidates WHERE verdict IN ('ready', 'unverified', 'checking', 'passing') "
                                 "AND guard_json IS NULL").fetchall()
        with Transaction(self.conn):
            for row in rows:
                problem, verdict = None, row["verdict"]
                for name in parse(row["expression"]).fields:
                    info = self.conn.execute(
                        "SELECT description FROM datafields WHERE field_id = ? AND region = ? AND delay = ? AND universe = ?",
                        (name, row["region"], row["delay"], row["universe"])).fetchone()
                    reason = exclusion_reason(name, info[0]) if info else None
                    if reason and reason != "no description":
                        problem, verdict = f"built on {name}, which is not a signal ({reason})", "vetoed"
                        break
                facts: dict[str, Any] = {"rescreened": True}
                if problem is None:
                    problem, facts = self.guard_static(row, None)
                    facts["rescreened"] = True
                    verdict = "overfit" if problem else row["verdict"]
                self.conn.execute("UPDATE agent_candidates SET verdict = ?, guard_json = ?, dsr = ?, exp_retention = ?, "
                                  "error = COALESCE(?, error) WHERE cand_id = ?",
                                  (verdict, json.dumps(facts), facts.get("dsr"), facts.get("expected_retention"), problem,
                                   row["cand_id"]))
                if problem:
                    self.event("warning", f"{row['alpha_id']} removed from the {row['verdict']} list: {problem}")

    # -- candidates --------------------------------------------------------------------------

    def enqueue(self, expression: str, settings: dict[str, Any], *, stage: str, idea_id: str | None,
                target: Target, arm: str | None = None, field_id: str | None = None, dataset_id: str | None = None,
                parent_id: int | None = None, round_: int = 0, priority: float = 0.0,
                hyp_id: int | None = None, pattern: str | None = None, predicted: float | None = None,
                why: str | None = None, theme: str | None = None, must_be_free: bool = False,
                check: bool = False) -> bool:
        """Queue one candidate if every gate lets it through. `last_refusal` says why not.
        `check` = a test simulation of the robustness lab: it runs before everything else (lane "check")
        and may be as long as the alpha it tests."""
        self.last_refusal = None
        expression = " ".join(expression.split())
        parsed = parse(expression)
        if parsed.errors or set(parsed.operators) - self.known_ops:
            self.last_refusal = "syntax or unknown operator"
            return False
        if stage not in ("robust", "universe"):      # a neighbour or a universe test keeps the finalist's settings
            settings = self.with_allowed_neutralization(settings, target.combo.region)
            profile = self.playbook(target.combo.region, target.combo.delay)
            if profile:
                expression, settings, refused = self.apply_playbook(profile, expression, settings, stage, dataset_id)
                if refused:
                    self.diversity.note_refused(refused)
                    self.last_refusal = refused
                    return False
                parsed = parse(expression)
        if not check and sum(parsed.operators.values()) > int(self.c("search.max_operators", 14)):
            self.last_refusal = "too many operators"
            return False
        co = target.combo
        names = set(parsed.fields)
        if stage not in ("robust", "universe") and not check and self.under_only(co.region, co.delay, co.universe):
            flagged = self.under_fields(co.region, co.delay, co.universe)
            other = sorted(n for n in names if n not in SUPPORT_FIELDS and n not in flagged)
            if other:      # BRAIN's own rule for such an alpha: only under-utilised fields and the PV1 support fields
                self.last_refusal = f"focus: {other[0]} is not an under-utilised field"
                return False
        problem = self.platform.signatures.error(expression, set(target.groups) | SUPPORT_FIELDS)
        if problem:           # the platform would reject it ("Invalid number of inputs", wrong group input)
            self.last_refusal = f"signature: {problem}"
            return False
        problem = self.analyst.problem(expression, names, set(parsed.operators), region=co.region, delay=co.delay,
                                       universe=co.universe, groups=set(target.groups), stage=stage)
        if problem:           # it would fail for certain, or it matches what failed again and again here
            self.analyst.note_prevented(problem)
            self.last_refusal = f"analyst: {problem}"
            return False
        sig = signature(expression, settings)
        if sig in self.known_sigs:
            self.last_refusal = "already simulated"
            return False
        if self.memory.seen_weak(expression, settings, stage, round_):
            self.last_refusal = "memory: the same idea showed nothing with another window"
            return False
        lane = {"robust": "robust", "hypothesis": "research", "style": "style", "expand": "expand", "nugget": "nugget",
                "fix": "fix", "port": "port", "universe": "universe", "explore": "explore",
                "flip": "flip"}.get(stage, "template")
        if check:
            lane = "check"
        core_sig = signature(expression_core(expression), settings)
        if self.c("diversity.enabled", True):
            refused = ("wrapper duplicate" if stage not in ("robust", "universe") and core_sig in self.known_cores else
                       self.diversity.reason(expression, names, stage=stage, field_id=field_id,
                                             dataset_id=dataset_id, region=co.region, delay=co.delay, universe=co.universe))
            if refused:
                self.diversity.note_refused(refused)
                self.last_refusal = f"diversity: {refused}"
                return False
        free = int(self.platform.is_free(names, co.region, co.delay, co.universe)
                   and not self.quota.suspended((co.region, co.delay, co.universe)))
        if must_be_free and not free:
            self.last_refusal = "not free"       # a free first look that would count after all
            return False
        used = data_fields(names)
        description = None
        try:
            if stage in ("robust", "universe") and parent_id is not None:
                prow = self.conn.execute("SELECT description FROM agent_candidates WHERE cand_id = ?", (parent_id,)).fetchone()
                description = prow[0] if prow else None
            if description is None:
                description = self.describer.build(expression, region=co.region, delay=co.delay, universe=co.universe,
                                                   stage=stage, hyp_id=hyp_id, why=why, pattern=pattern, theme=theme)
        except Exception:          # a description problem must never stop the agent
            logger.exception("description failed for %s", expression[:80])
        if predicted is None and self.style is not None:
            try:
                predicted = self.style.predict(expression, settings)[0]
            except Exception:          # a scoring problem must never stop the agent
                predicted = None
        try:
            self.conn.execute(
                """INSERT INTO agent_candidates(sig, stage, status, idea_id, arm, parent_id, round, priority,
                       expression, settings_json, region, delay, universe, field_id, dataset_id, created_at, hyp_id,
                       lane, pattern, predicted, free, description, fields)
                   VALUES (?, ?, 'queued', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (sig, stage, idea_id, arm, parent_id, round_, priority, expression, json.dumps(settings),
                 target.combo.region, target.combo.delay, target.combo.universe, field_id, dataset_id, self.now_iso(),
                 hyp_id, lane, pattern, predicted, free, description, ",".join(used)))
        except sqlite3.IntegrityError:
            self.last_refusal = "already simulated"
            return False
        self.known_sigs.add(sig)
        self.known_cores.add(core_sig)
        self.diversity.note_queued(expression, names, dataset_id, stage=stage, region=co.region, delay=co.delay, universe=co.universe)
        self.explorer.ledger.note_queued(co.region, co.delay, used, field_id, dataset_id)
        return True

    def allowed_neutralizations(self, region: str) -> list[str]:
        """`simulation.neutralizations` (my choice on the dashboard) that the region accepts; empty = no restriction."""
        wanted = [str(n).upper() for n in (self.c("simulation.neutralizations", []) or [])]
        if not wanted:
            return []
        if region not in self._neut_valid:
            self._neut_valid[region] = {r[0] for r in self.conn.execute(
                "SELECT value FROM settings_options WHERE option = 'neutralization' AND region = ?", (region,))}
        valid = self._neut_valid[region]
        return [n for n in wanted if not valid or n in valid]

    def neutralization_ok(self, region: str, settings_json: str | None) -> bool:
        allowed = self.allowed_neutralizations(region)
        if not allowed:
            return True
        try:
            return str(json.loads(settings_json or "{}").get("neutralization") or "").upper() in allowed
        except ValueError:
            return False

    def cancel_other_neutralizations(self) -> int:
        """Queued simulations whose neutralization I did not select are cancelled: at start and whenever the
        choice changes. Nothing with another neutralization is ever sent (see fill_slots)."""
        rows = [r["cand_id"] for r in self.conn.execute(
            "SELECT cand_id, region, settings_json FROM agent_candidates WHERE status = 'queued' "
            "AND COALESCE(lane, '') != 'check'").fetchall()      # a robustness test keeps the settings of its alpha
            if not self.neutralization_ok(r["region"], r["settings_json"])]
        if rows:
            with Transaction(self.conn):
                for cand_id in rows:
                    self.conn.execute("UPDATE agent_candidates SET status = 'cancelled', error = 'neutralization not selected' "
                                      "WHERE cand_id = ?", (cand_id,))
                self.event("info", f"{len(rows)} queued simulations cancelled: their neutralization is not one you selected")
        return len(rows)

    def with_allowed_neutralization(self, settings: dict[str, Any], region: str) -> dict[str, Any]:
        """Settings whose neutralization is one I selected: kept if it already is, else the selected one that
        was used least in this run, so all of them get their turn."""
        allowed = self.allowed_neutralizations(region)
        current = str(settings.get("neutralization") or "").upper()
        if allowed and current not in allowed:
            least = min(self._neut_use[(region, n)] for n in allowed)
            current = self.rng.choice([n for n in allowed if self._neut_use[(region, n)] == least])
            settings = {**settings, "neutralization": current}
        self._neut_use[(region, current)] += 1
        return settings

    def _atom(self, field_id: str, field_type: str | None) -> str:
        atoms = self.c("atoms", {}) or {}
        template = atoms.get(field_type or "MATRIX") or atoms.get("MATRIX") or "{f}"
        return template.replace("{f}", field_id)

    def _idea_draw(self) -> dict[str, float]:
        """Thompson draw per idea from its own track record (how often its results had signal)."""
        if self._idea_stats is None or self.clock() - self._idea_stats_at > 120:
            self._idea_stats = {r[0]: (r[1], r[2]) for r in self.conn.execute(
                "SELECT idea_id, COUNT(*), SUM(verdict IN ('signal', 'promising', 'passing', 'correlated', "
                "'checking', 'check_failed', 'unverified', 'ready')) FROM agent_candidates WHERE status = 'done' "
                "AND idea_id IS NOT NULL GROUP BY 1")}
            self._idea_stats_at = self.clock()
        stats = self._idea_stats
        draws = {}
        for idea in self.ideas:
            pulls, wins = stats.get(idea.id, (0, 0))
            wins = wins or 0
            draws[idea.id] = self.rng.betavariate(1 + wins, 1 + max(pulls - wins, 0)) * idea.weight
        return draws

    # -- planning: probes --------------------------------------------------------------------

    def choose_arm(self) -> str | None:
        best, best_draw = None, -1.0
        for arm, pulls, wins in self.conn.execute("SELECT arm, pulls, wins FROM agent_arms WHERE exhausted = 0"):
            weight = self.arm_weight.get(arm)
            if weight is None:
                continue
            draw = self.rng.betavariate(1 + wins, 1 + max(pulls - wins, 0)) * weight
            if draw > best_draw:
                best, best_draw = arm, draw
        return best

    def pull_arm(self, arm: str) -> int:
        """Queue probes for the next unprobed fields of one dataset. Returns candidates queued."""
        target = self.arm_target[arm]
        co = target.combo
        dataset_id = arm.rsplit("|", 1)[1]
        types = list(self.c("scope.field_types", ["MATRIX", "VECTOR"]))
        marks = ", ".join("?" for _ in types)
        skip_used = ("AND NOT EXISTS (SELECT 1 FROM alpha_datafields af JOIN alphas a USING (alpha_id) "
                     "WHERE af.field_id = f.field_id AND af.region = f.region AND af.part = 'regular' "
                     "AND a.date_submitted IS NOT NULL)") if self.c("scope.skip_fields_i_used", True) else ""
        rows = self.conn.execute(
            f"""SELECT f.field_id, f.type, f.category_id FROM datafields f
                WHERE f.region = ? AND f.delay = ? AND f.universe = ? AND f.dataset_id = ? AND f.type IN ({marks})
                  AND COALESCE(f.coverage, 0) >= ? {skip_used}{self.under_sql(co, "f.")}
                  AND NOT EXISTS (SELECT 1 FROM agent_candidates c WHERE c.field_id = f.field_id
                                  AND c.region = f.region AND c.delay = f.delay AND c.stage = 'probe')
                ORDER BY f.coverage DESC, f.field_id LIMIT ?""",
            (co.region, co.delay, co.universe, dataset_id, *types, float(self.c("scope.min_field_coverage", 0.5)),
             int(self.c("search.fields_per_pull", 5)))).fetchall()
        queued = 0
        probes = [i for i in self.ideas if i.kind == "probe"]
        with Transaction(self.conn):
            if not rows:
                self.conn.execute("UPDATE agent_arms SET exhausted = 1, updated_at = ? WHERE arm = ?", (self.now_iso(), arm))
                return 0
            for i, (field_id, field_type, category) in enumerate(rows):
                atom = self._atom(field_id, field_type)
                other = rows[(i + 1) % len(rows)]
                y_atom = self._atom(other[0], other[1])
                for idea in probes:
                    if not idea.matches_field(field_type, category, dataset_id) or (idea.needs_pair and len(rows) < 2):
                        continue
                    for params in idea.param_sets(target.groups):
                        expr = idea.render(x=atom, y=y_atom, f=field_id, **params)
                        queued += self.enqueue(expr, target.settings, stage="probe", idea_id=idea.id, target=target,
                                               arm=arm, field_id=field_id, dataset_id=dataset_id,
                                               priority=10 + self.rng.random())
        return queued

    def generate_probes(self, low_water: int) -> None:
        for _ in range(40):
            queued = self.conn.execute(
                "SELECT COUNT(*) FROM agent_candidates WHERE status = 'queued' AND stage = 'probe'").fetchone()[0]
            if queued >= low_water:
                return
            arm = self.choose_arm()
            if arm is None:
                return
            self.pull_arm(arm)

    # -- planning: follow-ups ----------------------------------------------------------------

    def _target_for(self, row: sqlite3.Row) -> Target | None:
        for target in self.targets:
            co = target.combo
            if (co.region, co.delay, co.universe) == (row["region"], row["delay"], row["universe"]):
                return target
        return None

    def expand_field(self, row: sqlite3.Row, score: float) -> int:
        target = self._target_for(row)
        if target is None or not row["field_id"]:
            return 0
        exists = self.conn.execute(
            "SELECT 1 FROM agent_candidates WHERE field_id = ? AND region = ? AND delay = ? AND stage = 'expand' LIMIT 1",
            (row["field_id"], row["region"], row["delay"])).fetchone()
        if exists:
            return 0
        info = self.conn.execute(
            "SELECT type, category_id FROM datafields WHERE field_id = ? AND region = ? AND delay = ? AND universe = ?",
            (row["field_id"], row["region"], row["delay"], row["universe"])).fetchone()
        field_type, category = (info[0], info[1]) if info else ("MATRIX", None)
        other = self.conn.execute(
            "SELECT field_id, type FROM datafields WHERE dataset_id = ? AND region = ? AND delay = ? AND universe = ? "
            "AND field_id != ? AND type = ? ORDER BY coverage DESC, field_id LIMIT 1",
            (row["dataset_id"], row["region"], row["delay"], row["universe"], row["field_id"], field_type)).fetchone()
        atom = self._atom(row["field_id"], field_type)
        y_atom = self._atom(other[0], other[1]) if other else None
        draws = self._idea_draw()
        options = []
        for idea in self.ideas:
            if idea.kind != "expand" or not idea.matches_field(field_type, category, row["dataset_id"]):
                continue
            if idea.needs_pair and y_atom is None:
                continue
            for params in idea.param_sets(target.groups):
                options.append((draws[idea.id] + self.rng.random() * 0.05, idea, params))
        options.sort(key=lambda o: -o[0])
        queued = 0
        cap = int(self.c("search.expand_max_per_field", 14))
        for _, idea, params in options:
            if queued >= cap:
                break
            expr = idea.render(x=atom, y=y_atom or atom, f=row["field_id"], **params)
            queued += self.enqueue(expr, target.settings, stage="expand", idea_id=idea.id, target=target,
                                   arm=row["arm"], field_id=row["field_id"], dataset_id=row["dataset_id"],
                                   parent_id=row["cand_id"], priority=50 + 10 * abs(score))
        return queued

    def _lineage_ideas(self, row: sqlite3.Row) -> set[str]:
        seen, current = set(), row
        for _ in range(8):
            if current is None:
                break
            if current["idea_id"]:
                seen.add(current["idea_id"])
            if not current["parent_id"]:
                break
            current = self.conn.execute("SELECT idea_id, parent_id FROM agent_candidates WHERE cand_id = ?",
                                        (current["parent_id"],)).fetchone()
        return seen

    def refine(self, row: sqlite3.Row, ev: Evaluation) -> int:
        target = self._target_for(row)
        if target is None or ev.score is None:
            return 0
        settings = json.loads(row["settings_json"])
        base = row["expression"] if ev.score >= 0 else f"-({row['expression']})"
        priority = 100 + 10 * abs(ev.score)
        next_round = row["round"] + 1
        queued = 0
        if ev.score < 0:  # the plain flipped alpha is the first thing to try
            queued += self.enqueue(base, settings, stage="refine", idea_id="flip", target=target, arm=row["arm"],
                                   field_id=row["field_id"], dataset_id=row["dataset_id"], parent_id=row["cand_id"],
                                   round_=next_round, priority=priority + 5)
        used = self._lineage_ideas(row)
        draws = self._idea_draw()
        fails = set(ev.fails) | ({"LOW_SHARPE", "LOW_FITNESS"} if ev.score < 0 else set())
        ranked = sorted((i for i in self.ideas if i.kind == "refine" and i.id not in used),
                        key=lambda i: (-len(fails & set(i.fixes)), -draws[i.id]))
        cap = int(self.c("search.max_variants_per_parent", 10))
        for idea in ranked:
            options = [(params, override) for params in idea.param_sets(target.groups)
                       for override in idea.setting_sets()]
            self.rng.shuffle(options)
            taken = 0
            for params, override in options:
                if queued >= cap or taken >= 2:
                    break
                key = next(iter(override), None)
                if key and (override[key] == settings.get(key) or (
                        key == "neutralization" and target.neutralizations
                        and override[key] not in target.neutralizations)):
                    continue
                expr = idea.render(expr=base, **params)
                ok = self.enqueue(expr, {**settings, **override}, stage="refine", idea_id=idea.id, target=target,
                                  arm=row["arm"], field_id=row["field_id"], dataset_id=row["dataset_id"],
                                  parent_id=row["cand_id"], round_=next_round, priority=priority)
                queued += ok
                taken += ok
            if queued >= cap:
                break
        return queued

    # -- results -----------------------------------------------------------------------------

    def on_result(self, result: SimResult) -> None:
        row = self.conn.execute("SELECT * FROM agent_candidates WHERE cand_id = ?", (result.cand_id,)).fetchone()
        if row is None:
            return
        now = self.now_iso()
        key = (row["region"], row["delay"], row["universe"])
        used = [n for n in (row["fields"] or "").split(",") if n] if row["fields"] is not None \
            else data_fields(parse(row["expression"]).fields)
        with Transaction(self.conn):
            if result.alpha is None:
                if self._retry(row, result):
                    return
                self.conn.execute("UPDATE agent_candidates SET status = 'failed', error = ?, error_detail = ?, error_class = ?, "
                                  "finished_at = ? WHERE cand_id = ?",
                                  ((result.error or "unknown error")[:500], result.detail, classify(result.error), now, row["cand_id"]))
                for op, attr in self.platform.signatures.learn_required(result.error, row["expression"]):
                    self.event("info", f"learned from the platform: {op} needs '{attr}' given by name; expressions without it "
                                       "are not queued any more")
                if row["arm"]:
                    self.conn.execute("UPDATE agent_arms SET pulls = pulls + 1 WHERE arm = ?", (row["arm"],))
                self.quota.note_result(bool(row["free"]), False, key)
                self.explorer.ledger.note_result(row["region"], row["delay"], used, False, None, bool(row["free"]))
                return
            ra = None
            children = result.alpha.pop("_ra_children", None)
            if children is not None:
                # Region Agnostic: the parent and every child go into the vault; the candidate is judged on the
                # SECOND best region, because the platform takes the alpha only when two regions pass.
                store_alphas(self.conn, [result.alpha, *children], "agent", now)
                picked, ra = ra_pick(result.alpha, children, self.limits.get(row["delay"], (None, None)))
                for _ in range(max(len(children) - 1, 0)):
                    self.quota.note_result(bool(row["free"]), True, key)
                if picked is None:
                    self.conn.execute("UPDATE agent_candidates SET status = 'failed', error = ?, error_class = ?, finished_at = ? "
                                      "WHERE cand_id = ?", ("the region-agnostic simulation returned no regional alpha",
                                                           classify("no result"), now, row["cand_id"]))
                    self.quota.note_result(bool(row["free"]), False, key)
                    return
                result.alpha = picked
            ev = evaluate(result.alpha, self.limits.get(row["delay"], (None, None)))
            if ra is not None and ra["passing"] < 2:
                ev.passing = False           # fewer than two regions pass: not submittable as a Region Agnostic alpha
            self.quota.note_result(bool(row["free"]), True, key)
            if row["stage"] not in ("robust", "universe"):      # a neighbour or a universe test says nothing new about the field
                self.explorer.ledger.note_result(row["region"], row["delay"], used, True, ev.score, bool(row["free"]))
                self.memory.note(row["expression"], json.loads(row["settings_json"]), ev.score, row["stage"])
            store_alphas(self.conn, [result.alpha], "agent", now)
            if self.c("properties.enabled", True):
                self.conn.execute("UPDATE agent_candidates SET props_status = 'pending' WHERE cand_id = ? "
                                  "AND props_status IS NULL", (row["cand_id"],))
            split = [(result.alpha.get(part) or {}).get("sharpe") for part in ("train", "test")]
            self.conn.execute("UPDATE agent_candidates SET train_sharpe = ?, test_sharpe = ? WHERE cand_id = ?",
                              (split[0], split[1], row["cand_id"]))
            if row["stage"] == "robust":      # a neighbour of a finalist: only its sharpe matters, it is never an alpha
                self.conn.execute(
                    "UPDATE agent_candidates SET status = 'done', verdict = 'neighbour', alpha_id = ?, sharpe = ?, fitness = ?, "
                    "turnover = ?, score = ?, finished_at = ? WHERE cand_id = ?",
                    (result.alpha.get("id"), ev.sharpe, ev.fitness, ev.turnover, ev.score, now, row["cand_id"]))
                return
            magnitude = abs(ev.score) if ev.score is not None else 0.0
            expand_min = float(self.c("search.expand_min_score", 0.45))
            refine_min = float(self.c("search.refine_min_score", 0.7))
            # Good enough to go on: no FAIL check AND at or above your own bar (finalize.min_score;
            # 1.0 = the sharpe and fitness limits the platform reports). BRAIN only says WARNING for
            # weaker alphas on some accounts, so "no FAIL" alone lets weak ones through.
            research = row["hyp_id"] is not None and row["stage"] == "hypothesis"
            laned = row["stage"] in LANED_STAGES
            good = ev.passing and (ev.score or 0.0) >= float(self.c("finalize.min_score", 1.0))
            profile = self.playbook(row["region"], row["delay"])
            facts = regions.gate_facts(profile, result.alpha, self.rules, row["expression"]) if profile else None
            if facts is not None:   # the region's bar: nothing blocks beyond the checks its playbook relaxes
                good = good or facts["power_pool"]
            verdict = (("candidate" if research or laned else "passing") if good else "promising" if magnitude >= refine_min
                       else "signal" if magnitude >= expand_min else "weak")
            if good and row["stage"] == "explore" and not self.is_my_universe(row):
                verdict = "scouted"     # a free look in a universe I did not choose: a lead, confirmed in mine, not a finalist
            # High turnover for a low margin: little value per dollar traded. Not a finalist; calmer variants are tried.
            thin = bool(good and verdict != "scouted" and row["stage"] != "universe" and self.quality.blocks(ev.turnover, ev.margin))
            if thin:
                verdict = "thin"
                self.quality.thin_seen += 1
            self.conn.execute(
                """UPDATE agent_candidates SET status = 'done', verdict = ?, alpha_id = ?, sharpe = ?, fitness = ?,
                       turnover = ?, returns = ?, drawdown = ?, margin = ?, score = ?, fails = ?, warnings = ?,
                       finished_at = ? WHERE cand_id = ?""",
                (verdict, result.alpha.get("id"), ev.sharpe, ev.fitness, ev.turnover, ev.returns, ev.drawdown,
                 ev.margin, ev.score, ",".join(ev.fails), ",".join(ev.warnings), now, row["cand_id"]))
            if ra is not None:
                self.conn.execute("UPDATE agent_candidates SET region_json = ? WHERE cand_id = ?", (json.dumps({"ra": ra}), row["cand_id"]))
            if facts is not None:
                self.conn.execute("UPDATE agent_candidates SET region_json = ? WHERE cand_id = ?", (json.dumps(facts), row["cand_id"]))
                if not good and row["stage"] != "universe":
                    self.repair(row, profile, facts, ev.sharpe)
            if row["stage"] == "explore":      # a signal on a first look: its other forms, its family, my own universe
                self.explorer.follow_up(row, ev.score)
            if thin:
                self.extra(self.calm, row)
            if research or laned:
                self.extra(self.flip, row, ev.sharpe)      # strongly negative: the same signal with the sign turned
                return  # judged together (reviewer, or per field in lanes.finalize); no automatic variants
            if row["arm"]:
                self.conn.execute("UPDATE agent_arms SET pulls = pulls + 1, wins = wins + ?, updated_at = ? WHERE arm = ?",
                                  (int(magnitude >= expand_min), now, row["arm"]))
            if good and not thin:
                fresh = self.conn.execute("SELECT * FROM agent_candidates WHERE cand_id = ?", (row["cand_id"],)).fetchone()
                self.promote(fresh, None)     # template mode: the guard applies here too
                self.event("info", f"passing all in-sample checks: {result.alpha.get('id')} "
                                   f"sharpe {ev.sharpe} fitness {ev.fitness} ({row['region']}) {row['expression'][:90]}")
                return
            if row["stage"] == "universe":
                return      # a finished alpha tested in another universe: reported, no variants of it
            if row["stage"] == "probe" and magnitude >= expand_min:
                self.expand_field(row, ev.score or 0.0)
            if magnitude >= refine_min and row["round"] < int(self.c("search.max_refine_rounds", 2)):
                improved = True
                if row["stage"] == "refine" and row["parent_id"]:
                    parent = self.conn.execute("SELECT score FROM agent_candidates WHERE cand_id = ?",
                                               (row["parent_id"],)).fetchone()
                    improved = parent is None or parent[0] is None or magnitude > abs(parent[0]) + 0.02
                if improved:
                    self.refine(row, ev)

    # -- the sign of a strongly negative result, and calmer variants of a thin one ---------------------

    def extra(self, work: Any, *args: Any) -> Any:
        """Run one of the extras (AI team, sign flips, calmer variants). A bug in an extra is logged and costs
        that extra; it never stops the agent and never loses the result being handled."""
        try:
            return work(*args)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception:
            name = getattr(work, "__qualname__", str(work))
            logger.exception("extra step failed: %s", name)
            self.extra_errors[name] += 1
            if self.extra_errors[name] in (1, 10, 100):
                self.event("warning", f"{name} failed ({self.extra_errors[name]} time(s) in this run; details in logs/). "
                                      "The agent goes on without it.")
            return None

    @staticmethod
    def turned(expression: str) -> str:
        """The expression with the opposite sign."""
        e = " ".join(expression.split())
        if e.startswith("-(") and _balanced_wrap(e[1:]):
            return e[2:-1]
        return f"-({e})"

    def flip(self, row: sqlite3.Row, sharpe: float | None, backlog: bool = False) -> bool:
        """A result with Sharpe at or below -`search.flip_min_sharpe` is the same signal with the wrong sign: its
        sign-turned form is queued once, in its own lane ("flip"), and judged with the other alphas of its field."""
        floor = float(self.c("search.flip_min_sharpe", 1.0))
        if floor <= 0 or not isinstance(sharpe, (int, float)) or sharpe > -floor:
            return False
        if row["stage"] in ("robust", "universe", "flip") or (row["idea_id"] or "") in ("flip", "explore:flip"):
            return False
        target = self._target_for(row)
        if target is None:
            return False
        used = [n for n in (row["fields"] or "").split(",") if n] if row["fields"] is not None \
            else data_fields(parse(row["expression"]).fields)
        ok = self.enqueue(self.turned(row["expression"]), json.loads(row["settings_json"]), stage="flip", idea_id="flip",
                          target=target, field_id=row["field_id"] or (used[0] if used else None), dataset_id=row["dataset_id"],
                          parent_id=row["cand_id"], round_=int(row["round"] or 0), priority=90 + min(abs(sharpe), 5.0),
                          pattern=row["pattern"],
                          why=f"the same signal with the opposite sign (as simulated it had Sharpe {sharpe:.2f})")
        refusal = str(self.last_refusal or "")
        if ok:
            self.flips["backlog" if backlog else "queued"] += 1
        elif refusal.startswith(("diversity: field today", "diversity: dataset", "diversity: shape")):
            self._flip_wait[row["cand_id"]] = self.today()      # today's share of the field or dataset is used: later
            self.flips["waiting"] += 1
            return False
        self.conn.execute("UPDATE agent_candidates SET flipped = ? WHERE cand_id = ?", (1 if ok else 2, row["cand_id"]))
        return ok

    def flip_backlog(self, chunk: int = 12) -> int:
        """Strongly negative results from before the agent turned signs (2026-12-04), in my targets, strongest first."""
        if self.clock() - self._flip_at < float(self.c("search.flip_backlog_seconds", 120)):
            return 0
        self._flip_at = self.clock()
        floor, per_day = float(self.c("search.flip_min_sharpe", 1.0)), int(self.c("search.flip_backlog_per_day", 200))
        if floor <= 0 or per_day <= 0 or not self.targets:
            return 0
        today = self.today()
        # created_at is UTC and the quota day is not: count by the quota day (between midnight UTC and the start of
        # the quota day the two dates differ, and today's number was not seen)
        shift = f"{float(self.c('quota.day_utc_offset_hours', -5)):+.2f} hours"
        done = self.conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE lane = 'flip' AND date(created_at, ?) = ?",
                                 (shift, today)).fetchone()[0]
        room = min(chunk, per_day - done)
        if room <= 0:
            return 0
        where = " OR ".join("(region = ? AND delay = ? AND universe = ?)" for _ in self.targets)
        args = [v for t in self.targets for v in (t.combo.region, t.combo.delay, t.combo.universe)]
        rows = self.conn.execute(
            f"SELECT * FROM agent_candidates WHERE status = 'done' AND sharpe < 0 AND sharpe <= ? AND flipped IS NULL "
            f"AND stage NOT IN ('robust', 'universe', 'flip') AND COALESCE(idea_id, '') NOT IN ('flip', 'explore:flip') "
            f"AND ({where}) ORDER BY sharpe LIMIT 5000", (-floor, *args)).fetchall()
        # Results that wait for tomorrow's share of their field or dataset are stepped over, so they never keep the
        # ones behind them from their turn; a step tries a set number, so it stays short when many are refused.
        queued, tried = 0, 0
        with Transaction(self.conn):
            for row in rows:
                if queued >= room or tried >= 4 * chunk:
                    break
                if self._flip_wait.get(row["cand_id"]) == today:
                    continue
                tried += 1
                queued += self.flip(row, row["sharpe"], backlog=True)
            if queued:
                self.event("info", f"sign turned on {queued} earlier results with Sharpe at or below -{floor:g} "
                                   "(the same signal, opposite sign)")
        return queued

    def calm(self, row: sqlite3.Row) -> int:
        """A thin alpha (high turnover, low margin): single changes that lower the turnover, as fixes of it."""
        want = int(self.c("quality.coach_variants", 3))
        if want <= 0 or (row["idea_id"] or "").startswith("coach:"):
            return 0             # one round: a calmer variant that is still thin is left alone
        target = self._target_for(row)
        if target is None:
            return 0
        today = self.conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE lane = 'fix' AND idea_id LIKE 'coach:%' "
                                  "AND substr(created_at, 1, 10) = ?", (self.today(),)).fetchone()[0]
        if today >= int(self.c("quality.coach_per_day", 150)):
            return 0
        used = [n for n in (row["fields"] or "").split(",") if n]
        queued = 0
        for expression, settings, label in quality_mod.calmer(row["expression"], json.loads(row["settings_json"]), self.known_ops, want):
            queued += self.enqueue(expression, settings, stage="fix", idea_id=f"coach: {label}"[:120], target=target,
                                   field_id=row["field_id"] or (used[0] if used else None), dataset_id=row["dataset_id"],
                                   parent_id=row["cand_id"], round_=int(row["round"] or 0) + 1, priority=70 + self.rng.random(),
                                   pattern=row["pattern"], why=f"high turnover for a low margin: {label}")
        return queued

    def _retry(self, row: sqlite3.Row, result: SimResult) -> bool:
        """A batch that failed as a whole (or a transient platform error): queue the candidate again in a
        batch half the size, so the one alpha that broke it is found and the others are not lost."""
        error = (result.error or "").lower()
        # "took too much resource" inside a batch is often the batch's load, not the alpha: run it once alone.
        heavy_in_batch = "too much resource" in error and row["batch_cap"] != 1
        # Lost on the platform, cancelled by it, or "an error occurred, try again": not the alpha's fault.
        passing = self.c("analyst.retry_transient", True) and classify(result.error) in TRANSIENT and row["batch_cap"] != 1
        transient = "please try again" in error or heavy_in_batch or passing
        if not (result.batch or transient):
            return False
        if row["retries"] >= int(self.c("simulation.max_batch_retries", 3)):
            return False
        size = int(self.c("simulation.batch_size", 10))
        cap = max(1, (row["batch_cap"] or size) // 2)
        if transient and not result.batch:
            cap = 1
        self.conn.execute(
            "UPDATE agent_candidates SET status = 'queued', retries = retries + 1, batch_cap = ?, sim_day = NULL, "
            "submitted_at = NULL, batch_id = NULL, error = ? WHERE cand_id = ?",
            (cap, (result.error or "")[:500], row["cand_id"]))
        if not row["free"] and row["sim_day"]:      # only read by the old, stricter count (quota.count_failed)
            key = f"retried:{row['sim_day']}"
            self.set_state(key, str(int(self.get_state(key, "0") or 0) + 1))
        return True

    def is_my_universe(self, row: sqlite3.Row) -> bool:
        """The primary universe of a target, or one of the testing universes I ticked for it."""
        return any((t.combo.region, t.combo.delay) == (row["region"], row["delay"])
                   and row["universe"] in (t.combo.universe, *t.tests) for t in self.targets)

    def properties_step(self) -> int:
        """Tag and describe finished agent alphas (PATCH /alphas/<id>: tags and description only)."""
        if not self.c("properties.enabled", True) or self.clock() < self._props_off_until:
            return 0
        scope = str(self.c("properties.scope", "all"))
        where = "" if scope == "all" else "AND verdict NOT IN ('weak', 'neighbour') "
        self.gate_tag_backfill()
        self.category_tag_backfill()
        rows = self.conn.execute(
            "SELECT cand_id, alpha_id, description, expression, region, delay, universe, stage, hyp_id, pattern, sharpe, turnover, "
            "region_json, props_status, dataset_id, field_id FROM agent_candidates WHERE (props_status = 'retag' OR (props_status = 'pending' "
            f"{where})) AND alpha_id IS NOT NULL ORDER BY (props_status = 'retag') DESC, finished_at LIMIT ?",
            (int(self.c("properties.per_loop", 2)),)).fetchall()
        base_tags = [str(t) for t in (self.c("properties.tags", ["alpha_vault"]) or []) if str(t).strip()]
        done, requests_left = 0, int(self.c("properties.per_loop", 2))
        for r in rows:
            if requests_left <= 0:
                break
            body: dict[str, Any] = {}
            tags = base_tags + [t for t in self.gate_tags(r) if t not in base_tags]
            tags += [t for t in self.category_tags(r["dataset_id"], r["field_id"]) if t not in tags]
            if r["props_status"] == "retag":      # tagged before this tag existed: add it, keep what is there, no new description
                requests_left -= 2                # one request to read the tags the alpha has, one to write them back
                try:
                    there = self.client.request("GET", f"/alphas/{r['alpha_id']}").json().get("tags") or []
                    tags = [str(t) for t in there if isinstance(t, str)] + [t for t in tags if t not in there]
                    if tags != there:
                        self.client.request("PATCH", f"/alphas/{r['alpha_id']}", json={"tags": tags})
                except RetryExhaustedError:
                    self._props_off_until = self.clock() + 300
                    break
                except (ApiError, ValueError, AttributeError) as exc:      # e.g. the alpha is gone: not asked again
                    self.conn.execute("UPDATE agent_candidates SET props_status = 'failed' WHERE cand_id = ?", (r["cand_id"],))
                    self.event("warning", f"could not add a tag to {r['alpha_id']}: {str(exc)[:160]}")
                    self._props_off_until = self.clock() + 120
                    break
                self.conn.execute("UPDATE agent_candidates SET props_status = 'done', tags_set = ? WHERE cand_id = ?",
                                  (",".join(tags), r["cand_id"]))
                done += 1
                continue
            requests_left -= 1
            description = r["description"]
            if not description:     # simulated before descriptions existed: write it now (no LLM call)
                try:
                    description = self.describer.build(r["expression"], region=r["region"], delay=r["delay"],
                                                       universe=r["universe"], stage=r["stage"], hyp_id=r["hyp_id"],
                                                       pattern=r["pattern"])
                    self.conn.execute("UPDATE agent_candidates SET description = ? WHERE cand_id = ?",
                                      (description, r["cand_id"]))
                except Exception:
                    logger.exception("description failed for %s", r["expression"][:80])
            if tags:
                body["tags"] = tags
            if description and self.c("properties.description", True):
                body["regular"] = {"description": description}
            if not body:
                self.conn.execute("UPDATE agent_candidates SET props_status = 'skipped' WHERE cand_id = ?", (r["cand_id"],))
                continue
            try:
                self.client.request("PATCH", f"/alphas/{r['alpha_id']}", json=body)
            except RetryExhaustedError:
                self._props_off_until = self.clock() + 300
                break
            except ApiError as exc:
                self.conn.execute("UPDATE agent_candidates SET props_status = 'failed' WHERE cand_id = ?", (r["cand_id"],))
                self.event("warning", f"could not set properties of {r['alpha_id']}: {str(exc)[:160]}")
                self._props_off_until = self.clock() + 120
                break
            self.conn.execute("UPDATE agent_candidates SET props_status = 'done', tags_set = ? WHERE cand_id = ?",
                              (",".join(tags), r["cand_id"]))
            done += 1
        return done

    def gate_tags(self, row: sqlite3.Row) -> list[str]:
        """The extra tag of an alpha that passed its region's gates (`properties.gate_tags`), e.g. ASI_PASS.
        The gates are read from the simulation's own checks; a neighbour of a finalist is never tagged."""
        rules = self.c("properties.gate_tags", []) or []
        profile = self.playbook(row["region"], row["delay"]) if rules and row["stage"] != "robust" else None
        if not profile:
            return []
        try:
            facts = json.loads(row["region_json"]) if row["region_json"] else None
        except ValueError:
            facts = None
        if facts is None:           # simulated before the playbook read the gates: the checks are in the vault
            checks = [json.loads(c[0]) for c in self.conn.execute(
                "SELECT raw_json FROM alpha_checks WHERE alpha_id = ? AND phase = 'IS'", (row["alpha_id"],))]
            if not checks:
                return []
            facts = regions.gate_facts(profile, {"is": {"sharpe": row["sharpe"], "turnover": row["turnover"], "checks": checks}},
                                       self.rules, row["expression"])
        return regions.gate_tags(rules, row["region"], row["sharpe"], facts)

    def category_tags(self, dataset_id: str | None, field_id: str | None = None) -> list[str]:
        """The tag that names the data category of an alpha's main field (`properties.category_tag`), e.g. `analyst`:
        with it an alpha can be found by category on the platform. The category is the data set's own, from the vault."""
        if not self.c("properties.category_tag", False):
            return []
        if not dataset_id and field_id:
            row = self.conn.execute("SELECT dataset_id FROM datafields WHERE field_id = ? AND dataset_id IS NOT NULL LIMIT 1",
                                    (field_id,)).fetchone()
            dataset_id = row[0] if row else None
        category = self._category_of(dataset_id) if dataset_id else None
        if not category:
            return []
        tag = str(self.c("properties.category_tag_format", "{category}")).replace("{category}", str(category)).strip()
        return [tag[:60]] if tag else []

    def category_tag_backfill(self, chunk: int = 300) -> int:
        """Alphas tagged before the category tag existed are marked to get it added (`props_status = 'retag'`: their
        other tags and their description stay). `properties.category_backfill`: passed (default: the alphas that passed
        their checks, the ones worth finding), all, or off. One walk over the finished candidates, a chunk a minute."""
        scope = str(self.c("properties.category_backfill", "passed")).lower()
        if scope not in ("passed", "all") or not self.c("properties.category_tag", False) \
                or self.clock() - self._cat_retag_at < 60:
            return 0
        self._cat_retag_at = self.clock()
        sig = f"{scope}|{self.c('properties.category_tag_format', '{category}')}"
        try:
            state = json.loads(self.get_state("category_tag_backfill") or "{}")
        except ValueError:
            state = {}
        if state.get("sig") != sig:
            state = {"sig": sig, "cursor": 0,
                     "end": self.conn.execute("SELECT COALESCE(MAX(cand_id), 0) FROM agent_candidates").fetchone()[0], "marked": 0}
        if state["cursor"] >= state["end"]:
            return 0
        passed = "" if scope == "all" else ("AND (fails = '' OR verdict IN ('passing', 'checking', 'correlated', 'check_failed', "
                                            "'unverified', 'ready', 'robust_test', 'overfit', 'fragile', 'unstable')) ")
        rows = self.conn.execute(
            "SELECT cand_id, dataset_id, field_id, tags_set FROM agent_candidates WHERE cand_id > ? AND cand_id <= ? "
            "AND status = 'done' AND alpha_id IS NOT NULL AND sharpe IS NOT NULL AND props_status = 'done' "
            f"AND COALESCE(verdict, '') != 'neighbour' {passed}ORDER BY cand_id LIMIT ?",
            (state["cursor"], state["end"], chunk)).fetchall()
        marked = 0
        for r in rows:
            have = set((r["tags_set"] or "").split(","))
            if any(t not in have for t in self.category_tags(r["dataset_id"], r["field_id"])):
                self.conn.execute("UPDATE agent_candidates SET props_status = 'retag' WHERE cand_id = ?", (r["cand_id"],))
                marked += 1
        state["cursor"] = rows[-1]["cand_id"] if len(rows) == chunk else state["end"]
        state["marked"] = int(state.get("marked", 0)) + marked
        self.set_state("category_tag_backfill", json.dumps(state))
        if state["cursor"] >= state["end"] and state["marked"]:
            self.event("info", f"{state['marked']} alphas simulated earlier get a tag with their data category "
                               f"({'those that passed their checks' if scope == 'passed' else 'all of them'}); "
                               "their other tags and descriptions stay")
        return marked

    def gate_tag_backfill(self, chunk: int = 300) -> int:
        """Alphas whose properties were set before a gate tag existed: those that meet it are marked to get the
        tag added (`props_status = 'retag'`). Walks the finished candidates once per set of rules, a chunk a minute."""
        rules = [r for r in (self.c("properties.gate_tags", []) or []) if isinstance(r, dict) and r.get("tag") and r.get("region")]
        if not rules or self.clock() - self._retag_at < 60:
            return 0
        self._retag_at = self.clock()
        sig = hashlib.sha1(json.dumps(rules, sort_keys=True).encode()).hexdigest()[:12]
        try:
            state = json.loads(self.get_state("gate_tag_backfill") or "{}")
        except ValueError:
            state = {}
        if state.get("sig") != sig:
            state = {"sig": sig, "cursor": 0,
                     "end": self.conn.execute("SELECT COALESCE(MAX(cand_id), 0) FROM agent_candidates").fetchone()[0], "marked": 0}
        if state["cursor"] >= state["end"]:
            return 0
        regions_ = sorted({str(r["region"]).upper() for r in rules})
        lowest = min(float(r.get("min_sharpe", 1.0)) for r in rules)
        rows = self.conn.execute(
            "SELECT cand_id, alpha_id, expression, region, delay, stage, sharpe, turnover, region_json, tags_set FROM agent_candidates "
            f"WHERE cand_id > ? AND cand_id <= ? AND status = 'done' AND alpha_id IS NOT NULL AND props_status IN ('done', 'failed', 'skipped') "
            f"AND sharpe > ? AND region IN ({', '.join('?' for _ in regions_)}) ORDER BY cand_id LIMIT ?",
            (state["cursor"], state["end"], lowest, *regions_, chunk)).fetchall()
        marked = 0
        for r in rows:
            have = set((r["tags_set"] or "").split(","))
            if any(t not in have for t in self.gate_tags(r)):
                self.conn.execute("UPDATE agent_candidates SET props_status = 'retag' WHERE cand_id = ?", (r["cand_id"],))
                marked += 1
        state["cursor"] = rows[-1]["cand_id"] if len(rows) == chunk else state["end"]
        state["marked"] = int(state.get("marked", 0)) + marked
        self.set_state("gate_tag_backfill", json.dumps(state))
        if state["cursor"] >= state["end"] and state["marked"]:
            self.event("info", f"{state['marked']} alphas simulated earlier meet a gate tag "
                               f"({', '.join(str(r['tag']) for r in rules)}): the tag is being added to them")
        return marked

    # -- submitting --------------------------------------------------------------------------

    def next_batch(self, size: int, free_only: bool = False) -> list[sqlite3.Row]:
        if free_only:      # a free slot, or the daily limit is reached: only simulations the platform does not count
            allowed = self.free_keys()
            if not allowed:
                return []
            where = " OR ".join("(region = ? AND delay = ? AND universe = ?)" for _ in allowed)
            args = [value for key in allowed for value in key]
            seed = self.conn.execute(f"SELECT * FROM agent_candidates WHERE status = 'queued' AND free = 1 AND ({where}) "
                                     "ORDER BY priority DESC LIMIT 1", args).fetchone()
            if seed is None:
                return []
            size = min(size, seed["batch_cap"] or size)
            rows = self.conn.execute(
                f"SELECT * FROM agent_candidates WHERE status = 'queued' AND free = 1 AND region = ? AND delay = ? AND ({where}) "
                "AND COALESCE(batch_cap, 999) >= ? ORDER BY priority DESC LIMIT ?",
                (seed["region"], seed["delay"], *args, size, size)).fetchall()
            batch, taken = [], Counter()
            for r in rows:           # never more per universe than may still start there today
                key = (r["region"], r["delay"], r["universe"])
                if taken[key] < allowed[key]:
                    taken[key] += 1
                    batch.append(r)
            return batch
        low_water = int(self.c("simulation.batch_size", 10)) * max(self.pool.limit, 1)
        if self.mode != "research":
            self.generate_probes(low_water)
        # With the scheduler on, free first looks run in the slots it gives them (and under their own daily
        # cap); they never take the place of counted work here.
        mine = "AND NOT (free = 1 AND COALESCE(lane, '') = 'explore') " \
            if self.scheduler.enabled() and self.platform.free_enabled() else ""
        # A test simulation of the robustness lab goes first: a verdict before submitting must not wait.
        seed = self.conn.execute(f"SELECT * FROM agent_candidates WHERE status = 'queued' AND lane = 'check' {mine}"
                                 "ORDER BY priority DESC LIMIT 1").fetchone()
        if seed is None and self.mode != "research" and self.rng.random() < float(self.c("search.explore_share", 0.45)):
            seed = self.conn.execute(f"SELECT * FROM agent_candidates WHERE status = 'queued' AND stage = 'probe' {mine}"
                                     "ORDER BY priority DESC LIMIT 1").fetchone()
        if seed is None:
            seed = self.conn.execute(f"SELECT * FROM agent_candidates WHERE status = 'queued' {mine}"
                                     "ORDER BY priority DESC LIMIT 1").fetchone()
        if seed is None:
            return []
        # A retried candidate goes in a smaller batch (batch_cap) so one bad alpha cannot sink the others.
        size = min(size, seed["batch_cap"] or size)
        # A multi-simulation must share region and delay; prefer the seed's stage, then priority.
        return self.conn.execute(
            f"SELECT * FROM agent_candidates WHERE status = 'queued' AND region = ? AND delay = ? {mine}"
            "AND COALESCE(batch_cap, 999) >= ? ORDER BY (cand_id = ?) DESC, (COALESCE(lane, '') = 'check') DESC, "
            "(stage = ?) DESC, priority DESC LIMIT ?",
            (seed["region"], seed["delay"], size, seed["cand_id"], seed["stage"], size)).fetchall()

    def fill_slots(self) -> int:
        """Start simulations while a slot is free. With the scheduler on, it says what each slot runs: work by
        priority (counted simulations included) or only free simulations; without it, free ones run once the
        daily limit is used (the behaviour before the scheduler)."""
        started = 0
        batch_size = int(self.c("simulation.batch_size", 10))
        planned = self.scheduler.enabled()
        empty: set[str] = set()         # kinds of work with nothing to run in this loop
        while self.pool.has_slot():
            paid_left = max(0, self.quota_left())
            if planned:
                kind = self.scheduler.next_kind(empty)
                if kind is None:
                    break
            else:
                kind = "main" if paid_left > 0 else "free"
            free_only = kind == "free"
            size = min(batch_size, self.free_left()) if free_only else batch_size
            if self.max_sims is not None:
                size = min(size, self.max_sims - self.submitted)
            if size <= 0:
                if planned and not free_only and self.max_sims is None:
                    empty.add(kind)
                    continue
                break
            if not planned and not free_only:
                size = min(size, paid_left)
            batch = self.next_batch(size, free_only)
            if not batch:
                if planned:
                    empty.add(kind)
                    continue
                break
            blocked = [r for r in batch if r["lane"] != "check" and not self.neutralization_ok(r["region"], r["settings_json"])]
            if blocked:             # last gate: a neutralization I did not select is never simulated
                with Transaction(self.conn):
                    for r in blocked:
                        self.conn.execute("UPDATE agent_candidates SET status = 'cancelled', error = 'neutralization not selected' "
                                          "WHERE cand_id = ?", (r["cand_id"],))
                batch = [r for r in batch if r not in blocked]
                if not batch:
                    continue
            if batch and batch[0]["region"] == RA_REGION:
                batch = batch[:1]            # one Region Agnostic simulation is already four simulations (one per region)
            # Which of them the platform will count. A free one whose universe lost its free status counts.
            rows, counted, unfree = [], 0, []
            for r in batch:
                is_free = self.runs_free(r)
                if not is_free:
                    if free_only or counted >= paid_left:
                        continue             # no room in today's limit: it waits
                    counted += 1
                    if r["free"]:
                        unfree.append(r["cand_id"])
                rows.append(r)
            if not rows:
                if planned:
                    empty.add(kind)
                    continue
                break
            weight = self.scheduler.slot_weight(rows[0]["region"])
            free_sent = len(rows) - counted
            if rows[0]["region"] == RA_REGION:
                counted *= RA_CHILDREN       # the daily limit counts every child (Learn page "Region Agnostic Alpha")
            if weight > 1 and not self.pool.has_slot(weight):
                break                        # a GLB batch takes two slots: wait until two are free
            payloads = [{"type": "REGULAR", "settings": json.loads(r["settings_json"]), "regular": r["expression"]}
                        for r in rows]
            ids = [r["cand_id"] for r in rows]
            now, marks = self.now_iso(), ", ".join("?" for _ in rows)
            with Transaction(self.conn):
                outcome = self.pool.submit(ids, payloads, weight=weight, free=counted == 0)
                if outcome.ok:
                    self.conn.execute(
                        f"UPDATE agent_candidates SET status = 'running', sim_day = ?, submitted_at = ?, batch_id = ? "
                        f"WHERE cand_id IN ({marks})", (self.today(), now, min(ids), *ids))
                    for cand_id in unfree:
                        self.conn.execute("UPDATE agent_candidates SET free = 0 WHERE cand_id = ?", (cand_id,))
                elif outcome.error:
                    self.conn.execute(
                        f"UPDATE agent_candidates SET status = 'failed', error = ?, error_class = 'rejected', finished_at = ? "
                        f"WHERE cand_id IN ({marks})", (outcome.error[:500], now, *ids))
                self.quota.note_post(outcome.headers, counted, free_sent, outcome.ok, outcome.exhausted)
            self.scheduler.invalidate()
            if outcome.ok:
                self.submitted += len(ids)
                started += len(ids)
            elif outcome.error:
                self.event("error", f"platform rejected a batch of {len(ids)}: {outcome.error[:200]}")
            else:
                break  # busy: try again on a later loop
        return started

    # -- finalize ----------------------------------------------------------------------------

    def finalize_pending(self) -> bool:
        return self.conn.execute(
            "SELECT 1 FROM agent_candidates WHERE verdict = 'passing' LIMIT 1").fetchone() is not None

    def finalize_step(self) -> None:
        self.lanes.finalize()
        self.guard_step()
        self._correlation_step()     # 'checking' finalists are measured by self.corr, one at a time

    def _correlation_step(self) -> None:
        rows = self.conn.execute("SELECT * FROM agent_candidates WHERE verdict = 'passing' "
                                 "ORDER BY score DESC LIMIT 5").fetchall()
        if not rows:
            return
        budget = int(self.c("finalize.pnl_fetch_per_loop", 4))
        ready_regions = set()
        for region in {r["region"] for r in rows}:
            missing = self.book.missing(region)
            fetch_now = missing[:max(budget, 0)]
            for alpha_id in fetch_now:
                with Transaction(self.conn):
                    self.book.fetch(alpha_id, region, self.now_iso())
            budget -= len(fetch_now)
            if len(fetch_now) == len(missing):
                ready_regions.add(region)
            elif self._loops % 20 == 0:
                self.event("info", f"downloading PnL of your submitted {region} alphas for correlation: "
                                   f"{len(missing)} left")
        limit = float(self.c("finalize.max_self_corr", 0.65))
        for row in rows:
            if row["region"] not in ready_regions or not row["alpha_id"]:
                continue
            with Transaction(self.conn):
                series = self.book.fetch(row["alpha_id"], row["region"], self.now_iso())
                unstable, years = guard.stability_problem(series, float(self.g("min_positive_year_share", 0.6)),
                                                          float(self.g("max_top_year_share", 0.5)))
                facts = {**json.loads(row["guard_json"] or "{}"), **years}
                self.conn.execute("UPDATE agent_candidates SET guard_json = ? WHERE cand_id = ?", (json.dumps(facts), row["cand_id"]))
                if unstable and self.g("enabled", True):
                    self.conn.execute("UPDATE agent_candidates SET verdict = 'unstable', error = ? WHERE cand_id = ?",
                                      (unstable, row["cand_id"]))
                    self.event("info", f"{row['alpha_id']} rejected by the overfitting guard: {unstable}")
                    verdict = "unstable"
                    continue
                family = self._family(row)      # the same alpha in my other universes is shown next to it, not dropped
                peers = [r[0] for r in self.conn.execute(
                    "SELECT alpha_id FROM agent_candidates WHERE verdict IN ('ready', 'checking', 'unverified') AND region = ? "
                    "AND alpha_id IS NOT NULL AND alpha_id != ?", (row["region"], row["alpha_id"])) if r[0] not in family]
                corr, with_id = self.book.max_corr(series, self.book.reference_ids(row["region"]) + peers)
                if corr is not None and corr > limit:
                    verdict = "correlated"
                else:
                    verdict = "checking" if self.c("finalize.platform_check", True) else "ready"
                self.conn.execute("UPDATE agent_candidates SET verdict = ?, self_corr = ?, self_corr_with = ? "
                                  "WHERE cand_id = ?", (verdict, corr, with_id, row["cand_id"]))
            if verdict == "correlated":
                self.event("info", f"{row['alpha_id']} dropped: local correlation {corr:.2f} with {with_id}")
            elif verdict == "ready":
                self.event("info", f"READY {row['alpha_id']} (platform check disabled)")

    # -- main loop ---------------------------------------------------------------------------

    def heartbeat(self, status: str) -> None:
        self._status = status
        try:
            session_left = round(self.client.auth.remaining())
        except Exception:
            session_left = None
        self.set_state("heartbeat", json.dumps({
            "pid": os.getpid(), "ts": self.now_iso(), "status": status, "active_sims": len(self.pool.active), "code": CODE,
            "sim_limit": self.pool.limit, "sims_today": self.sims_today(), "free_today": self.free_today(),
            "quota": int(self.c("quota.simulations_per_day", 5000)), "submitted_this_run": self.submitted,
            "session_seconds_left": session_left, "mode": self.mode,
            "research": self.researcher.summary() if self.researcher else None,
            "lanes": self.lanes.plan(), "style": self.style.model.meta if self.style else None,
            "regular": self.regular, "super": self.superlab.summary(), "corr": self.corr.summary(),
            "robust": self.extra(self.robustlab.summary) or {"enabled": False, "error": "see logs/"},
            "osmosis": self.extra(self.osmosis.summary) or {"enabled": False, "error": "see logs/"},
            "diversity": self.diversity.summary(), "quota_book": self.quota.status(),
            "scheduler": self.scheduler.summary(), "explorer": self.explorer.summary(),
            "errors": self.analyst.summary(), "memory": self.memory.summary(),
            "fixes": {"today": self._fixes["today"] if self._fixes else None, "not_fixed": dict(self.fix_notes)},
            "quality": self.quality.summary(), "flips": dict(self.flips),
            "team": self.extra(self.team.summary) or {"enabled": False, "error": "see logs/"},
            # not "code": that key is the code stamp above, which the dashboard compares to notice an old agent
            "codemode": self.extra(self.codemode.summary) or {"enabled": False, "error": "see logs/"},
            "loop": {**self.loop_stats, "extra_errors": sum(self.extra_errors.values())}}))

    def notify(self, title: str, text: str) -> None:
        if self.c("notify.desktop", True):
            self._notifier(title, text)

    def _session_warning(self) -> None:
        """A desktop notification when the BRAIN session is about to run out, once per session."""
        try:
            left = self.client.auth.remaining()
        except Exception:
            return
        warn = float(self.c("notify.session_minutes", 20)) * 60
        if left > warn:
            self._session_notified = False
        elif left > 0 and not self._session_notified:
            self._session_notified = True
            auto = bool(getattr(self.client.auth._settings, "background_relogin", False))
            self.notify("Alpha Vault: BRAIN session ends soon",
                        f"About {left / 60:.0f} minutes left. " + ("The agent will try to log in again by itself."
                                                                   if auto else "Press Log in on the dashboard to keep the agent running."))

    def run(self, max_sims: int | None = None, finalize: bool = True, stop_when_idle: bool = False,
            regular: bool = True) -> None:
        self.max_sims = max_sims
        self.regular = regular
        self.setup()
        self.corr.recover()
        recovered = self.pool.recover()
        if recovered:
            self.event("info", f"picked up {recovered} simulations left running by the previous run")
        stale = self.conn.execute(
            "UPDATE agent_candidates SET status = 'queued', sim_day = NULL WHERE status = 'running' AND cand_id NOT IN "
            "(SELECT value FROM agent_sims, json_each(agent_sims.cand_ids_json))").rowcount
        if stale:
            self.event("warning", f"{stale} candidates were marked running without a simulation; re-queued")
        self.set_state("desired", "run")
        self.set_state("regular_desired", "run" if regular else "off")
        self.event("info", f"agent started (quota left today: {self.quota_left()})"
                           + ("" if regular else ": SuperAlpha lab only, regular alphas are off until you press Start agent"))
        try:
            while True:
                self._loops += 1
                desired = self.get_state("desired", "run")
                if not self.regular and self.get_state("regular_desired", "off") == "run":
                    # started as the SuperAlpha lab only (its Start button); Start agent switches the rest on here,
                    # in the running process: nothing was set up differently, only this gate was closed
                    self.regular = True
                    self.event("info", "regular alphas switched on in the running agent (it was started as the SuperAlpha lab only)")
                if self._loops % 15 == 0 or self._settings_changed():
                    self.reload_config()
                try:
                    worked = self._step(desired, finalize)
                except AuthError as exc:
                    if not self._auth_warned:        # once per expiry, not once per loop
                        self._auth_warned = True
                        self.event("warning", str(exc))
                        self.notify("Alpha Vault: BRAIN login needed", str(exc))
                    self.heartbeat("needs_login")
                    if desired == "stop":
                        break
                    self.sleep(float(self.c("loop.idle_sleep_seconds", 30)))
                    self.client.auth.reset()
                    continue
                except (requests.RequestException, ApiError) as exc:
                    # Network trouble or the API misbehaving: nothing is lost, wait and carry on.
                    self.event("warning", f"temporary problem, retrying shortly: {str(exc)[:200]}")
                    self.heartbeat("waiting")
                    if desired == "stop":
                        break
                    self.sleep(float(self.c("loop.idle_sleep_seconds", 30)))
                    continue
                if self._auth_warned:
                    self._auth_warned = False
                    self.event("info", "BRAIN session is back; the agent continues")
                self._session_warning()
                if desired == "stop":
                    break
                limit_reached = self.max_sims is not None and self.submitted >= self.max_sims
                if limit_reached and not self.pool.active and not (finalize and self.finalize_pending()):
                    break
                nothing_running = (self._status in ("idle", "quota_reached") and not self.pool.active
                                   and not self.superlab.pool.active
                                   and not (self.researcher is not None and self.researcher.active()))
                if stop_when_idle and nothing_running and not (finalize and self.finalize_pending()):
                    break
                busy = worked or self.pool.active or self.superlab.pool.active
                self.sleep(float(self.c("loop.sleep_seconds", 2)) if busy else float(self.c("loop.idle_sleep_seconds", 30)))
        finally:
            self.heartbeat("stopped")
            self.event("info", f"agent stopped after {self.submitted} simulations this run")

    def _step(self, desired: str, finalize: bool) -> bool:
        began = time.perf_counter()
        results = self.pool.poll()
        for result in results:
            self.on_result(result)
        started = 0
        researching = False
        if desired != "stop":
            try:
                researching = self.superlab.step()
            except (AuthError, RetryExhaustedError):
                raise
            except (requests.RequestException, ApiError):
                raise
            except Exception:     # a bug in the lab must not stop the regular agent
                logger.exception("super lab step failed")
                self.superlab.state = "error (see logs/)"
            try:                  # queues its test simulations before fill_slots; never waits for one, or for a model
                researching = self.robustlab.step() or researching
            except (AuthError, requests.RequestException, ApiError):
                raise
            except Exception:     # a bug in the lab must not stop the agent
                logger.exception("robustness lab step failed")
                self.robustlab.state = "error (see logs/)"
            try:                  # reads my submitted alphas and suggests Osmosis points; one request per call at most
                researching = self.osmosis.step() or researching
            except (AuthError, requests.RequestException, ApiError):
                raise
            except Exception:
                logger.exception("osmosis lab step failed")
                self.osmosis.state = "error (see logs/)"
        if desired == "run" and self.regular:
            if ("ON" if self.c("playbooks.max_trade", True) else "OFF") != self._max_trade:
                with Transaction(self.conn):
                    self.apply_max_trade_choice()
            if self.researcher is not None:
                researching = self.researcher.step()
            self.extra(self.team.step)       # starts or applies an LLM call of a team role; never waits for one
            researching = bool(self.extra(self.codemode.step)) or researching      # one step of a code-mode session
            self.extra(self.flip_backlog)    # earlier strongly negative results whose sign was never turned
            # The other lanes fill first; the explorer then tops the counted queue up and keeps free first looks ready.
            researching = bool(self.scheduler.top_up()) or researching
            self.universe_requests()
            started = self.fill_slots()
            if self.pool.limit - len(self.pool.active) > 0 and self.quota_left() > 0 and not self.conn.execute(
                    "SELECT 1 FROM agent_candidates WHERE status = 'queued' LIMIT 1").fetchone():
                self.loop_stats["starved"] += 1      # a free slot and nothing queued: the queue was the reason
            self.properties_step()
            self.quota.verify()              # is the platform counting what the agent calls free?
            if started and self.free_today():
                self.quota.warn_unverified()
            self.analyst.refresh()           # every quarter of an hour: what failed, and what that rules out
        if finalize:
            self.finalize_step()
        if desired != "stop":
            researching = self.corr.step() or researching
        if not self.regular:
            status = "running" if self.superlab.pool.active or researching else "idle"
        elif desired == "pause":
            status = "paused"
        elif self.quota_left() <= 0 and not started and not self.pool.active:
            status = "quota_reached"
        elif not self.pool.active and not started and not researching:
            status = "idle"
        else:
            status = "running"
        took = (time.perf_counter() - began) * 1000.0
        stats = self.loop_stats
        stats["loops"] += 1
        stats["ms"] = round(took if stats["loops"] == 1 else 0.9 * stats["ms"] + 0.1 * took, 1)
        stats["max_ms"] = round(max(stats["max_ms"] * 0.999, took), 1)
        self.heartbeat(status)
        return bool(results or started or researching or (finalize and self.finalize_pending()))
