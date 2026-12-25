"""Dashboard server: a JSON API over the local database plus one static page.

Local only: it binds to 127.0.0.1, checks the Host header (so another website cannot reach it
through DNS tricks) and requires a per-start token on every state-changing request. It makes
no BRAIN requests itself; it reads the database, edits agent settings, and starts or signals the
agent process.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import socketserver
import sqlite3
import subprocess
import sys
import threading
import time
import webbrowser
from datetime import date, datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from vault.agent.guard import RetentionBook
from vault.agent.robustlab import GROUPS as ROBUST_GROUPS, request_check as robust_request
from vault.agent.osmosis import OPEN as OSMOSIS_OPEN, lock_times, request_run as osmosis_request
import re

from vault.agent import aqp, directions, free_tier
from vault.agent import programs
from vault.agent import widesearch
from vault.agent.codemode import OPEN as CODE_OPEN, request_session as code_request
from vault.agent.llm import (CLAUDE_MODELS, FREE_PRESETS, PRESETS, LLMError, build_chain, env_file_values, find_cli, key_hint,
                             provider_kind,
                             url_slots, claude_cli_allowed, default_providers,
                             write_env_key)
from vault.agent.settings import EDITABLE, coerce, get_path, load_agent_config, load_file, load_overrides
from vault.config import Settings, code_stamp
from vault.dashboard.login import DashboardLogin
from vault.jobs.scope import ScopeError, combos
from vault import spc
from vault import bootstrap
from vault import update as updater
from vault.storage import db

logger = logging.getLogger(__name__)

PAGE = Path(__file__).with_name("index.html")
BRAIN_ALPHA_URL = "https://platform.worldquantbrain.com/alpha/"
GOOD = ("signal", "promising", "candidate", "sibling", "vetoed", "thin", "passing", "correlated", "checking", "check_failed",
        "unverified", "ready", "robust_test", "overfit", "fragile", "unstable")
PASSED = "('passing', 'checking', 'correlated', 'check_failed', 'unverified', 'ready', 'robust_test', 'overfit', 'fragile', 'unstable')"
VIEWS = {
    "ready": "verdict = 'ready'",
    "screening": "verdict IN ('passing', 'checking', 'unverified', 'robust_test')",
    "guard": "verdict IN ('overfit', 'fragile', 'unstable')",
    "promising": "verdict IN ('promising', 'candidate')",
    # passed, but trades a lot for a small margin (quality.* in config/agent.yaml): not a finalist
    "thin": "verdict = 'thin'",
    # sign-turned forms of strongly negative results
    "flips": "stage = 'flip' AND status = 'done'",
    "correlated": "verdict IN ('correlated', 'check_failed', 'vetoed', 'sibling')",
    "recent": "status = 'done' AND COALESCE(verdict, '') != 'neighbour'",
    "failed": "status = 'failed'",
    "queued": "status IN ('queued', 'running')",
    "tests": "stage = 'universe' AND status = 'done'",
    # no check of the simulation has the result FAIL (correlation is PENDING until I ask for it)
    "allpass": "status = 'done' AND fails = '' AND sharpe IS NOT NULL AND COALESCE(verdict, '') != 'neighbour'",
    # met a rule of properties.gate_tags: tagged on BRAIN, or waiting for the agent to tag it
    "tagged": "status = 'done' AND (props_status = 'retag'{tags})",
}
# The views whose size is shown on the Alphas tab's buttons, so passed alphas are one press away.
COUNTED = ("allpass", "ready", "screening")
SORTS = {"sharpe": "sharpe DESC", "fitness": "fitness DESC", "score": "score DESC", "newest": "finished_at DESC",
         "turnover": "turnover ASC"}
CATEGORY_SQL = "(SELECT d.category_id FROM datasets d WHERE d.dataset_id = agent_candidates.dataset_id LIMIT 1)"
ORDER = {"ready": "finished_at DESC", "screening": "score DESC", "guard": "finished_at DESC", "promising": "ABS(score) DESC",
         "correlated": "finished_at DESC", "recent": "finished_at DESC", "failed": "finished_at DESC",
         "queued": "(status = 'running') DESC, priority DESC", "tests": "finished_at DESC", "allpass": "finished_at DESC",
         "tagged": "sharpe DESC", "thin": "finished_at DESC", "flips": "sharpe DESC"}


# The two sync buttons: which jobs each one runs (in this order) and how the message describes them.
SYNC_KINDS = {
    "data": ("settings,operators,datasets,datafields", "settings, operators, datasets and the data fields of every dataset that changed"),
    "alphas": ("submitted,alphas", "your submitted alphas and the simulated alphas that are new or changed"),
}


SPC_SAID = {
    "failed": "This output would fail validation. See the problems below.",
    "tested": "Valid output. Run the prompt once more in a NEW chat and paste that too: BRAIN compares runs with the sample.",
    "stable": "Valid, and close to the previous run. Ready to submit by hand.",
    "unstable": "Valid, but it differs a lot from the previous run. BRAIN would mark it Unstable Output: tighten the prompt.",
}


class Api:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.token = secrets.token_urlsafe(24)
        self.login = DashboardLogin(settings)
        self._retention: tuple[float, RetentionBook] | None = None
        self._retention_busy = False
        self._cache: dict[str, tuple[float, Any]] = {}
        self._release: tuple[float, dict[str, Any]] | None = None       # last answer of the update check
        self._release_busy = False
        self._ideate_lock = threading.Lock()
        self.ideate_status: dict[str, Any] = {"state": "idle"}
        self._sync_proc: subprocess.Popen | None = None
        self.spc_draft: dict[str, Any] = {"state": "idle"}
        self._spc_running: set[int] = set()      # prompts a thread of THIS process is testing
        self._spc_swept = False
        self._aqp_running = False
        self.code = code_stamp(settings.root)        # the code this dashboard started with
        self._restarting = False
        self._gemini_model: str | None = None

    def conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.settings.db_path), timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    def cached(self, key: str, seconds: float, build: Any) -> Any:
        """Counts that are slow to make and change slowly (table sizes, totals per target): reused for a few
        seconds, so the page's 5-second refresh and a tab switch do not repeat them."""
        hit = self._cache.get(key)
        if hit and time.time() - hit[0] < seconds:
            return hit[1]
        value = build()
        self._cache[key] = (time.time(), value)
        return value

    def app_view(self) -> dict[str, Any]:
        """Installed version and, for an installed copy with a release source, whether a newer one exists. GitHub
        is asked in the background, at most every six hours; the page never waits for it."""
        root = self.settings.root
        version = updater.current_version(root)
        if version and not updater.is_development(root) and updater.repository(root) and not self._release_busy \
                and (self._release is None or time.time() - self._release[0] > 6 * 3600):
            self._release_busy = True
            threading.Thread(target=self._check_release, daemon=True).start()
        found = self._release[1] if self._release else {}
        return {"version": version, "installed_app": bootstrap.is_frozen(),
                "update": {"available": bool(found.get("available")), "latest": found.get("latest"), "page": found.get("page")}}

    def _check_release(self) -> None:
        try:
            self._release = (time.time(), updater.check(self.settings.root))
        finally:
            self._release_busy = False

    # -- reads -------------------------------------------------------------------------------

    def heartbeat(self, conn: sqlite3.Connection) -> dict[str, Any]:
        row = conn.execute("SELECT value FROM agent_state WHERE key = 'heartbeat'").fetchone()
        beat = json.loads(row[0]) if row and row[0] else {}
        alive = False
        if beat.get("ts") and beat.get("status") != "stopped":
            try:
                age = (datetime.now(timezone.utc) - datetime.fromisoformat(beat["ts"])).total_seconds()
                alive = age < 150
            except ValueError:
                alive = False
        desired = conn.execute("SELECT value FROM agent_state WHERE key = 'desired'").fetchone()
        return {**beat, "alive": alive, "desired": desired[0] if desired else None}

    def session(self) -> dict[str, Any]:
        path = Path(self.settings.auth.session_file).expanduser()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return {"seconds_left": round(float(data.get("expires_at_epoch", 0)) - time.time()), "user": data.get("user_id")}
        except (OSError, ValueError):
            return {"seconds_left": 0, "user": None}

    def overview(self) -> dict[str, Any]:
        conn = self.conn()
        try:
            cfg = load_agent_config(conn)
            beat = self.heartbeat(conn)
            offset = float(get_path(cfg, "quota.day_utc_offset_hours", -5))
            today = (datetime.now(timezone.utc) + timedelta(hours=offset)).date().isoformat()
            one = lambda sql, *a: conn.execute(sql, a).fetchone()[0] or 0  # noqa: E731
            marks = ", ".join(f"'{v}'" for v in GOOD)
            day = {
                "simulated": one("SELECT COUNT(*) FROM agent_candidates WHERE sim_day = ?", today),
                # what the platform counts: finished or still running, and not free (failed ones are not counted)
                "counted": one("SELECT COUNT(*) FROM agent_candidates WHERE sim_day = ? AND free = 0 "
                               "AND status IN ('done', 'running')", today),
                "free": one("SELECT COUNT(*) FROM agent_candidates WHERE sim_day = ? AND free = 1 "
                            "AND status IN ('done', 'running')", today),
                "running": one("SELECT COUNT(*) FROM agent_candidates WHERE status = 'running'"),
                "failed": one("SELECT COUNT(*) FROM agent_candidates WHERE sim_day = ? AND status = 'failed'", today),
                "signal": one(f"SELECT COUNT(*) FROM agent_candidates WHERE sim_day = ? AND verdict IN ({marks})", today),
                "passing": one(f"SELECT COUNT(*) FROM agent_candidates WHERE sim_day = ? AND verdict IN {PASSED}", today),
                "guarded": one("SELECT COUNT(*) FROM agent_candidates WHERE sim_day = ? AND verdict IN "
                               "('overfit', 'fragile', 'unstable')", today),
                "ready": one("SELECT COUNT(*) FROM agent_candidates WHERE sim_day = ? AND verdict = 'ready'", today),
            }
            funnel = self.cached("funnel", 10, lambda: [dict(r) for r in conn.execute(
                "SELECT COALESCE(verdict, status) AS name, COUNT(*) AS n FROM agent_candidates GROUP BY 1")])
            hourly = self.cached("hourly", 10, lambda: [dict(r) for r in conn.execute(
                "SELECT substr(finished_at, 1, 13) AS hour, COUNT(*) AS n, "
                f"SUM(verdict IN ({marks})) AS good FROM agent_candidates WHERE finished_at IS NOT NULL "
                "AND finished_at >= ? GROUP BY 1 ORDER BY 1",
                ((datetime.now(timezone.utc) - timedelta(hours=24)).isoformat(timespec="seconds"),))])
            targets = self.cached("targets", 20, lambda: [dict(r) for r in conn.execute(
                f"""SELECT region, delay, universe, COUNT(*) AS simulated, SUM(verdict IN ({marks})) AS signal,
                           SUM(verdict IN {PASSED}) AS passing,
                           SUM(verdict = 'ready') AS ready, ROUND(MAX(score), 2) AS best
                    FROM agent_candidates WHERE status = 'done' GROUP BY 1, 2, 3 ORDER BY 4 DESC""")])
            vault = self.cached("vault", 60, lambda: {t: one(f"SELECT COUNT(*) FROM {t}") for t in
                                                      ("alphas", "datasets", "datafields", "operators", "alpha_pnl")})
            jobs = [dict(r) for r in conn.execute("SELECT job, status, last_success_at FROM sync_state ORDER BY job")]
            events = [dict(r) for r in conn.execute("SELECT id, ts, level, message FROM agent_events ORDER BY id DESC LIMIT 60")]
            return {
                "agent": beat, "session": self.session(), "today": today,
                "quota": int(get_path(cfg, "quota.simulations_per_day", 5000)),
                "day": day, "funnel": funnel, "hourly": hourly, "targets": targets,
                "totals": {"candidates": one("SELECT COUNT(*) FROM agent_candidates"),
                           "simulated": one("SELECT COUNT(*) FROM agent_candidates WHERE sim_day IS NOT NULL"),
                           "ready": one("SELECT COUNT(*) FROM agent_candidates WHERE verdict = 'ready'"),
                           "queued": one("SELECT COUNT(*) FROM agent_candidates WHERE status = 'queued'")},
                "vault": vault, "jobs": jobs, "events": events, "ideate": {**self.ideate_status, "via": str(get_path(cfg, "llm.provider", "claude"))},
                "lanes": self.lanes_view(conn, cfg, today),
                "platform": self.platform_view(conn, cfg, today),
                "sync": self.sync_view(conn),
                "app": self.app_view(),
                "robust": self._robust_counts(conn),
                "osmosis": self._osmosis_counts(conn),
                # code on disk newer than what a process started with: its settings and fixes are not in effect there
                "stale": {"agent": bool(beat["alive"]) and str(beat.get("code")) != code_stamp(self.settings.root),
                          "dashboard": self.code != code_stamp(self.settings.root), "restarting": self._restarting},
            }
        finally:
            conn.close()

    def platform_view(self, conn: sqlite3.Connection, cfg: dict[str, Any], today: str) -> dict[str, Any]:
        """Free simulations, themes, pyramids, consultant stats, notifications, failures and properties."""
        def rows(sql: str, *args: Any) -> list[dict[str, Any]]:
            try:
                return [dict(r) for r in conn.execute(sql, args)]
            except sqlite3.OperationalError:      # tables of migration 009 not there yet
                return []

        counts = rows("SELECT SUM(free = 1) AS free, SUM(free = 0) AS paid, SUM(props_status = 'done') AS props_done, "
                      "SUM(props_status = 'pending') AS props_pending, SUM(props_status = 'failed') AS props_failed "
                      "FROM agent_candidates WHERE sim_day = ?", today)
        themes = self.cached("themes", 300, lambda: rows(
            "SELECT json_extract(t.value, '$.name') AS name, MAX(json_extract(t.value, '$.multiplier')) AS multiplier, "
            "COUNT(DISTINCT d.dataset_id) AS datasets, GROUP_CONCAT(DISTINCT d.region) AS regions FROM datasets d, "
            "json_each(d.themes_json) t WHERE d.themes_json IS NOT NULL AND d.themes_json != '[]' GROUP BY 1"))
        regions = sorted({r["region"] for r in rows("SELECT DISTINCT region FROM agent_candidates WHERE sim_day = ?", today)}
                         | {str(t.get("region")) for t in (get_path(cfg, "scope.targets", []) or []) if isinstance(t, dict)})
        marks = ", ".join("?" for _ in regions) or "''"
        pyramids = rows(f"SELECT region, delay, category_name, multiplier, alpha_count FROM pyramids WHERE snapshot_date = "
                        f"(SELECT MAX(snapshot_date) FROM pyramids) AND region IN ({marks}) "
                        f"ORDER BY (COALESCE(alpha_count, 0) = 0) DESC, multiplier DESC LIMIT 14", *regions)
        consultant = rows("SELECT raw_json, snapshot_date FROM platform_snapshots WHERE kind = 'consultant' "
                          "ORDER BY snapshot_date DESC LIMIT 1")
        board = {}
        if consultant:
            try:
                board = (json.loads(consultant[0]["raw_json"]) or {}).get("leaderboard") or {}
            except ValueError:
                board = {}
        board = {k: board.get(k) for k in ("weightFactor", "valueFactor", "dailyOsmosisRank", "dataFieldsUsed",
                                           "submissionsCount", "meanProdCorrelation", "meanSelfCorrelation")}
        failures = rows("SELECT substr(COALESCE(error, 'unknown'), 1, 90) AS error, COUNT(*) AS n, SUM(retries > 0) AS retried "
                        "FROM agent_candidates WHERE status = 'failed' AND sim_day = ? GROUP BY 1 ORDER BY 2 DESC LIMIT 6", today)
        retried = rows("SELECT COUNT(*) AS n FROM agent_candidates WHERE retries > 0 AND sim_day = ? AND status = 'done'", today)
        return {"free_enabled": bool(get_path(cfg, "quota.free_unused_fields", True)),
                "counts": counts[0] if counts else {}, "themes": themes, "pyramids": pyramids, "consultant": board,
                "messages": rows("SELECT type, title, date_created FROM platform_messages ORDER BY date_created DESC LIMIT 6"),
                "docs": (rows("SELECT COUNT(*) AS n, MAX(last_synced_at) AS synced FROM platform_docs") or [{}])[0],
                "failures": failures, "rescued": (retried[0]["n"] if retried else 0) or 0,
                "tags": get_path(cfg, "properties.tags", ["alpha_vault"]),
                "properties": bool(get_path(cfg, "properties.enabled", True))}

    # -- sync buttons ------------------------------------------------------------------------

    def sync_view(self, conn: sqlite3.Connection) -> dict[str, Any]:
        """What the two sync buttons need: is one running (and how far), when did each last finish."""
        states = {r["job"]: dict(r) for r in conn.execute("SELECT job, status, cursor_json, last_success_at, updated_at FROM sync_state")}
        now = datetime.now(timezone.utc)

        def fresh(state: dict[str, Any]) -> bool:
            try:
                return (now - datetime.fromisoformat(state["updated_at"])).total_seconds() < 240
            except (TypeError, ValueError):
                return False

        running = next((s for s in states.values() if s["status"] == "running" and fresh(s)), None)
        alive = self._sync_proc is not None and self._sync_proc.poll() is None
        out: dict[str, Any] = {"running": bool(running) or alive, "job": running["job"] if running else None, "progress": None,
                               "kinds": {}}
        if running and running["cursor_json"]:
            try:
                out["progress"] = (json.loads(running["cursor_json"]) or {}).get("progress")
            except ValueError:
                pass
        for kind, (jobs, _) in SYNC_KINDS.items():
            mine = [states.get(j) for j in jobs.split(",")]
            done = [s["last_success_at"] for s in mine if s and s["last_success_at"]]
            failed = next((s["job"] for s in mine if s and s["status"] == "failed"), None)
            error = None
            if failed:
                row = conn.execute("SELECT error FROM extraction_runs WHERE job = ? ORDER BY run_id DESC LIMIT 1", (failed,)).fetchone()
                error = f"{failed}: {(row[0] if row and row[0] else 'failed')[:160]}"
            out["kinds"][kind] = {"last": min(done) if len(done) == len(mine) else None, "error": error}
        return out

    def start_sync(self, kind: str) -> dict[str, Any]:
        if kind not in SYNC_KINDS and kind != "all":
            return {"ok": False, "message": "Unknown sync"}
        conn = self.conn()
        try:
            state = self.sync_view(conn)
            if state["running"]:
                return {"ok": False, "message": "A sync is already running. It continues in the background."}
        finally:
            conn.close()
        if kind == "all":
            # The Sync button at the top: both, one after the other. Alphas first (a few minutes once the history
            # is in), except in a vault whose data was never synced: the agent cannot work without the data.
            order = ("alphas", "data") if state["kinds"]["data"]["last"] else ("data", "alphas")
            jobs = ",".join(SYNC_KINDS[k][0] for k in order)
            what = "your alphas (submitted, and the new or changed simulations) and the data (settings, operators, datasets, " \
                   "data fields that changed)" if order[0] == "alphas" else "the data first (settings, operators, datasets, data fields), then your alphas"
        else:
            jobs, what = SYNC_KINDS[kind]
        if self.session()["seconds_left"] < 120:
            return {"ok": False, "message": "No valid BRAIN session. Log in first (button at the top), then sync."}
        logs = self.settings.logs_dir
        logs.mkdir(parents=True, exist_ok=True)
        flags = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW) if os.name == "nt" else 0
        with open(logs / "sync.log", "a", encoding="utf-8") as out:
            self._sync_proc = subprocess.Popen([sys.executable, "-m", "vault.cli", "sync", jobs], cwd=str(self.settings.root),
                                               stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                               creationflags=flags)
        return {"ok": True, "message": f"Syncing {what}. Read-only, resumable; it keeps running if you close this page. "
                                       "Log: logs/sync.log"}

    def start_platform_sync(self) -> dict[str, Any]:
        logs = self.settings.logs_dir
        logs.mkdir(parents=True, exist_ok=True)
        flags = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW) if os.name == "nt" else 0
        with open(logs / "platform_sync.log", "a", encoding="utf-8") as out:
            subprocess.Popen([sys.executable, "-m", "vault.cli", "sync", "platform,messages,docs"],
                             cwd=str(self.settings.root), stdout=out, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, creationflags=flags)
        return {"ok": True, "message": "Refreshing notifications, pyramids, consultant stats and Learn pages "
                                       "(read-only, about 20 requests plus changed pages). Log: logs/platform_sync.log"}

    def explore_view(self) -> dict[str, Any]:
        """The Explore tab: how much of the day's limit is used and by whose count, what each slot is doing,
        how much of the data-field universe has been looked at, and why simulations fail. The live numbers
        are the ones the agent writes into its heartbeat; coverage and the last days are read from the
        database. Read-only."""
        from vault.agent.explorer import coverage_report
        conn = self.conn()
        try:
            cfg = load_agent_config(conn, self.settings.root)
            beat = self.heartbeat(conn)
            sched = beat.get("scheduler") or {}
            chosen = get_path(cfg, "scope.targets", "auto")
            targets = [(str(t["region"]), int(t.get("delay", 1)), str(t["universe"]))
                       for t in (chosen if isinstance(chosen, list) else [])
                       if isinstance(t, dict) and t.get("region") and t.get("universe")][:4]
            if not targets:         # targets chosen automatically: where the agent simulated on its last day
                targets = [(r[0], int(r[1]), r[2]) for r in conn.execute(
                    "SELECT region, delay, universe FROM agent_candidates WHERE sim_day = (SELECT MAX(sim_day) FROM "
                    "agent_candidates) GROUP BY 1, 2, 3 ORDER BY COUNT(*) DESC LIMIT 3")]
            lists = sched.get("free_lists") or {}
            since = next((v.get("trusted_since") for v in lists.values() if isinstance(v, dict) and v.get("trusted_since")), None)
            min_cov = float(get_path(cfg, "explorer.min_field_coverage", get_path(cfg, "scope.min_field_coverage", 0.5)))
            hit = float(get_path(cfg, "explorer.hit_score", get_path(cfg, "search.expand_min_score", 0.45)))
            offset = float(get_path(cfg, "quota.day_utc_offset_hours", -5))
            today = (datetime.now(timezone.utc) + timedelta(hours=offset)).date().isoformat()
            first_day = (date.fromisoformat(today) - timedelta(days=13)).isoformat()

            def rows(sql: str, *args: Any) -> list[dict[str, Any]]:
                try:
                    return [dict(r) for r in conn.execute(sql, args)]
                except sqlite3.OperationalError:      # tables and columns of migration 021 not there yet
                    return []

            def cover() -> list[dict[str, Any]]:
                try:
                    return coverage_report(conn, targets, min_cov, since)
                except sqlite3.OperationalError:
                    return []

            days = self.cached("explore_days", 60, lambda: rows(
                "SELECT sim_day AS day, SUM(status = 'done' AND free = 0) AS counted, SUM(status = 'done' AND free = 1) AS free, "
                "SUM(status = 'failed') AS failed, SUM(status = 'done' AND lane = 'explore') AS first_looks, "
                "SUM(status = 'done' AND lane = 'explore' AND ABS(COALESCE(score, 0)) >= ?) AS signals "
                "FROM agent_candidates WHERE sim_day >= ? GROUP BY 1 ORDER BY 1 DESC", hit, first_day))
            new_fields = {r["day"]: r["n"] for r in self.cached("explore_new", 60, lambda: rows(
                "SELECT substr(datetime(first_at, ?), 1, 10) AS day, COUNT(*) AS n FROM field_coverage "
                "WHERE first_at >= ? GROUP BY 1", f"{offset:+g} hours", first_day))}
            return {
                "today": today, "hit_score": hit,
                "agent": {"alive": beat.get("alive"), "status": beat.get("status"), "reports": "scheduler" in beat},
                "quota": beat.get("quota_book") or {}, "scheduler": sched, "explorer": beat.get("explorer") or {},
                "errors": beat.get("errors") or {}, "memory": beat.get("memory") or {},
                "limit_setting": int(get_path(cfg, "quota.simulations_per_day", 5000)),
                "batch_size": int(get_path(cfg, "simulation.batch_size", 10)),
                "free_unverified_per_day": int(get_path(cfg, "quota.free_unverified_per_day", 1000)),
                "free_checked_by_me": bool(get_path(cfg, "quota.free_checked_by_me", False)),
                "coverage": self.cached(f"coverage:{since}:{targets}", 120, cover),
                "days": [{**d, "new_fields": new_fields.get(d["day"], 0)} for d in days],
                "signals": rows(
                    "SELECT alpha_id, field_id, dataset_id, universe, expression, score, sharpe, turnover, free, verdict, "
                    "finished_at FROM agent_candidates WHERE lane = 'explore' AND status = 'done' "
                    "AND ABS(COALESCE(score, 0)) >= ? ORDER BY finished_at DESC LIMIT 30", hit),
                "rules": rows("SELECT kind, key, tried, failed, reason FROM error_rules WHERE active = 1 "
                              "ORDER BY failed DESC LIMIT 40"),
                "fixes": self.cached(f"fixes:{targets}", 120, lambda: self._fix_record(conn, cfg, targets, today)),
                "fix_notes": (beat.get("fixes") or {}).get("not_fixed") or {},
                "field_caps": {"per_day": int(get_path(cfg, "diversity.max_sims_per_field_per_day", 12)),
                               "ever": int(get_path(cfg, "diversity.max_sims_per_field_ever", 40))},
                "top_fields": rows(
                    "SELECT field_id, dataset_id, COUNT(*) AS n, SUM(stage = 'fix') AS fixes, SUM(fails = '' AND status = 'done') AS passed "
                    "FROM agent_candidates WHERE sim_day = ? AND field_id IS NOT NULL AND status != 'cancelled' "
                    "GROUP BY 1, 2 ORDER BY 3 DESC LIMIT 8", today),
                "fields_today": (rows("SELECT COUNT(DISTINCT field_id) AS n FROM agent_candidates WHERE sim_day = ? "
                                      "AND field_id IS NOT NULL AND status != 'cancelled'", today) or [{"n": 0}])[0]["n"],
                # the AI team, the value rule and the sign flips (migration 023; empty until the agent runs on it)
                "team": beat.get("team") or {}, "loop": beat.get("loop") or {}, "quality": beat.get("quality") or {},
                "team_setting": bool(get_path(cfg, "team.enabled", False)),
                "flip_at": float(get_path(cfg, "search.flip_min_sharpe", 1.0)),
                "team_runs": rows("SELECT role, ts, provider, model, ok, proposed, accepted, seconds, note FROM ai_runs "
                                  "ORDER BY run_id DESC LIMIT 10"),
                "forms": self.cached("ai_forms", 120, lambda: rows(
                    "SELECT t.name, t.template, t.kind, t.status, t.reason, COALESCE(u.looks, 0) AS looks, COALESCE(u.signals, 0) AS signals "
                    "FROM ai_templates t LEFT JOIN (SELECT pattern, COUNT(*) AS looks, SUM(ABS(COALESCE(score, 0)) >= ?) AS signals "
                    "FROM agent_candidates WHERE lane = 'explore' AND status = 'done' AND pattern IN (SELECT template FROM ai_templates) "
                    "GROUP BY pattern) u ON u.pattern = t.template ORDER BY (t.status = 'kept') DESC, (t.status = 'trial') DESC, "
                    "t.created_at DESC LIMIT 24", hit)),
                "notes": self.cached("ai_notes", 120, lambda: rows(
                    "SELECT CAST(ROUND(rating * 3) AS INTEGER) AS rating, COUNT(*) AS n FROM ai_notes GROUP BY 1 ORDER BY 1 DESC")),
                # Does the scout earn its calls? Fields with a finished first look since its first note: how many showed
                # a signal among its picks (rated 2 or 3), among those it rated lower, and among those it never saw.
                "scout_record": self.cached("scout_record", 300, lambda: rows(
                    "SELECT CASE WHEN n.rating IS NULL THEN 'unrated' WHEN n.rating >= 0.6 THEN 'picked' ELSE 'low' END AS kind, "
                    "COUNT(*) AS fields, SUM(k.best >= ?) AS signals FROM (SELECT region, delay, field_id, MAX(ABS(score)) AS best "
                    "FROM agent_candidates WHERE lane = 'explore' AND status = 'done' AND score IS NOT NULL AND field_id IS NOT NULL "
                    "AND created_at >= (SELECT MIN(created_at) FROM ai_notes) GROUP BY 1, 2, 3) k "
                    "LEFT JOIN ai_notes n ON n.region = k.region AND n.delay = k.delay AND n.field_id = k.field_id GROUP BY 1", hit)),
                "flips": self.cached("flips", 60, lambda: (rows(
                    "SELECT SUM(status = 'done') AS done, SUM(status IN ('queued', 'running')) AS waiting, "
                    "SUM(status = 'done' AND sharpe >= 1) AS strong, SUM(status = 'done' AND sharpe >= 1 AND COALESCE(fails, '') = '') AS passed, "
                    "SUM(status = 'done' AND sim_day = ?) AS today FROM agent_candidates WHERE lane = 'flip'", today) or [{}])[0]),
                "negatives_left": (rows("SELECT COUNT(*) AS n FROM agent_candidates WHERE sharpe < 0 AND status = 'done' "
                                        "AND flipped IS NULL AND sharpe <= ?", -abs(float(get_path(cfg, "search.flip_min_sharpe", 1.0))))
                                   or [{"n": None}])[0]["n"],
                "thin": self.cached("thin", 60, lambda: (rows(
                    "SELECT COUNT(*) AS total, SUM(sim_day = ?) AS today FROM agent_candidates WHERE verdict = 'thin'", today) or [{}])[0]),
            }
        finally:
            conn.close()

    @staticmethod
    def _fix_record(conn: sqlite3.Connection, cfg: dict[str, Any], targets: list[tuple[str, int, str]], today: str) -> list[dict[str, Any]]:
        """What each single-change fix of a region playbook did to each gate, and whether the agent still uses it."""
        from vault.agent import regions
        out: list[dict[str, Any]] = []
        if not get_path(cfg, "playbooks.enabled", True):
            return out
        listed = [str(r).upper() for r in (get_path(cfg, "playbooks.regions", ["ASI"]) or [])]
        for region, delay in sorted({(t[0], t[1]) for t in targets}):
            profile = regions.load(region, delay) if region.upper() in listed else None
            if not profile:
                continue
            budget = regions.repair_budget(profile)
            since = (date.fromisoformat(today) - timedelta(days=float(budget["window_days"]))).isoformat()
            try:
                record = regions.repair_record(conn, region, delay, since)
            except sqlite3.OperationalError:
                continue
            for (gate, fix), entry in record.items():
                gains = sorted(entry["gains"])
                out.append({"region": region, "gate": gate, "fix": fix, "tries": entry["tries"], "fixed": entry["fixed"],
                            "gain": round(gains[len(gains) // 2], 3) if gains else None,
                            "used": regions.recipe_rate(entry, None, budget) is not None,
                            "judged": entry["tries"] >= int(budget["min_tries"])})
        return sorted(out, key=lambda r: (r["region"], r["gate"], -r["tries"]))

    @staticmethod
    def _cand_filters(region: str | None, category: str | None, q: str | None) -> tuple[str, list[Any]]:
        """The Alphas tab's own filters: region, data category of the alpha's data set, and a search text that is
        looked for in the expression, the field, the data set and the alpha id."""
        sql, args = "", []
        if region:
            sql += " AND region = ?"
            args.append(region.upper())
        if category:
            sql += " AND dataset_id IN (SELECT dataset_id FROM datasets WHERE category_id = ?)"
            args.append(category)
        if q and q.strip():
            text = "%" + q.strip().lower().replace("%", "").replace("_", "\\_") + "%"
            sql += (" AND (LOWER(expression) LIKE ? ESCAPE '\\' OR LOWER(COALESCE(field_id, '')) LIKE ? ESCAPE '\\' "
                    "OR LOWER(COALESCE(dataset_id, '')) LIKE ? ESCAPE '\\' OR LOWER(COALESCE(alpha_id, '')) LIKE ? ESCAPE '\\')")
            args += [text] * 4
        return sql, args

    def candidates(self, view: str, limit: int, region: str | None = None, category: str | None = None,
                   q: str | None = None, sort: str | None = None, cap: int = 500) -> dict[str, Any]:
        where, args = VIEWS.get(view, VIEWS["ready"]), []
        conn = self.conn()
        try:
            if view == "tagged":       # the tags of properties.gate_tags (config/agent.yaml)
                rules = get_path(load_agent_config(conn, self.settings.root), "properties.gate_tags", []) or []
                args = [f",{r['tag']}," for r in rules if isinstance(r, dict) and r.get("tag")]
                where = where.format(tags="".join(" OR instr(',' || COALESCE(tags_set, '') || ',', ?) > 0" for _ in args))
            extra, extra_args = self._cand_filters(region, category, q)
            order = SORTS.get(sort or "", ORDER.get(view, "finished_at DESC"))
            rows = [dict(r) for r in conn.execute(
                f"""SELECT cand_id, parent_id, alpha_id, stage, status, verdict, idea_id, region, delay, universe, dataset_id,
                           field_id, expression, settings_json, sharpe, fitness, turnover, returns, drawdown, score,
                           fails, self_corr, self_corr_with, error, round, finished_at, train_sharpe, test_sharpe, margin,
                           dsr, exp_retention, guard_json, region_json, tags_set, props_status, {CATEGORY_SQL} AS category
                    FROM agent_candidates WHERE ({where}){extra} ORDER BY {order} LIMIT ?""",
                (*args, *extra_args, max(1, min(limit, cap))))]
            total = conn.execute(f"SELECT COUNT(*) FROM agent_candidates WHERE ({where}){extra}", (*args, *extra_args)).fetchone()[0]
            counts = {v: conn.execute(f"SELECT COUNT(*) FROM agent_candidates WHERE ({VIEWS[v]}){extra}", extra_args).fetchone()[0]
                      for v in COUNTED}
            # what the two filters can be set to: the regions and data categories of finished alphas
            regions_ = [r[0] for r in conn.execute(
                "SELECT region FROM agent_candidates WHERE status = 'done' AND region IS NOT NULL GROUP BY region ORDER BY region")]
            categories = [r[0] for r in conn.execute(
                "SELECT DISTINCT d.category_id FROM datasets d WHERE d.category_id IS NOT NULL AND d.dataset_id IN "
                "(SELECT dataset_id FROM agent_candidates WHERE status = 'done' GROUP BY dataset_id) ORDER BY 1")]
            states = self._corr_states(conn, [r["alpha_id"] for r in rows if r["alpha_id"]])
            checked = self._robust_states(conn, [r["alpha_id"] for r in rows if r["alpha_id"]])
            tests, originals = self._universe_tests(conn, rows)
            for row in rows:
                row["corr_state"] = states.get(row["alpha_id"])
                row["robust"] = checked.get(row["alpha_id"])
                row["tests"] = tests.get(row["cand_id"], [])
                row["parent_alpha"] = None
                if row["stage"] == "universe":       # the original: a candidate, or an alpha named by id ("test of <id>")
                    named = (row["idea_id"] or "")[8:] if (row["idea_id"] or "").startswith("test of ") else None
                    row["parent_alpha"] = originals.get(row["parent_id"]) or named
                settings = json.loads(row.pop("settings_json") or "{}")
                row["settings"] = {k: settings.get(k) for k in ("neutralization", "decay", "truncation")}
                row["guard"] = json.loads(row.pop("guard_json") or "{}")
                row["gates"] = json.loads(row.pop("region_json") or "null")
                row["tags"] = [t for t in (row.pop("tags_set") or "").split(",") if t]
                row["max_trade"] = settings.get("maxTrade")
                row["url"] = BRAIN_ALPHA_URL + row["alpha_id"] if row["alpha_id"] else None
                row["all_pass"] = bool(row["status"] == "done" and row["fails"] == "" and row["sharpe"] is not None
                                       and row["verdict"] != "neighbour")
            return {"view": view, "rows": rows, "total": total, "counts": counts, "regions": regions_,
                    "categories": categories, "sort": sort if sort in SORTS else ""}
        finally:
            conn.close()

    def report(self, days: int = 1) -> dict[str, Any]:
        """The agent's report for the last days (Alphas tab: Report). Counts of this vault only; no platform call."""
        from vault.agent import reporter

        conn = self.conn()
        try:
            offset = float(get_path(load_agent_config(conn, self.settings.root), "quota.day_utc_offset_hours", -5))
            today = (datetime.now(timezone.utc) + timedelta(hours=offset)).date().isoformat()
            out = reporter.build(conn, today, days)
            for row in out["best"]:
                row["url"] = BRAIN_ALPHA_URL + row["alpha_id"] if row["alpha_id"] else None
            out["markdown"] = reporter.markdown(out)
            return out
        finally:
            conn.close()

    CSV_COLUMNS = ("alpha_id", "region", "delay", "universe", "category", "dataset_id", "field_id", "sharpe", "fitness",
                   "turnover", "returns", "drawdown", "margin", "train_sharpe", "test_sharpe", "score", "self_corr",
                   "verdict", "fails", "stage", "tags", "finished_at", "expression")

    def candidates_csv(self, view: str, **filters: Any) -> str:
        """The rows of an Alphas view as CSV (the tab's Export button): a file for a spreadsheet or another tool."""
        import csv
        import io

        out = io.StringIO()
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(self.CSV_COLUMNS)
        for row in self.candidates(view, 20_000, cap=20_000, **filters)["rows"]:
            writer.writerow([",".join(row["tags"]) if c == "tags" else ("" if row.get(c) is None else row.get(c))
                             for c in self.CSV_COLUMNS])
        return out.getvalue()

    def _universe_tests(self, conn: sqlite3.Connection, rows: list[dict[str, Any]]) -> tuple[dict[int, list], dict[int, str]]:
        """For the listed candidates: their runs in my testing universes, and (for a run that is itself such a
        test) the alpha id of the original."""
        tests: dict[int, list[dict[str, Any]]] = {}
        originals: dict[int, str] = {}
        ids = [r["cand_id"] for r in rows]
        parents = sorted({r["parent_id"] for r in rows if r["stage"] == "universe" and r["parent_id"]})
        if ids:
            marks = ", ".join("?" for _ in ids)
            for t in conn.execute(
                    f"SELECT parent_id, universe, status, verdict, sharpe, fitness, alpha_id, fails FROM agent_candidates "
                    f"WHERE stage = 'universe' AND status != 'cancelled' AND parent_id IN ({marks}) ORDER BY universe", ids):
                tests.setdefault(t["parent_id"], []).append({k: t[k] for k in t.keys() if k != "parent_id"})
        if parents:
            marks = ", ".join("?" for _ in parents)
            originals = {r[0]: r[1] for r in conn.execute(
                f"SELECT cand_id, alpha_id FROM agent_candidates WHERE cand_id IN ({marks})", parents)}
        return tests, originals

    def request_universe_tests(self, text: str) -> dict[str, Any]:
        """Queue my own alphas (by id) for a run in the testing universes. The agent does it; nothing is simulated here."""
        ids = list(dict.fromkeys(re.findall(r"\b[A-Za-z0-9]{4,12}\b", text or "")))[:40]
        if not ids:
            return {"ok": False, "message": "Type one or more alpha ids, for example AbC12dEf XyZ98wVu."}
        conn = self.conn()
        try:
            targets = get_path(load_agent_config(conn, self.settings.root), "scope.targets", "auto")
            if not isinstance(targets, list) or not any(t.get("test_universes") for t in targets if isinstance(t, dict)):
                return {"ok": False, "message": "Tick at least one universe under “Also test in” and save the focus first."}
            marks = ", ".join("?" for _ in ids)
            known = {r[0] for r in conn.execute(
                f"SELECT alpha_id FROM alphas WHERE type = 'REGULAR' AND alpha_id IN ({marks})", ids)}
            missing = [a for a in ids if a not in known]
            mine = [a for a in ids if a in known]
            if not mine:
                return {"ok": False, "message": f"Not in the vault: {', '.join(missing)}. Press Sync alphas, then ask again."}
            row = conn.execute("SELECT value FROM agent_state WHERE key = 'universe_requests'").fetchone()
            try:
                waiting = json.loads(row[0]) if row and row[0] else []
            except ValueError:
                waiting = []
            self._set(conn, "universe_requests", json.dumps(list(dict.fromkeys([*waiting, *mine]))))
            alive = self.heartbeat(conn)["alive"]
            return {"ok": True, "message": f"{len(mine)} alpha(s) will be simulated in the ticked testing universes of their region"
                                           + (f"; not in the vault: {', '.join(missing)}" if missing else "")
                                           + ("." if alive else ". Start the agent to run them.")
                                           + " Results: Pipeline, “Tests in my other universes”."}
        finally:
            conn.close()

    def ideas(self) -> dict[str, Any]:
        conn = self.conn()
        try:
            marks = ", ".join(f"'{v}'" for v in GOOD)
            rows = [dict(r) for r in conn.execute(
                f"""SELECT i.idea_id, i.kind, i.source, i.template, i.hypothesis, i.enabled,
                           COUNT(c.cand_id) AS simulated, COALESCE(SUM(c.verdict IN ({marks})), 0) AS signal,
                           COALESCE(SUM(c.verdict IN {PASSED}), 0) AS passing,
                           COALESCE(SUM(c.verdict = 'ready'), 0) AS ready, ROUND(MAX(c.score), 2) AS best
                    FROM agent_ideas i LEFT JOIN agent_candidates c ON c.idea_id = i.idea_id AND c.status = 'done'
                    GROUP BY i.idea_id ORDER BY i.kind, signal DESC, simulated DESC""")]
            arms = [dict(r) for r in conn.execute(
                """SELECT a.region, a.delay, a.universe, a.dataset_id, d.name, d.category_id, a.pulls, a.wins, a.exhausted
                   FROM agent_arms a LEFT JOIN datasets d ON d.dataset_id = a.dataset_id AND d.region = a.region
                        AND d.delay = a.delay AND d.universe = a.universe
                   WHERE a.pulls > 0 ORDER BY a.wins DESC, a.pulls DESC LIMIT 60""")]
            return {"ideas": rows, "datasets": arms}
        finally:
            conn.close()

    def research(self) -> dict[str, Any]:
        conn = self.conn()
        try:
            sessions = [dict(r) for r in conn.execute(
                """SELECT s.session_id, s.region, s.universe, s.delay, s.dataset_id, d.name, d.category_id, s.status, s.round,
                          s.why, s.thesis, s.summary, s.created_at, s.planner
                   FROM research_sessions s LEFT JOIN datasets d ON d.dataset_id = s.dataset_id AND d.region = s.region
                        AND d.delay = s.delay AND d.universe = s.universe
                   ORDER BY s.session_id DESC LIMIT 25""")]
            for session in sessions:
                session["hypotheses"] = [dict(r) for r in conn.execute(
                    """SELECT h.hyp_id, h.title, h.mechanism, h.expected_sign, h.refute_if, h.status, h.note,
                              COUNT(c.cand_id) AS simulations, ROUND(MAX(c.score), 2) AS best,
                              COALESCE(SUM(c.verdict IN ('passing', 'checking', 'ready', 'unverified', 'robust_test')), 0) AS finalists,
                              COALESCE(SUM(c.verdict IN ('overfit', 'fragile', 'unstable')), 0) AS guarded
                       FROM hypotheses h LEFT JOIN agent_candidates c ON c.hyp_id = h.hyp_id AND c.status = 'done'
                       WHERE h.session_id = ? GROUP BY h.hyp_id ORDER BY h.hyp_id""", (session["session_id"],))]
            lessons = [dict(r) for r in conn.execute(
                "SELECT created_at, dataset_id, category, region, tags, text, confidence, support, contra, retired FROM lessons "
                "ORDER BY retired, lesson_id DESC LIMIT 40")]
            cards = [dict(r) for r in conn.execute(
                "SELECT dataset_id, prior, mechanism, horizon, skip, reason FROM dataset_cards "
                "ORDER BY skip, prior DESC LIMIT 60")]
            calls = [dict(r) for r in conn.execute(
                "SELECT day, COALESCE(provider, 'claude') AS provider, COUNT(*) AS calls, SUM(ok) AS ok, SUM(input_tokens) AS tokens_in, "
                "SUM(output_tokens) AS tokens_out FROM llm_calls GROUP BY 1, 2 ORDER BY day DESC, calls DESC LIMIT 20")]
            last_error = conn.execute("SELECT ts, error FROM llm_calls WHERE ok = 0 ORDER BY call_id DESC LIMIT 1").fetchone()
            try:
                asked = directions.view(conn)
                names = {d["direction_id"]: d["text"] for d in asked}
                for session, row in zip(sessions, conn.execute(
                        f"SELECT direction_id FROM research_sessions WHERE session_id IN ({', '.join('?' for _ in sessions) or 'NULL'}) "
                        "ORDER BY session_id DESC", [x["session_id"] for x in sessions]).fetchall()):
                    session["direction"] = names.get(row[0])
            except sqlite3.OperationalError:
                asked = None
            return {"sessions": sessions, "lessons": lessons, "datasets": cards, "calls": calls,
                    "last_error": dict(last_error) if last_error else None, "providers": self.providers(conn),
                    "claude_offer": self.claude_offer(load_agent_config(conn, self.settings.root)),
                    "focus": self.focus_view(conn), "directions": asked}
        finally:
            conn.close()

    def providers(self, conn: sqlite3.Connection) -> list[dict[str, Any]]:
        """The LLM chain: what is configured here, plus live state from the running agent."""
        cfg = load_agent_config(conn, self.settings.root)
        live = {p["name"]: p for p in ((self.heartbeat(conn).get("research") or {}).get("providers") or [])}
        out = []
        for provider in build_chain(get_path(cfg, "research", {}) or {}, env_file=self.settings.root / ".env").providers:
            state = live.get(provider.name, {})
            out.append({"name": provider.name, "kind": provider.kind, "configured": provider.available(),
                        "detail": state.get("detail") or provider.describe(),
                        "state": state.get("state") or ("ready" if provider.available() else "needs setup"),
                        "cooldown_seconds": state.get("cooldown_seconds", 0),
                        "sees_my_alphas": bool(getattr(provider, "share_track_record", False))})
        return out

    # -- LLM providers (Settings tab) -----------------------------------------------------------

    def env_file(self) -> Path:
        return self.settings.root / ".env"

    def providers_view(self) -> dict[str, Any]:
        conn = self.conn()
        try:
            cfg = load_agent_config(conn, self.settings.root)
            listed = default_providers(get_path(cfg, "research", {}) or {})
            claude_ok = claude_cli_allowed(get_path(cfg, "research", {}) or {})
            live = {p["name"]: p for p in ((self.heartbeat(conn).get("research") or {}).get("providers") or [])}
            used = dict(conn.execute("SELECT COALESCE(provider, 'claude'), COUNT(*) FROM llm_calls WHERE ok = 1 AND day = "
                                     "(SELECT MAX(day) FROM llm_calls) GROUP BY 1").fetchall())
            overridden = "research.providers" in load_overrides(conn)
        finally:
            conn.close()
        keys = env_file_values(self.env_file())
        have = lambda n: bool(n and (keys.get(n) or os.environ.get(n)))  # noqa: E731
        rows = []
        for item in listed:
            name = str(item.get("name"))
            kind = provider_kind(item)
            preset = PRESETS.get(str(item.get("preset") or name), {})
            key_env = item.get("key_env", preset.get("key_env", "")) if kind != "claude_cli" else ""
            value = (keys.get(key_env) or os.environ.get(key_env)) if key_env else None
            state = live.get(name, {})
            base_url = item.get("base_url") or preset.get("base_url") or ""
            rows.append({"name": name, "type": kind, "enabled": item.get("enabled", True) is not False,
                         "base_url": base_url, "preset": name in PRESETS,
                         "needs": [{"env": n, "set": have(n)} for n in url_slots(base_url)] if kind != "claude_cli" else [],
                         "key_env": key_env, "key_url": preset.get("key_url", ""), "key": key_hint(value),
                         "key_in_file": bool(key_env and keys.get(key_env)),
                         "models": item.get("models") or (dict(preset.get("models") or {}) if kind == "anthropic" else {}
                                                          if kind != "claude_cli" else {
                             "plan": get_path(cfg, "research.plan_model", "sonnet"),
                             "review": get_path(cfg, "research.review_model", "sonnet"),
                             "triage": get_path(cfg, "research.triage_model", "haiku")}),
                         "share_track_record": bool(item.get("share_track_record", kind == "claude_cli")),
                         "max_calls_per_day": item.get("max_calls_per_day"), "calls_today": used.get(name, 0),
                         "state": state.get("state"), "detail": state.get("detail"),
                         "cooldown_seconds": state.get("cooldown_seconds", 0)})
            if kind == "claude_cli":      # is the program there at all? (whether it is signed in shows at "Test")
                rows[-1]["cli_found"] = bool(find_cli(str(get_path(cfg, "research.cli_path", "") or "")))
        names = {r["name"] for r in rows}
        presets = [{"name": n, "key_env": p.get("key_env", ""), "key_url": p.get("key_url", ""), "base_url": p["base_url"],
                    "free": n in FREE_PRESETS, "needs": [{"env": e, "set": have(e)} for e in url_slots(p["base_url"])]}
                   for n, p in PRESETS.items() if n not in names]
        free = [{"name": n, "key_url": PRESETS[n].get("key_url", ""), "listed": n in names}
                for n in FREE_PRESETS if PRESETS[n].get("key_env")]
        if "claude" not in names and claude_ok:
            presets.insert(0, {"name": "claude", "key_env": "", "key_url": "", "base_url": "Claude Code CLI, your own Claude login",
                               "cli_found": bool(find_cli(str(get_path(cfg, "research.cli_path", "") or "")))})
        def ready(preset: str | None) -> bool:      # every .env value the preset needs is there
            p = PRESETS.get(preset or "")
            return bool(p) and (not p.get("key_env") or have(p["key_env"])) and all(have(n) for n in url_slots(p["base_url"]))
        catalog = {"checked": free_tier.CHECKED, "tools": free_tier.TOOLS,
                   "providers": [{**p, "listed": p["preset"] in names, "ready": ready(p["preset"])} for p in free_tier.PROVIDERS]}
        return {"providers": rows, "presets": presets, "free": free, "catalog": catalog, "claude_models": CLAUDE_MODELS,
                "env_file": str(self.env_file()), "overridden": overridden}

    def claude_offer(self, cfg: dict[str, Any]) -> dict[str, Any] | None:
        """The Claude Code CLI can be added and is not in the provider list: None otherwise."""
        research = get_path(cfg, "research", {}) or {}
        if not claude_cli_allowed(research):
            return None
        if any(isinstance(p, dict) and (p.get("type") == "claude_cli" or (not p.get("type") and p.get("name") == "claude"))
               for p in default_providers(research)):
            return None
        return {"cli_found": bool(find_cli(str(get_path(cfg, "research.cli_path", "") or "")))}

    def add_claude(self) -> dict[str, Any]:
        """One press: the Claude Code CLI becomes the first provider, and the list is saved."""
        view = self.providers_view()
        if any(p["type"] == "claude_cli" for p in view["providers"]):
            return {"ok": True, "message": "The Claude Code CLI is in the provider list already (Settings: LLM providers)."}
        if not any(p["name"] == "claude" for p in view["presets"]):
            return {"ok": False, "message": "The Claude Code CLI is switched off in config/agent.yaml (research.claude_cli: false)."}
        found = bool(next(p for p in view["presets"] if p["name"] == "claude").get("cli_found"))
        first = {"name": "claude", "type": "claude_cli", "enabled": True, "share_track_record": True}
        saved = self.save_providers([first, *view["providers"]])
        if not saved.get("ok"):
            return saved
        return {"ok": True, "message": "The Claude Code CLI is now the first provider: it answers before the others. "
                + ("It uses your own Claude login; press Test on its row (Settings: LLM providers) to check it. "
                   if found else
                   "The program was not found on this computer yet: install Claude Code, sign in once with "
                   "`claude auth login`, then press Test on its row. Until then the next provider answers. ")
                + "A running agent switches within a few seconds."}

    def save_providers(self, items: list[dict[str, Any]] | None) -> dict[str, Any]:
        conn = self.conn()
        try:
            overrides = load_overrides(conn)
            if items is None:
                overrides.pop("research.providers", None)
                self._set(conn, "overrides", json.dumps(overrides))
                return {"ok": True, "message": "Providers reset to config/agent.yaml."}
            clean, seen = [], set()
            for item in items:
                name = str(item.get("name") or "").strip().lower()
                if not re.match(r"^[a-z][a-z0-9_-]{1,30}$", name) or name in seen:
                    raise ValueError(f"Provider name {name!r} is invalid or used twice")
                seen.add(name)
                kind = "claude_cli" if (item.get("type") == "claude_cli" or name == "claude") else "openai_compat"
                if kind == "openai_compat" and PRESETS.get(name, {}).get("type") == "anthropic":
                    kind = "anthropic"            # Claude with an API key: only as the preset, the host is not editable
                out: dict[str, Any] = {"name": name, "type": kind, "enabled": bool(item.get("enabled", True))}
                models = {k: str(v).strip() for k, v in (item.get("models") or {}).items()
                          if k in ("plan", "review", "triage", "default") and str(v or "").strip()}
                if any(len(v) > 120 or not re.match(r"^[\w./:@~+-]+$", v) for v in models.values()):
                    raise ValueError(f"{name}: a model name has characters that are not allowed")
                if models:
                    out["models"] = models
                if kind == "openai_compat" and name not in PRESETS:
                    base = str(item.get("base_url") or "").strip()
                    if not re.match(r"^(https://[\w.-]+(:\d+)?|http://(127\.0\.0\.1|localhost)(:\d+)?)(/[\w./-]*)?$", base):
                        raise ValueError(f"{name}: base URL must be https://..., or http://localhost for a local server")
                    out["base_url"] = base
                    key_env = str(item.get("key_env") or "").strip()
                    if key_env and not re.match(r"^[A-Z][A-Z0-9_]{2,60}$", key_env):
                        raise ValueError(f"{name}: key name must look like MY_API_KEY")
                    out["key_env"] = key_env
                out["share_track_record"] = bool(item.get("share_track_record", kind == "claude_cli"))
                cap = item.get("max_calls_per_day")
                if cap not in (None, ""):
                    cap = int(cap)
                    if not 0 <= cap <= 5000:
                        raise ValueError(f"{name}: daily cap must be between 0 and 5000")
                    out["max_calls_per_day"] = cap
                clean.append(out)
            if not clean:
                raise ValueError("Keep at least one provider (the offline playbook still works without any)")
            overrides["research.providers"] = clean
            self._set(conn, "overrides", json.dumps(overrides))
            return {"ok": True, "message": "Providers saved. A running agent switches within a few seconds."}
        finally:
            conn.close()

    def save_key(self, name: str, value: str | None) -> dict[str, Any]:
        write_env_key(name, value, self.env_file())
        return {"ok": True, "message": (f"{name} saved to .env (git-ignored). It is not shown again." if value
                                        else f"{name} removed from .env.")}

    def _provider(self, name: str):
        conn = self.conn()
        try:
            cfg = load_agent_config(conn, self.settings.root)
        finally:
            conn.close()
        chain = build_chain(get_path(cfg, "research", {}) or {}, env_file=self.env_file())
        match = next((p for p in chain.providers if p.name == name), None)
        if match is None:
            raise ValueError(f"{name} is not an enabled provider. Save the provider list first.")
        return match

    def provider_models(self, name: str) -> dict[str, Any]:
        provider = self._provider(name)
        if provider.kind == "claude_cli":
            return {"ok": True, "models": CLAUDE_MODELS, "auto": None}
        try:
            return {"ok": True, "models": provider.list_models(), "auto": provider.pick_model()}
        except LLMError as exc:
            return {"ok": False, "message": str(exc)}

    def provider_test(self, name: str) -> dict[str, Any]:
        provider = self._provider(name)
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}
        try:
            reply = provider.ask_json("You output only JSON.", 'Reply with {"ok": true}.', schema, "triage")
        except LLMError as exc:
            return {"ok": False, "message": f"{name}: {exc}"}
        return {"ok": True, "message": f"{name} answered in {reply.duration_ms / 1000:.1f} s with model {reply.model}."}

    # -- lanes, learning ------------------------------------------------------------------------

    def lanes_view(self, conn: sqlite3.Connection, cfg: dict[str, Any], today: str) -> dict[str, Any]:
        quota = int(get_path(cfg, "quota.simulations_per_day", 5000))
        bar = float(get_path(cfg, "style.good_score", 1.0))
        rows = [dict(r) for r in conn.execute(
            "SELECT COALESCE(lane, 'template') AS lane, COUNT(*) AS simulated, SUM(status = 'done') AS done, "
            "SUM(status IN ('queued', 'running')) AS waiting, AVG(predicted) AS predicted, "
            "AVG(CASE WHEN status = 'done' THEN (score >= ?) END) AS actual FROM agent_candidates "
            "WHERE sim_day = ? OR (status = 'queued' AND sim_day IS NULL) GROUP BY 1 ORDER BY 2 DESC", (bar, today))]
        row = conn.execute("SELECT value, updated_at FROM agent_state WHERE key = 'style_built'").fetchone()
        style = json.loads(row[0]) if row else None
        if style:
            style["built_at"] = row[1]
        learn = conn.execute("SELECT value FROM agent_state WHERE key = 'learn_started'").fetchone()
        submitted = self.cached("submitted", 120, lambda: [dict(r) for r in conn.execute(
            """SELECT c.alpha_id, c.region, c.lane, c.sharpe, a.date_submitted, a.os_is_sharpe_ratio AS os_kept
               FROM agent_candidates c JOIN alphas a ON a.alpha_id = c.alpha_id WHERE a.date_submitted IS NOT NULL
               ORDER BY a.date_submitted DESC LIMIT 20""")])
        local = datetime.now(timezone.utc) + timedelta(hours=float(get_path(cfg, "quota.day_utc_offset_hours", -5)))
        elapsed = (local.hour * 3600 + local.minute * 60 + local.second) / 86400.0
        return {"quota": quota, "research_share": float(get_path(cfg, "lanes.research_share", 0.35)), "bar": bar,
                "expected_by_now": round(quota * elapsed), "day_elapsed": round(elapsed, 3),
                "lanes": rows, "style": style, "learn_started": learn[0] if learn else None, "submitted": submitted}

    def start_learn(self) -> dict[str, Any]:
        logs = self.settings.logs_dir
        logs.mkdir(parents=True, exist_ok=True)
        flags = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW) if os.name == "nt" else 0
        with open(logs / "learn.log", "a", encoding="utf-8") as out:
            subprocess.Popen([sys.executable, "-m", "vault.cli", "learn", "--background"], cwd=str(self.settings.root),
                             stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=flags)
        conn = self.conn()
        try:
            self._set(conn, "learn_started", datetime.now(timezone.utc).isoformat(timespec="seconds"))
        finally:
            conn.close()
        return {"ok": True, "message": "Learning started: syncing your newest alphas, then rebuilding your style. "
                                       "Takes a few minutes; log in logs/learn.log."}

    def retention(self, conn: sqlite3.Connection) -> RetentionBook:
        """The guard's out-of-sample book. Built once; after 15 minutes it is rebuilt in the background while the
        page keeps the one it has, so opening a tab never waits for it."""
        if self._retention is None:
            self._retention = (time.time(), RetentionBook.build(conn))
        elif time.time() - self._retention[0] > 900 and not self._retention_busy:
            self._retention_busy = True
            threading.Thread(target=self._refresh_retention, daemon=True).start()
        return self._retention[1]

    def _refresh_retention(self) -> None:
        try:
            conn = self.conn()
            try:
                self._retention = (time.time(), RetentionBook.build(conn))
            finally:
                conn.close()
        except sqlite3.Error:
            if self._retention:
                self._retention = (time.time(), self._retention[1])      # keep the old book; try again later
        finally:
            self._retention_busy = False

    def warm(self) -> None:
        """Run once when the dashboard starts: the first visit of a tab then finds its slow parts ready."""
        try:
            conn = self.conn()
            try:
                self.retention(conn)
            finally:
                conn.close()
        except sqlite3.Error:
            pass

    def _neutralizations(self, conn: sqlite3.Connection, kind: str) -> list[dict[str, Any]]:
        """Every neutralization my account can simulate with, with how many of my alphas of that kind use it."""
        regions: dict[str, set[str]] = {}
        for value, region in conn.execute("SELECT value, region FROM settings_options WHERE option = 'neutralization'"):
            regions.setdefault(value, set()).add(region)
        mine = self.cached(f"neutralizations {kind}", 120, lambda: dict(conn.execute(
            "SELECT neutralization, COUNT(*) FROM alphas WHERE type = ? GROUP BY 1", (kind,)).fetchall()))
        return sorted(({"id": n, "mine": mine.get(n, 0), "regions": len(r)} for n, r in regions.items()), key=lambda x: -x["mine"])

    def _clean_neutralizations(self, conn: sqlite3.Connection, value: Any) -> list[str]:
        known = {r[0] for r in conn.execute("SELECT DISTINCT value FROM settings_options WHERE option = 'neutralization'")}
        chosen = [str(n).upper() for n in (value or [])]
        unknown = sorted(set(chosen) - known)
        if unknown:
            raise ValueError(f"Unknown neutralization: {', '.join(unknown)}")
        return sorted(set(chosen))

    def focus_view(self, conn: sqlite3.Connection) -> dict[str, Any]:
        """Regions and data categories that can be researched, with your own record in each."""
        cfg = load_agent_config(conn, self.settings.root)
        book = self.retention(conn)
        try:
            valid = combos(conn)
        except ScopeError:
            valid = []
        mine = self.cached("my targets", 120, lambda: {(r[0], r[1], r[2]): r[3] for r in conn.execute(
            "SELECT region, delay, universe, COUNT(*) FROM alphas WHERE type = 'REGULAR' GROUP BY 1, 2, 3")})
        submitted = self.cached("my submitted", 120, lambda: dict(conn.execute(
            "SELECT region, COUNT(*) FROM alphas WHERE date_submitted IS NOT NULL GROUP BY 1").fetchall()))

        def kept(kind: str, name: str) -> dict[str, Any]:
            bucket = book.buckets.get((kind, name))
            if not book.usable or bucket is None or bucket.n < 5:
                return {"os_kept": None, "os_n": bucket.n if bucket else 0}
            return {"os_kept": round(book.value((kind, name)), 2), "os_n": bucket.n}

        regions: dict[str, dict[str, Any]] = {}
        for combo in valid:
            entry = regions.setdefault(combo.region, {"region": combo.region, "universes": [], "delays": [], "best": None})
            if combo.universe not in entry["universes"]:
                entry["universes"].append(combo.universe)
            if combo.delay not in entry["delays"]:
                entry["delays"].append(combo.delay)
            used = mine.get((combo.region, combo.delay, combo.universe), 0)
            if entry["best"] is None or used > entry["best"][0]:
                entry["best"] = (used, combo.delay, combo.universe)
        region_rows = []
        for entry in regions.values():
            _, delay, universe = entry.pop("best")
            region_rows.append({**entry, "default_delay": delay if 1 not in entry["delays"] or mine.get((entry["region"], delay, universe)) else 1,
                                "default_universe": universe, "submitted": submitted.get(entry["region"], 0),
                                **kept("region", entry["region"])})
        region_rows.sort(key=lambda r: -r["submitted"])
        categories = [{"id": r[0], "name": r[1], "datasets": r[2], **kept("category", r[0])} for r in conn.execute(
            "SELECT category_id, MAX(category_name), COUNT(DISTINCT dataset_id) FROM datasets WHERE category_id IS NOT NULL "
            "GROUP BY 1 ORDER BY 3 DESC")]
        beat = self.heartbeat(conn)
        # the markets I set myself (a list, or my most-used ones): for the under-utilised counts and the programs
        chosen = get_path(cfg, "scope.targets", "auto")
        valid_keys = {(c.region, c.delay, c.universe) for c in valid}
        if isinstance(chosen, list):
            markets = [(str(t.get("region")), int(t.get("delay", 1)), str(t.get("universe"))) for t in chosen]
        else:
            markets = [k for k, _ in sorted(mine.items(), key=lambda kv: -kv[1]) if k in valid_keys][:int(get_path(cfg, "scope.auto_top_n", 4))]
        markets = [m for m in markets if m in valid_keys]

        def flags() -> list[dict[str, Any]]:
            out = []
            for region, delay, universe in markets:
                row = conn.execute("SELECT COUNT(*), SUM(underutilized IS NOT NULL), SUM(underutilized = 1) FROM datafields "
                                   "WHERE region = ? AND delay = ? AND universe = ? AND type IN ('MATRIX', 'VECTOR')",
                                   (region, delay, universe)).fetchone()
                out.append({"region": region, "delay": delay, "universe": universe, "fields": int(row[0] or 0),
                            "known": int(row[1] or 0), "underutilized": int(row[2] or 0)})
            return out

        offset = float(get_path(cfg, "quota.day_utc_offset_hours", -5))
        today = (datetime.now(timezone.utc) + timedelta(hours=offset)).date().isoformat()
        cfg_get = lambda path, default=None: get_path(cfg, path, default)  # noqa: E731
        try:
            under = self.cached(f"under flags {markets}", 300, flags)
            running = self.cached(f"programs {today} {get_path(cfg, 'programs', {})} {markets}", 60,
                                  lambda: programs.view(conn, cfg_get, today, markets))
        except sqlite3.OperationalError:          # a database from before the flag: the dashboard was not restarted yet
            under, running = [], []
        return {"regions": region_rows, "categories": categories, "targets": get_path(cfg, "scope.targets", "auto"),
                "underutilized_only": bool(get_path(cfg, "scope.underutilized_only", False)), "under": under,
                "programs": running, "follow": str(get_path(cfg, "programs.follow", "ask")),
                "themes_enabled": bool(get_path(cfg, "programs.enabled", True)),
                "selected_categories": get_path(cfg, "scope.include_categories", []) or [],
                "neutralizations": self._neutralizations(conn, "REGULAR"),
                "selected_neutralizations": [str(n).upper() for n in (get_path(cfg, "simulation.neutralizations", []) or [])],
                "auto_top_n": get_path(cfg, "scope.auto_top_n", 4), "agent_alive": beat["alive"],
                "book": {"n": book.n, "mean": round(book.mean, 2), "negative": round(book.negative_share, 2)} if book.usable else None}

    def save_focus(self, body: dict[str, Any]) -> dict[str, Any]:
        conn = self.conn()
        try:
            valid = {(c.region, c.delay, c.universe) for c in combos(conn)}
            known = {r[0] for r in conn.execute("SELECT DISTINCT category_id FROM datasets")}
            targets = body.get("targets")
            overrides = load_overrides(conn)
            if targets in (None, "auto", []):
                overrides.pop("scope.targets", None)
            else:
                clean = []
                for item in targets:
                    key = (str(item.get("region")), int(item.get("delay", 1)), str(item.get("universe")))
                    if key not in valid:
                        raise ValueError(f"{key[0]} delay {key[1]} {key[2]} is not a valid combination for your account")
                    entry: dict[str, Any] = {"region": key[0], "delay": key[1], "universe": key[2]}
                    # testing universes: the same alpha is simulated there too (never the primary universe itself)
                    tests = list(dict.fromkeys(str(u) for u in (item.get("test_universes") or []) if str(u) != key[2]))
                    unknown = [u for u in tests if (key[0], key[1], u) not in valid]
                    if unknown:
                        raise ValueError(f"{key[0]} delay {key[1]}: {', '.join(unknown)} is not a universe of your account there")
                    if tests:
                        entry["test_universes"] = tests
                    clean.append(entry)
                if len(clean) > 12:
                    raise ValueError("Choose at most 12 targets")
                overrides["scope.targets"] = clean
            categories = [str(c) for c in (body.get("categories") or [])]
            unknown = sorted(set(categories) - known)
            if unknown:
                raise ValueError(f"Unknown data categories: {', '.join(unknown)}")
            if categories:
                overrides["scope.include_categories"] = categories
            else:
                overrides.pop("scope.include_categories", None)
            if "neutralizations" in body:
                neuts = self._clean_neutralizations(conn, body.get("neutralizations"))
                overrides["simulation.neutralizations"] = neuts      # [] = no restriction (also overrides the file)
            if "underutilized_only" in body:                         # only fields BRAIN marks Underutilized
                overrides["scope.underutilized_only"] = bool(body.get("underutilized_only"))
            self._set(conn, "overrides", json.dumps(overrides))
            self._cache.clear()
            return {"ok": True, "message": "Research focus saved. A running agent switches within a few seconds; "
                                           "simulations already queued outside the focus are cancelled."}
        finally:
            conn.close()

    def program_action(self, body: dict[str, Any]) -> dict[str, Any]:
        """Follow a theme or competition, stop following it, or choose whether new ones are followed by themselves."""
        conn = self.conn()
        try:
            overrides = load_overrides(conn)
            cfg = load_agent_config(conn, self.settings.root)
            if "follow_new" in body:
                overrides["programs.follow"] = "auto" if body.get("follow_new") else "ask"
                message = ("New themes and competitions are followed by themselves from now on, each until its last day."
                           if body.get("follow_new") else
                           "New themes and competitions are only shown from now on: press Follow on the ones you want.")
            else:
                key = str(body.get("key") or "")
                offset = float(get_path(cfg, "quota.day_utc_offset_hours", -5))
                today = (datetime.now(timezone.utc) + timedelta(hours=offset)).date().isoformat()
                found = next((p for p in programs.collect(conn, today) if p.key == key), None)
                if found is None:
                    return {"ok": False, "message": "That theme or competition is not running any more."}
                on = [k for k in (get_path(cfg, "programs.on", []) or []) if k != key]
                off = [k for k in (get_path(cfg, "programs.off", []) or []) if k != key]
                if body.get("follow"):
                    if not found.has_scope() or not found.start or not found.end:
                        return {"ok": False, "message": "Nothing to follow was read for this one: its announcement names no "
                                                        "region, no field rule and no datasets, or its dates could not be read."}
                    on.append(key)
                    message = (f"The agent follows \"{found.title}\" until {found.end} ({programs.describe(found)}), then goes "
                               "back to the focus you set. A running agent switches within a few seconds.")
                else:
                    off.append(key)
                    message = f"The agent does not follow \"{found.title}\". A running agent switches within a few seconds."
                overrides["programs.on"], overrides["programs.off"] = on[-40:], off[-40:]
            self._set(conn, "overrides", json.dumps(overrides))
            self._cache.clear()
            return {"ok": True, "message": message}
        finally:
            conn.close()

    def settings_view(self) -> dict[str, Any]:
        conn = self.conn()
        try:
            base, overrides = load_file(self.settings.root), load_overrides(conn)
            cfg = load_agent_config(conn, self.settings.root)
            items = [{"path": path, "type": kind, "min": lo, "max": hi, "label": label, "help": help_,
                      "value": get_path(cfg, path), "file_value": get_path(base, path), "overridden": path in overrides}
                     for path, (kind, lo, hi, label, help_) in EDITABLE.items()]
            targets = get_path(cfg, "scope.targets", "auto")
            return {"items": items, "targets": targets, "config_file": str(self.settings.root / "config" / "agent.yaml")}
        finally:
            conn.close()

    # -- writes ------------------------------------------------------------------------------

    def save_settings(self, changes: dict[str, Any]) -> dict[str, Any]:
        conn = self.conn()
        try:
            overrides = load_overrides(conn)
            base = load_file(self.settings.root)
            for path, value in changes.items():
                if value is None:                      # reset to the file's value
                    overrides.pop(path, None)
                    continue
                typed = coerce(path, value)
                if typed == get_path(base, path):
                    overrides.pop(path, None)
                else:
                    overrides[path] = typed
            self._set(conn, "overrides", json.dumps(overrides))
            return {"ok": True, "overrides": overrides}
        finally:
            conn.close()

    def _set(self, conn: sqlite3.Connection, key: str, value: str) -> None:
        conn.execute(
            "INSERT INTO agent_state(key, value, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
            (key, value, datetime.now(timezone.utc).isoformat(timespec="seconds")))

    def agent_action(self, action: str) -> dict[str, Any]:
        conn = self.conn()
        try:
            beat = self.heartbeat(conn)
            if action == "start":
                if beat["alive"]:
                    self._set(conn, "desired", "run")
                    if beat.get("regular") is False:      # it was started from the SuperAlpha tab: only the lab runs
                        self._set(conn, "regular_desired", "run")
                        return {"ok": True, "message": "Regular alphas switched on: the running agent starts simulating them "
                                                       "within seconds. The SuperAlpha lab keeps running."}
                    return {"ok": True, "message": "Agent is already running; resumed."}
                if self.session()["seconds_left"] < 120:
                    return {"ok": False, "message": "Your BRAIN session has expired. Press Log in (top of the page) first."}
                self._set(conn, "desired", "run")
                self._spawn()
                return {"ok": True, "message": "Agent starting."}
            if action == "restart":
                if self._restarting:
                    return {"ok": False, "message": "Already restarting."}
                if self.session()["seconds_left"] < 120:
                    return {"ok": False, "message": "Your BRAIN session has expired. Press Log in first, then restart."}
                self._restarting = True
                self._set(conn, "desired", "stop")

                def work() -> None:
                    try:
                        for _ in range(90):            # the agent stops between two loops; simulations keep running on BRAIN
                            time.sleep(2)
                            own = self.conn()
                            try:
                                if not self.heartbeat(own)["alive"]:
                                    break
                            finally:
                                own.close()
                        own = self.conn()
                        try:
                            self._set(own, "desired", "run")
                        finally:
                            own.close()
                        self._spawn()
                    finally:
                        self._restarting = False

                threading.Thread(target=work, daemon=True).start()
                return {"ok": True, "message": "Restarting the agent: it stops, then starts with the current code and settings. "
                                               "Simulations already running on BRAIN are picked up again."}
            if action in ("pause", "resume", "stop"):
                self._set(conn, "desired", {"pause": "pause", "resume": "run", "stop": "stop"}[action])
                if action == "resume" and beat["alive"] and beat.get("regular") is False:
                    # the top button of a live agent sends "resume": for an agent that runs the lab only it means the same
                    self._set(conn, "regular_desired", "run")
                    return {"ok": True, "message": "Regular alphas switched on: the running agent starts simulating them "
                                                   "within seconds. The SuperAlpha lab keeps running."}
                return {"ok": True, "message": f"{action} requested."}
            return {"ok": False, "message": "unknown action"}
        finally:
            conn.close()

    def _spawn(self, extra: tuple[str, ...] = ()) -> None:
        logs = self.settings.logs_dir
        logs.mkdir(parents=True, exist_ok=True)
        out = open(logs / "agent_run.log", "a", encoding="utf-8")
        flags = 0
        if os.name == "nt":  # keep running when the dashboard window closes
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        subprocess.Popen([sys.executable, "-m", "vault.cli", "agent", "run", "--background", *extra],
                         cwd=str(self.settings.root), stdout=out, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, creationflags=flags)

    # -- SuperAlpha lab ----------------------------------------------------------------------

    def super_view(self) -> dict[str, Any]:
        conn = self.conn()
        try:
            cfg = load_agent_config(conn)
            beat = self.heartbeat(conn)
            offset = float(get_path(cfg, "quota.day_utc_offset_hours", -5))
            today = (datetime.now(timezone.utc) + timedelta(hours=offset)).date().isoformat()

            def rows(sql: str, *args: Any) -> list[dict[str, Any]]:
                try:
                    return [dict(r) for r in conn.execute(sql, args)]
                except sqlite3.OperationalError:      # migration 010 not applied yet (agent not restarted)
                    return []

            day = (rows("SELECT COUNT(*) AS simulated, SUM(status = 'running') AS running, SUM(status = 'failed') AS failed, "
                        "SUM(verdict IN ('good', 'ready', 'correlated', 'check_failed', 'unverified')) AS good, "
                        "SUM(verdict = 'ready') AS ready, MAX(sharpe) AS best_sharpe FROM super_candidates WHERE sim_day = ?",
                        today) or [{}])[0]
            desired = conn.execute("SELECT value FROM agent_state WHERE key = 'super_desired'").fetchone()
            keys = ("targets", "pool", "neutralizations", "max_sims_per_selection", "combo_family_variants",
                    "selection_limit", "min_count", "max_count", "max_overlap", "max_concurrent",
                    "region_limits", "max_sims_per_day", "combos_per_selection", "good_score", "use_llm")
            return {
                "alive": beat["alive"], "regular": beat.get("regular", True), "lab": beat.get("super") or {},
                "desired": desired[0] if desired else str(get_path(cfg, "superalpha.start", "stop")),
                "config": {k: get_path(cfg, f"superalpha.{k}") for k in keys}, "today": today, "day": day,
                "neutralizations": self._neutralizations(conn, "SUPER"),
                "selections": rows("SELECT status, COUNT(*) AS n FROM super_selections GROUP BY 1 ORDER BY 2 DESC"),
                "best": rows(
                    "SELECT c.cand_id, c.alpha_id, c.region, c.delay, c.universe, c.sharpe, c.fitness, c.turnover, c.returns, "
                    "c.drawdown, c.test_sharpe, c.score, c.final_score, c.self_corr, c.prod_corr, c.verdict, c.stage, "
                    "json_extract(c.settings_json, '$.neutralization') AS neutralization, "
                    "json_extract(c.settings_json, '$.decay') AS decay, s.expression AS selection, s.count AS selected, "
                    "k.expression AS combo FROM super_candidates c JOIN super_selections s USING (sel_id) "
                    "JOIN super_combos k USING (combo_id) WHERE c.status = 'done' AND COALESCE(c.verdict, '') != 'same_as' "
                    "ORDER BY COALESCE(c.final_score, c.score) DESC LIMIT 40"),
                "counted": rows(
                    "SELECT sel_id, region, delay, handling, expression, source, status, count, message, error, overlap, "
                    "best_score, sims, rationale FROM super_selections WHERE status != 'new' ORDER BY counted_at DESC LIMIT 60"),
                "waiting": rows("SELECT sel_id, region, delay, expression, source FROM super_selections WHERE status = 'new' "
                                "ORDER BY priority DESC, sel_id LIMIT 15"),
                "combos": rows(
                    "SELECT k.combo_id, k.expression, k.source, k.enabled, COUNT(c.cand_id) AS runs, AVG(c.score) AS mean, "
                    "MAX(c.score) AS best FROM super_combos k LEFT JOIN super_candidates c ON c.combo_id = k.combo_id "
                    "AND c.status = 'done' GROUP BY k.combo_id ORDER BY (runs = 0), mean DESC LIMIT 30"),
                "running": rows("SELECT c.cand_id, c.region, c.universe, c.submitted_at, s.expression AS selection, "
                                "k.expression AS combo FROM super_candidates c JOIN super_selections s USING (sel_id) "
                                "JOIN super_combos k USING (combo_id) WHERE c.status = 'running'"),
                "failures": rows("SELECT substr(COALESCE(error, 'unknown'), 1, 120) AS error, COUNT(*) AS n FROM super_candidates "
                                 "WHERE status = 'failed' GROUP BY 1 ORDER BY 2 DESC LIMIT 6"),
                "choices": self._super_choices(conn),
                "corr": beat.get("corr") or {},
                "corr_recent": rows("SELECT alpha_id, source, status, self_max, prod_max, top_json, checked_at, seconds FROM alpha_corr "
                                    "ORDER BY (status = 'running') DESC, (status = 'requested') DESC, checked_at DESC LIMIT 12"),
                "focus": self._focus_rows(conn, rows),
                "history": rows("SELECT region, delay, COUNT(*) AS n, SUM(status = 'ACTIVE') AS submitted, "
                                "ROUND(MAX(is_sharpe), 2) AS best_sharpe, ROUND(AVG(is_sharpe), 2) AS mean_sharpe "
                                "FROM alphas WHERE type = 'SUPER' GROUP BY 1, 2 ORDER BY 3 DESC"),
            }
        finally:
            conn.close()

    def _corr_states(self, conn: sqlite3.Connection, alpha_ids: list[str]) -> dict[str, str]:
        if not alpha_ids:
            return {}
        try:
            marks = ", ".join("?" for _ in alpha_ids)
            return {r[0]: r[1] for r in conn.execute(f"SELECT alpha_id, status FROM alpha_corr WHERE alpha_id IN ({marks})",
                                                     alpha_ids)}
        except sqlite3.OperationalError:
            return {}

    def request_corr(self, alpha_id: str) -> dict[str, Any]:
        """Queue one self-correlation check (the agent runs them one at a time, yours first)."""
        alpha_id = str(alpha_id or "").strip()
        if not alpha_id or len(alpha_id) > 20 or not alpha_id.replace("-", "").replace("_", "").isalnum():
            return {"ok": False, "message": "Give an alpha id like AbC12dEf."}
        conn = self.conn()
        try:
            row = conn.execute("SELECT status FROM alpha_corr WHERE alpha_id = ?", (alpha_id,)).fetchone()
            if row and row[0] in ("requested", "running"):
                return {"ok": True, "message": f"{alpha_id} is already {'being checked' if row[0] == 'running' else 'queued'}."}
            conn.execute("INSERT INTO alpha_corr(alpha_id, source, status, requested_at) VALUES (?, 'manual', 'requested', ?) "
                         "ON CONFLICT(alpha_id) DO UPDATE SET status = 'requested', source = 'manual', "
                         "requested_at = excluded.requested_at", (alpha_id, datetime.now(timezone.utc).isoformat(timespec="seconds")))
            waiting = conn.execute("SELECT COUNT(*) FROM alpha_corr WHERE status IN ('requested', 'running')").fetchone()[0]
            alive = self.heartbeat(conn)["alive"]
            return {"ok": True, "message": f"Self-correlation check for {alpha_id} queued ({waiting} in the queue; one at a "
                                           f"time, yours before the agent's)." + ("" if alive else " Start the agent to run it.")}
        except sqlite3.OperationalError as exc:
            return {"ok": False, "message": f"Restart the agent once so the correlation table exists ({exc})."}
        finally:
            conn.close()

    # -- robustness check (docs/robustness.md) -------------------------------------------------

    def _robust_states(self, conn: sqlite3.Connection, alpha_ids: list[str]) -> dict[str, dict[str, Any]]:
        """The latest robustness check of each listed alpha: its state and verdict."""
        if not alpha_ids:
            return {}
        try:
            marks = ", ".join("?" for _ in alpha_ids)
            return {r["alpha_id"]: {"status": r["status"], "verdict": r["verdict"], "check_id": r["check_id"]} for r in conn.execute(
                f"SELECT alpha_id, status, verdict, check_id FROM robust_checks WHERE alpha_id IN ({marks}) ORDER BY check_id", alpha_ids)}
        except sqlite3.OperationalError:
            return {}

    def _robust_counts(self, conn: sqlite3.Connection) -> dict[str, int] | None:
        """Open checks and final verdicts so far (None until the table exists)."""
        try:
            out = {"open": 0, "submit": 0, "hold": 0, "drop": 0}
            for status, verdict, n in conn.execute("SELECT status, verdict, COUNT(*) FROM robust_checks GROUP BY 1, 2"):
                if status in ("requested", "testing", "judging"):
                    out["open"] += n
                elif status == "done" and verdict in out:
                    out[verdict] += n
            return out
        except sqlite3.OperationalError:
            return None

    def robust_view(self) -> dict[str, Any]:
        conn = self.conn()
        try:
            cfg = load_agent_config(conn, self.settings.root)
            beat = self.heartbeat(conn)
            want = ("enabled", "auto.enabled", "auto.min_sharpe", "auto.per_day", "auto.fill_per_day", "max_sims", "llm.enabled")
            settings = {key: get_path(cfg, f"robustness.{key}") for key in want}
            try:
                rows = conn.execute(
                    "SELECT * FROM robust_checks ORDER BY (status IN ('requested', 'testing', 'judging')) DESC, "
                    "COALESCE(finished_at, requested_at) DESC, check_id DESC LIMIT 80").fetchall()
            except sqlite3.OperationalError:
                return {"ready": False, "settings": settings, "rows": [], "counts": {}, "agent": {"alive": beat["alive"]},
                        "message": "Restart the dashboard and the agent once: the robustness table is new."}
            plans = {r["check_id"]: json.loads(r["plan_json"] or "[]") for r in rows}
            ids = sorted({p["cand_id"] for plan in plans.values() for p in plan if p.get("cand_id")})
            sims: dict[int, sqlite3.Row] = {}
            for i in range(0, len(ids), 400):
                part = ids[i:i + 400]
                marks = ", ".join("?" for _ in part)
                sims.update({s["cand_id"]: s for s in conn.execute(
                    f"SELECT cand_id, status, sharpe, error, alpha_id FROM agent_candidates WHERE cand_id IN ({marks})", part)})
            out = []
            for r in rows:
                tests = json.loads(r["tests_json"] or "[]")
                plan = []
                for p in plans[r["check_id"]]:
                    sim = sims.get(p.get("cand_id") or -1)
                    state = "left out" if p.get("skip") else (sim["status"] if sim is not None else "missing")
                    plan.append({"label": p["label"], "group": p["group"], "state": state, "why": p.get("skip"),
                                 "reused": bool(p.get("reused")), "sharpe": sim["sharpe"] if sim is not None else None,
                                 "url": BRAIN_ALPHA_URL + sim["alpha_id"] if sim is not None and sim["alpha_id"] else None})
                groups = []
                for key, title in ROBUST_GROUPS.items():
                    mine = [t for t in tests if t.get("group") == key]
                    if mine:
                        order = {"fail": 0, "warn": 1, "pass": 2, "info": 3, "skip": 4}
                        worst = min(mine, key=lambda t: order.get(t["status"], 9))["status"]
                        groups.append({"key": key, "title": title, "status": worst, "tests": mine})
                count = {s: sum(1 for t in tests if t["status"] == s) for s in ("pass", "warn", "fail", "skip", "info")}
                wanted = [p for p in plan if p["state"] != "left out"]
                settings_of = json.loads(r["settings_json"] or "{}")
                out.append({
                    **{k: r[k] for k in ("check_id", "alpha_id", "source", "status", "verdict", "rule_verdict", "llm_verdict", "summary",
                                         "note", "requested_at", "started_at", "tested_at", "finished_at", "region", "delay", "universe",
                                         "expression", "sharpe", "fitness", "turnover", "returns", "drawdown", "margin")},
                    "url": BRAIN_ALPHA_URL + r["alpha_id"], "llm": json.loads(r["llm_json"] or "null"),
                    "settings": {k: settings_of.get(k) for k in ("neutralization", "decay", "truncation")},
                    "groups": groups, "count": count, "plan": plan,
                    "sims": {"total": len(wanted), "done": sum(1 for p in wanted if p["state"] in ("done", "failed", "cancelled", "missing")),
                             "running": sum(1 for p in wanted if p["state"] == "running"),
                             "left_out": len(plan) - len(wanted)}})
            today = datetime.now(timezone.utc).date().isoformat()
            counts = {"open": sum(1 for r in rows if r["status"] in ("requested", "testing", "judging")),
                      **{v: conn.execute("SELECT COUNT(*) FROM robust_checks WHERE status = 'done' AND verdict = ?", (v,)).fetchone()[0]
                         for v in ("submit", "hold", "drop")},
                      "auto_today": conn.execute("SELECT COUNT(*) FROM robust_checks WHERE source = 'auto' AND substr(requested_at, 1, 10) = ?",
                                                 (today,)).fetchone()[0],
                      "sims_waiting": conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE lane = 'check' AND status = 'queued'").fetchone()[0],
                      "sims_running": conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE lane = 'check' AND status = 'running'").fetchone()[0]}
            return {"ready": True, "settings": settings, "rows": out, "counts": counts,
                    "agent": {"alive": beat["alive"], "status": beat.get("status"), "lab": beat.get("robust"),
                              "quota_left": max(0, int(beat.get("quota") or 0) - int(beat.get("sims_today") or 0)) if beat.get("quota") is not None else None}}
        finally:
            conn.close()

    def robust_action(self, body: dict[str, Any]) -> dict[str, Any]:
        """Ask for a check (alpha ids), ask the LLM again, check again with the simulations already run, or cancel.
        The agent does the work; nothing is simulated here."""
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        conn = self.conn()
        try:
            alive = self.heartbeat(conn)["alive"]
            tail = "" if alive else " Start the agent to run it."
            if body.get("check") is not None:
                words = list(dict.fromkeys(re.findall(r"\b[A-Za-z0-9]{4,12}\b", str(body.get("check") or ""))))[:200]
                if not words:
                    return {"ok": False, "message": "Paste one or more alpha ids, for example AbC12dEf XyZ98wVu."}
                marks = ", ".join("?" for _ in words)
                known = {r[0] for r in conn.execute(f"SELECT alpha_id FROM alphas WHERE alpha_id IN ({marks})", words)}
                known |= {r[0] for r in conn.execute(f"SELECT alpha_id FROM agent_candidates WHERE alpha_id IN ({marks})", words)}
                # an id the vault has not synced yet is read from the platform by the agent; ordinary words are not ids
                ids = [w for w in words if w in known or (6 <= len(w) <= 10 and any(c.isdigit() for c in w) and any(c.isalpha() for c in w))][:20]
                if not ids:
                    return {"ok": False, "message": "None of these looks like an alpha id of yours."}
                added = [a for a in ids if robust_request(conn, a, "manual", now)]
                busy = [a for a in ids if a not in added]
                return {"ok": True, "message": (f"{len(added)} alpha(s) will be checked; their test simulations go first in the queue."
                                                if added else "Nothing new to check.")
                        + (f" Already under way: {', '.join(busy)}." if busy else "") + (tail if added else "")}
            for action in ("again", "retest", "cancel"):
                if body.get(action) is None:
                    continue
                row = conn.execute("SELECT * FROM robust_checks WHERE check_id = ?", (int(body[action]),)).fetchone()
                if row is None:
                    return {"ok": False, "message": "That check is not there any more."}
                if action == "again":
                    if row["status"] != "done" or not row["tests_json"]:
                        return {"ok": False, "message": "Only a finished check can be put to the LLM again."}
                    conn.execute("UPDATE robust_checks SET status = 'judging', verdict = NULL, llm_verdict = NULL, llm_json = NULL, "
                                 "note = NULL, finished_at = NULL WHERE check_id = ?", (row["check_id"],))
                    return {"ok": True, "message": f"The LLM is asked again about {row['alpha_id']} (same tests, same rule verdict)." + tail}
                if action == "retest":
                    if not robust_request(conn, row["alpha_id"], "manual", now):
                        return {"ok": True, "message": f"A check of {row['alpha_id']} is already under way."}
                    return {"ok": True, "message": f"{row['alpha_id']} is checked again. Simulations already run are reused; "
                                                   f"only missing ones are simulated." + tail}
                if row["status"] not in ("requested", "testing", "judging"):
                    return {"ok": False, "message": "That check is already finished."}
                ids = [p["cand_id"] for p in json.loads(row["plan_json"] or "[]") if p.get("cand_id") and not p.get("reused")]
                conn.execute("BEGIN IMMEDIATE")
                try:
                    conn.execute("UPDATE robust_checks SET status = 'failed', note = 'cancelled by me', finished_at = ? WHERE check_id = ?",
                                 (now, row["check_id"]))
                    for cand_id in ids:
                        conn.execute("UPDATE agent_candidates SET status = 'cancelled', error = 'robustness check cancelled' "
                                     "WHERE cand_id = ? AND status = 'queued' AND lane = 'check'", (cand_id,))
                    conn.execute("COMMIT")
                except BaseException:
                    conn.execute("ROLLBACK")
                    raise
                return {"ok": True, "message": f"Check of {row['alpha_id']} cancelled; its waiting test simulations are dropped."}
            return {"ok": False, "message": "Nothing to do."}
        except sqlite3.OperationalError as exc:
            return {"ok": False, "message": f"Restart the dashboard and the agent once so the robustness table exists ({exc})."}
        finally:
            conn.close()

    # -- my research directions, code mode (docs/codemode.md) ------------------------------------------

    def direction_action(self, body: dict[str, Any]) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        conn = self.conn()
        try:
            if body.get("text") is not None:
                new = directions.add(conn, str(body["text"]), now)
                if new is None:
                    return {"ok": False, "message": "Write the direction in a sentence (at least a few words)."}
                if body.get("code"):
                    cfg = load_agent_config(conn, self.settings.root)       # a wide search, unless I chose free sessions
                    code_request(conn, str(body["text"]), now, direction_id=new, target=body.get("target"),
                                 wide=bool(get_path(cfg, "codemode.wide.default", True)),
                                 ask_first=bool(get_path(cfg, "codemode.wide.ask_first", False)))
                    return {"ok": True, "message": "Direction saved, and a code-mode session on it is asked for."}
                return {"ok": True, "message": "Direction saved. The next research plans and code-mode sessions follow it "
                                               "(an LLM provider is needed: the offline playbook cannot read a direction)."}
            did, status = int(body.get("direction_id") or 0), str(body.get("status") or "")
            if not directions.set_status(conn, did, status, now):
                return {"ok": False, "message": "That direction is not there."}
            return {"ok": True, "message": {"active": "Direction is active again.", "paused": "Direction paused.",
                                            "done": "Direction closed.", "delete": "Direction removed."}[status]}
        except sqlite3.OperationalError:
            return {"ok": False, "message": "Restart the dashboard and the agent once: directions are new."}
        finally:
            conn.close()

    def code_view(self) -> dict[str, Any]:
        conn = self.conn()
        try:
            cfg = load_agent_config(conn, self.settings.root)
            beat = self.heartbeat(conn)
            want = ("enabled", "max_steps", "max_sims", "sims_per_step", "max_llm_calls_per_day", "auto_sessions_per_day")
            settings = {key: get_path(cfg, f"codemode.{key}") for key in want}
            settings["wide"] = {key: get_path(cfg, f"codemode.wide.{key}", default) for key, default in (
                ("default", True), ("max_datasets", 10), ("min_fields", 200), ("max_expressions", 1000), ("max_per_field", 6),
                ("share_of_slots", 0.6), ("max_sims_per_day", 2000), ("ask_first", False))}
            try:
                sessions = [dict(r) for r in conn.execute("SELECT * FROM code_sessions ORDER BY session_id DESC LIMIT 12")]
            except sqlite3.OperationalError:
                return {"ready": False, "settings": settings, "sessions": [], "tools": [],
                        "message": "Restart the dashboard and the agent once: code mode is new."}
            for s in sessions:
                s["findings"] = json.loads(s.pop("findings_json") or "[]")
                s["trace"] = [dict(r) for r in conn.execute(
                    "SELECT n, thought, code, output, error, sims_json, ops, ms, planner FROM code_steps WHERE session_id = ? "
                    "ORDER BY n", (s["session_id"],))]
                for step in s["trace"]:
                    step["asked"] = [{"expr": a.get("expr"), "queued": bool(a.get("cand_id")), "refused": a.get("refused")}
                                     for a in json.loads(step.pop("sims_json") or "[]")]
                wide = s.get("mode") == "wide"
                s["results"] = [dict(r) for r in conn.execute(
                    "SELECT expression, status, sharpe, fitness, turnover, verdict, fails FROM agent_candidates "
                    "WHERE code_session = ? " + ("AND status = 'done' ORDER BY sharpe DESC LIMIT 40" if wide else "ORDER BY cand_id"),
                    (s["session_id"],))]
                if wide:      # the plan in numbers, the datasets picked, and what is queued next
                    plan = widesearch.stats(conn, s["session_id"])
                    names = {r[0]: r[1] for r in conn.execute("SELECT dataset_id, name FROM datasets WHERE region = ? AND delay = ? "
                                                             "AND universe = ?", (s["region"], s["delay"], s["universe"]))}
                    by_id = {d["dataset_id"]: d for d in plan["datasets"]}
                    plan["picked"] = [{"dataset_id": k, "name": names.get(k), "why": v, **{
                        key: by_id.get(k, {}).get(key) for key in ("expressions", "fields", "left", "simulated", "signals", "best_sharpe")}}
                                      for k, v in widesearch.picks_of(s).items()]
                    plan["next"] = [dict(r) for r in conn.execute(
                        "SELECT expression, belief, family, dataset_id, decay, neutralization FROM code_plan WHERE session_id = ? "
                        "AND status = 'planned' ORDER BY rank IS NULL, rank, belief DESC, plan_id LIMIT 15", (s["session_id"],))]
                    plan["refusals"] = [dict(r) for r in conn.execute(
                        "SELECT refused AS reason, COUNT(*) AS n FROM code_plan WHERE session_id = ? AND status = 'refused' "
                        "GROUP BY 1 ORDER BY 2 DESC LIMIT 6", (s["session_id"],))]
                    plan["families"] = plan["families"][:30]
                    s["wide"] = plan
                s.pop("picks_json", None)
            tools = [dict(r) for r in conn.execute("SELECT name, doc, source, enabled, uses, session_id, updated_at FROM code_tools "
                                                   "ORDER BY enabled DESC, uses DESC, name")]
            targets = [f"{r[0]}|{r[1]}|{r[2]}" for r in conn.execute(
                "SELECT region, delay, universe FROM agent_candidates WHERE region != 'ALL' GROUP BY 1, 2, 3 ORDER BY MAX(cand_id) DESC LIMIT 8")]
            return {"ready": True, "settings": settings, "sessions": sessions, "tools": tools, "targets": targets,
                    "directions": [d for d in directions.view(conn) if d["status"] == "active"],
                    "open": sum(1 for s in sessions if s["status"] in CODE_OPEN),
                    "agent": {"alive": beat["alive"], "status": beat.get("status"), "lab": beat.get("codemode")}}
        finally:
            conn.close()

    def code_action(self, body: dict[str, Any]) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        conn = self.conn()
        try:
            alive = self.heartbeat(conn)["alive"]
            action = str(body.get("action") or "")
            if action == "start":
                cfg = load_agent_config(conn, self.settings.root)
                if not get_path(cfg, "codemode.enabled", True):
                    return {"ok": False, "message": "Code mode is switched off (Settings: Code mode)."}
                open_ = conn.execute(f"SELECT COUNT(*) FROM code_sessions WHERE status IN ({', '.join('?' for _ in CODE_OPEN)})",
                                     CODE_OPEN).fetchone()[0]
                if open_ >= 3:
                    return {"ok": False, "message": "Three sessions are open already: let one finish, or cancel one."}
                did = int(body["direction_id"]) if str(body.get("direction_id") or "").isdigit() else None
                goal = str(body.get("goal") or "").strip() or (directions.text_of(conn, did) or "")
                clip = lambda key, lo, hi: max(lo, min(int(body[key]), hi)) if str(body.get(key) or "").isdigit() else None  # noqa: E731
                kind = str(body.get("mode") or ("wide" if get_path(cfg, "codemode.wide.default", True) else "free"))
                if kind == "wide":      # a wide search: its simulations are its plan, a thousand at most unless I set it lower
                    most = max(10, int(get_path(cfg, "codemode.wide.max_expressions", 1000)))
                    ask = bool(body["ask_first"]) if "ask_first" in body else bool(get_path(cfg, "codemode.wide.ask_first", False))
                    new = code_request(conn, goal, now, direction_id=did, target=body.get("target"), wide=True, ask_first=ask,
                                       max_steps=clip("max_steps", 2, 40), max_sims=clip("max_sims", 10, most))
                else:
                    new = code_request(conn, goal, now, direction_id=did, target=body.get("target"),
                                       max_steps=clip("max_steps", 2, 40), max_sims=clip("max_sims", 0, 400))
                if new is None:
                    return {"ok": False, "message": "Write the goal of the session in a sentence, or choose a direction."}
                return {"ok": True, "message": f"{'Wide search' if kind == 'wide' else 'Session'} {new} is asked for."
                                               + ("" if alive else " Start the agent to run it.")}
            if action == "go":          # my go for a plan that waited for it
                done = conn.execute("UPDATE code_sessions SET phase = 'run', updated_at = ? WHERE session_id = ? AND mode = 'wide' "
                                    "AND phase = 'approve'", (now, int(body.get("session_id") or 0))).rowcount
                return {"ok": bool(done), "message": "The plan goes to the queue: best belief first, spread over fields and datasets."
                        if done else "That plan does not wait for a go."}
            if action == "drop":        # I take a family or a dataset out of a plan
                family, dataset = str(body.get("family") or ""), str(body.get("dataset") or "")
                if not family and not dataset:
                    return {"ok": False, "message": "Name a family or a dataset."}
                open_ = conn.execute(f"SELECT 1 FROM code_sessions WHERE session_id = ? AND mode = 'wide' AND status IN "
                                     f"({', '.join('?' for _ in CODE_OPEN)})", (int(body.get("session_id") or 0), *CODE_OPEN)).fetchone()
                if open_ is None:
                    return {"ok": False, "message": "That session is not open."}
                gone = widesearch.drop_rows(conn, int(body["session_id"]), now, family, dataset)
                return {"ok": True, "message": f"{gone} expressions that were not queued yet are out of the plan."}
            if action == "cancel":
                done = conn.execute(f"UPDATE code_sessions SET status = 'cancelled', updated_at = ? WHERE session_id = ? AND status IN "
                                    f"({', '.join('?' for _ in CODE_OPEN)})", (now, int(body.get("session_id") or 0), *CODE_OPEN)).rowcount
                left = 0
                if done:
                    try:
                        left = widesearch.drop_rows(conn, int(body.get("session_id") or 0), now)
                    except sqlite3.OperationalError:
                        left = 0
                return {"ok": bool(done), "message": ("Session cancelled. Its queued simulations still run."
                                                      + (f" {left} planned expressions are not queued any more." if left else ""))
                        if done else "That session is not open."}
            if action == "tool":
                name = str(body.get("name") or "")
                if body.get("delete"):
                    done = conn.execute("DELETE FROM code_tools WHERE name = ?", (name,)).rowcount
                    return {"ok": bool(done), "message": f"Tool {name} deleted." if done else "No such tool."}
                done = conn.execute("UPDATE code_tools SET enabled = ?, updated_at = ? WHERE name = ?",
                                    (int(bool(body.get("enabled"))), now, name)).rowcount
                return {"ok": bool(done), "message": f"Tool {name} {'is used again' if body.get('enabled') else 'switched off'} "
                                                     "(from the next session on)." if done else "No such tool."}
            return {"ok": False, "message": "Unknown action."}
        except sqlite3.OperationalError:
            return {"ok": False, "message": "Restart the dashboard and the agent once: code mode is new."}
        finally:
            conn.close()

    # -- AQP lab (docs/aqp.md): reads the vault, suggests, writes nothing to the platform ---------------

    def _today(self, cfg: dict[str, Any]) -> str:
        offset = float(get_path(cfg, "quota.day_utc_offset_hours", -5))
        return (datetime.now(timezone.utc) + timedelta(hours=offset)).date().isoformat()

    def aqp_view(self) -> dict[str, Any]:
        conn = self.conn()
        try:
            cfg = load_agent_config(conn, self.settings.root)
            today = self._today(cfg)
            try:
                run = conn.execute("SELECT * FROM aqp_runs ORDER BY run_id DESC LIMIT 1").fetchone()
            except sqlite3.OperationalError:
                return {"ready": False, "message": "Restart the dashboard once: the AQP tab is new."}
            cyc = aqp.cycle(conn, today)
            r = aqp.rules(conn, get_path(cfg, "aqp", {}) or {})
            tagged = aqp.store_get(conn, f"aqp.tagged.{(cyc or {}).get('id') or 'none'}", []) or []
            chain = self._spc_chain(conn)
            last = None
            if run is not None:
                last = {**{k: run[k] for k in ("run_id", "cycle", "status", "created_at", "finished_at", "pool", "planner", "note")},
                        **(json.loads(run["picks_json"]) if run["picks_json"] else {"picks": [], "others": []})}
            return {"ready": True, "cycle": cyc, "days_left": aqp.days_left(cyc, today), "rules": r, "tagged": tagged,
                    "faq": str(aqp.store_get(conn, "aqp.faq", "") or ""), "run": last,
                    "running": self._aqp_running or bool(run is not None and run["status"] == "running" and self._aqp_running),
                    "readers": [p.name for p in chain.providers if getattr(p, "share_track_record", False) and p.available()],
                    "synced": self.cached("aqp alphas", 60, lambda: conn.execute("SELECT MAX(last_synced_at) FROM alphas").fetchone()[0])}
        finally:
            conn.close()

    def aqp_action(self, body: dict[str, Any]) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        conn = self.conn()
        try:
            action = str(body.get("action") or "")
            cfg = load_agent_config(conn, self.settings.root)
            if action == "faq":
                aqp.store_set(conn, "aqp.faq", str(body.get("text") or "")[:20000], now)
                return {"ok": True, "message": "FAQ saved. The model reads it with your alphas at the next suggestion."}
            if action == "settings":
                statuses = [x for x in (body.get("statuses") or []) if x in ("ACTIVE", "UNSUBMITTED")]
                if not statuses:
                    return {"ok": False, "message": "Tick at least one kind of alpha for the pool."}
                tags = str(body.get("max_tags") or "")
                aqp.store_set(conn, "aqp.settings", {
                    "statuses": statuses, "only_this_cycle": bool(body.get("only_this_cycle")),
                    "delay": int(body["delay"]) if str(body.get("delay")) in ("0", "1") else None,
                    "region": re.sub(r"[^A-Z]", "", str(body.get("region") or "USA").upper())[:5] or "USA",
                    "max_tags": max(1, min(int(tags), 20)) if tags.isdigit() else 3}, now)
                return {"ok": True, "message": "Pool saved."}
            if action == "tagged":
                cyc = aqp.cycle(conn, self._today(cfg))
                key = f"aqp.tagged.{(cyc or {}).get('id') or 'none'}"
                have = [a for a in (aqp.store_get(conn, key, []) or []) if a != body.get("alpha_id")]
                if body.get("on"):
                    have.append(str(body.get("alpha_id"))[:40])
                aqp.store_set(conn, key, have, now)
                return {"ok": True, "message": "Noted here. Tagging itself is done on the platform."}
            if action == "suggest":
                if self._aqp_running:
                    return {"ok": False, "message": "A suggestion is being made."}
                self._aqp_running = True
                run_id = conn.execute("INSERT INTO aqp_runs(status, created_at) VALUES ('running', ?)", (now,)).lastrowid
                threading.Thread(target=self._aqp_work, args=(run_id,), daemon=True).start()
                return {"ok": True, "message": "Reading your alphas. With a model this takes a minute or two."}
            return {"ok": False, "message": "Unknown action."}
        except sqlite3.OperationalError:
            return {"ok": False, "message": "Restart the dashboard once: the AQP tab is new."}
        finally:
            conn.close()

    def _aqp_work(self, run_id: int) -> None:
        own = self.conn()
        stamp = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")      # noqa: E731
        try:
            cfg = load_agent_config(own, self.settings.root)
            today = self._today(cfg)

            def log(what: str, reply: Any, error: str | None) -> None:
                own.execute("INSERT INTO llm_calls(ts, day, purpose, model, ok, duration_ms, input_tokens, output_tokens, error, provider) "
                            "VALUES (?, ?, 'aqp', ?, ?, ?, ?, ?, ?, ?)",
                            (stamp(), today, reply.model if reply else "", int(reply is not None), reply.duration_ms if reply else None,
                             reply.input_tokens if reply else None, reply.output_tokens if reply else None,
                             (error or "")[:300] or None, reply.provider if reply else None))

            out = aqp.suggest(own, get_path(cfg, "aqp", {}) or {}, self._spc_chain(own), today, stamp, log)
            own.execute("UPDATE aqp_runs SET status = 'done', finished_at = ?, cycle = ?, pool = ?, picks_json = ?, planner = ?, note = ? "
                        "WHERE run_id = ?", (stamp(), (out.get("cycle") or {}).get("id"), out["pool"],
                                             json.dumps({"picks": out["picks"], "others": out["others"]}), out["planner"],
                                             out.get("note"), run_id))
        except Exception as exc:      # the run ends with its reason; the tab shows it
            logger.exception("AQP suggestion failed")
            own.execute("UPDATE aqp_runs SET status = 'failed', finished_at = ?, note = ? WHERE run_id = ?",
                        (stamp(), f"{type(exc).__name__}: {str(exc)[:300]}", run_id))
        finally:
            self._aqp_running = False
            own.close()

    # -- Osmosis lab (docs/osmosis.md) ------------------------------------------------------------

    def _osmosis_counts(self, conn: sqlite3.Connection) -> dict[str, int] | None:
        """Runs under way and changes being written (None until the table exists)."""
        try:
            marks = ", ".join("?" for _ in OSMOSIS_OPEN)
            return {"open": conn.execute(f"SELECT COUNT(*) FROM osmosis_runs WHERE status IN ({marks}) OR apply_status IN "
                                         "('requested', 'applying')", OSMOSIS_OPEN).fetchone()[0]}
        except sqlite3.OperationalError:
            return None

    def osmosis_view(self) -> dict[str, Any]:
        conn = self.conn()
        try:
            cfg = load_agent_config(conn, self.settings.root)
            beat = self.heartbeat(conn)
            o = lambda key, default=None: get_path(cfg, f"osmosis.{key}", default)      # noqa: E731
            budget, least, scopes_min = int(o("points_per_scope", 100_000)), int(o("min_alphas", 10)), int(o("min_scopes", 3))
            types = [str(t) for t in (o("types", ["REGULAR", "SUPER", "RA_CHILD"]) or [])] or ["REGULAR"]
            settings = {key: o(key) for key in ("enabled", "llm.enabled", "apply.enabled", "select.max_alphas", "gradual.max_move",
                                                "weights.max_alpha_share", "weights.max_category_share", "shortlist")}
            rules = {"points_per_scope": budget, "min_alphas": least, "min_scopes": scopes_min}
            now = datetime.now(timezone.utc)
            base = {"settings": settings, "rules": rules, "lock": lock_times(now), "agent": {"alive": beat["alive"]}}
            try:
                marks = ", ".join("?" for _ in types)
                rows = conn.execute(
                    "SELECT region, delay, COUNT(*) AS alphas, COALESCE(SUM(osmosis_points > 0), 0) AS holders, "
                    f"COALESCE(SUM(osmosis_points), 0) AS points FROM alphas WHERE status = 'ACTIVE' AND type IN ({marks}) "
                    "AND region IS NOT NULL AND delay IS NOT NULL GROUP BY 1, 2 ORDER BY 3 DESC", types).fetchall()
                runs = conn.execute("SELECT * FROM osmosis_runs ORDER BY run_id DESC LIMIT 60").fetchall()
                read_at = conn.execute("SELECT MAX(finished_at) FROM osmosis_runs WHERE status = 'done'").fetchone()[0]
            except sqlite3.OperationalError:
                return {**base, "ready": False, "scopes": [], "runs": [], "older": [],
                        "message": "Restart the dashboard and the agent once: the Osmosis tables are new."}
            latest: dict[tuple[str, int], sqlite3.Row] = {}
            for r in runs:
                if r["kind"] == "suggest":
                    latest.setdefault((r["region"], r["delay"]), r)
            scopes = []
            for r in rows:
                last = latest.get((r["region"], r["delay"]))
                state = ("valid" if r["points"] == budget and r["holders"] >= least else "none" if not r["points"] else
                         "few" if r["holders"] < least else "short" if r["points"] < budget else "over")
                scopes.append({"region": r["region"], "delay": r["delay"], "alphas": r["alphas"], "holders": r["holders"],
                               "points": r["points"], "state": state, "enough": r["alphas"] >= least,
                               "run": None if last is None else {"run_id": last["run_id"], "status": last["status"],
                                                                 "at": last["finished_at"] or last["requested_at"],
                                                                 "apply_status": last["apply_status"]}})
            board = {}
            got = conn.execute("SELECT raw_json FROM platform_snapshots WHERE kind = 'consultant' ORDER BY snapshot_date DESC LIMIT 1").fetchone()
            if got:
                try:
                    board = (json.loads(got[0]) or {}).get("leaderboard") or {}
                except ValueError:
                    board = {}
            cards, older = [], []
            for r in runs:
                if r["kind"] != "suggest":
                    continue
                head = {k: r[k] for k in ("run_id", "region", "delay", "status", "requested_at", "started_at", "measured_at",
                                          "finished_at", "pool", "measured", "summary", "note", "apply_status", "apply_at")}
                if latest.get((r["region"], r["delay"])) is not r:
                    older.append(head)
                    continue
                alphas = json.loads(r["alphas_json"] or "[]")
                label = {a["alpha_id"]: a.get("label") for a in alphas}
                llm = json.loads(r["llm_json"] or "null")
                state = json.loads(r["apply_json"] or "{}")
                age = None
                if r["finished_at"]:
                    try:
                        age = round((now - datetime.fromisoformat(r["finished_at"])).total_seconds() / 3600, 1)
                    except ValueError:
                        age = None
                keys = ("alpha_id", "label", "type", "category_name", "dataset", "dataset_name", "neutralization", "universe", "sharpe",
                        "investable", "keep", "os_is", "recent", "turnover", "margin", "max_trade", "corr_max", "idea", "idea_size",
                        "score", "now", "rule", "ai", "final", "why", "ai_why", "submitted", "operators")
                cards.append({
                    **head, "age_hours": age, "fresh": age is not None and age <= float(o("apply.max_age_hours", 72)),
                    "phrase": f"APPLY {r['region']} D{r['delay']}", "restore_phrase": f"RESTORE {r['region']} D{r['delay']}",
                    "llm": None if not llm else {k: llm.get(k) for k in ("used", "summary", "risks", "confidence", "provider", "model",
                                                                          "saw_formulas")},
                    "portfolio": json.loads(r["portfolio_json"] or "null"),
                    "apply": {"mode": state.get("mode"), "done": state.get("done"), "total": len(state.get("steps") or []),
                              "can_restore": bool(state.get("before") is not None and r["apply_status"] in ("applied", "failed")
                                                  and state.get("mode") != "restore" and int(state.get("done") or 0) > 0)},
                    "alphas": [{**{k: a.get(k) for k in keys}, "url": BRAIN_ALPHA_URL + a["alpha_id"],
                                "corr_with": label.get(a.get("corr_with")) or a.get("corr_with")} for a in alphas]})
            return {**base, "ready": True, "scopes": scopes, "runs": cards, "older": older[:12], "read_at": read_at,
                    "valid_scopes": sum(1 for s in scopes if s["state"] == "valid"),
                    "rank": board.get("dailyOsmosisRank"),
                    "agent": {"alive": beat["alive"], "status": beat.get("status"), "lab": beat.get("osmosis")}}
        finally:
            conn.close()

    def osmosis_action(self, body: dict[str, Any]) -> dict[str, Any]:
        """Ask for a suggestion, read my points, ask the LLM again, cancel, or (with the typed confirmation) have a
        suggestion written to the platform. The agent does the work; this only leaves the request in the database."""
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        conn = self.conn()
        try:
            alive = self.heartbeat(conn)["alive"]
            tail = "" if alive else " Start the agent to run it."
            cfg = load_agent_config(conn, self.settings.root)
            if body.get("refresh"):
                new = osmosis_request(conn, None, None, now, "refresh")
                return {"ok": True, "message": ("Your points in every scope will be read from BRAIN (read-only)." if new else
                                                "That read is already under way.") + tail}
            if body.get("suggest") is not None:
                m = re.fullmatch(r"\s*([A-Za-z]{2,5})\s*[: ]\s*D?([01])\s*", str(body.get("suggest") or ""))
                if not m:
                    return {"ok": False, "message": "Name a scope like ASI:1."}
                region, delay = m.group(1).upper(), int(m.group(2))
                have = conn.execute("SELECT COUNT(*) FROM alphas WHERE status = 'ACTIVE' AND region = ? AND delay = ?", (region, delay)).fetchone()[0]
                least = int(get_path(cfg, "osmosis.min_alphas", 10))
                if have < least:
                    return {"ok": False, "message": f"{region} D{delay} has {have} submitted alphas in the vault; the platform needs "
                                                    f"points on at least {least}."}
                new = osmosis_request(conn, region, delay, now)
                return {"ok": True, "message": (f"A suggestion for {region} D{delay} is on its way: the agent reads the scope, "
                                                "compares the alphas and asks the LLM." if new else
                                                f"A suggestion for {region} D{delay} is already under way.") + tail}
            for action in ("again", "cancel", "apply", "restore"):
                if body.get(action) is None:
                    continue
                row = conn.execute("SELECT * FROM osmosis_runs WHERE run_id = ?", (int(body[action]),)).fetchone()
                if row is None or row["kind"] != "suggest":
                    return {"ok": False, "message": "That suggestion is not there any more."}
                scope = f"{row['region']} D{row['delay']}"
                busy = row["apply_status"] in ("requested", "applying")
                if action == "cancel":
                    if row["status"] not in OSMOSIS_OPEN:
                        return {"ok": False, "message": "That suggestion is already finished."}
                    conn.execute("UPDATE osmosis_runs SET status = 'failed', note = 'cancelled by me', finished_at = ? WHERE run_id = ?",
                                 (now, row["run_id"]))
                    return {"ok": True, "message": f"The suggestion for {scope} is cancelled."}
                if action == "again":
                    if row["status"] != "done" or not row["rule_json"] or busy or row["apply_status"] == "applied":
                        return {"ok": False, "message": "Only a finished suggestion that was not applied can be put to the LLM again."}
                    conn.execute("UPDATE osmosis_runs SET status = 'judging', llm_json = NULL, final_json = NULL, note = NULL, "
                                 "finished_at = NULL, apply_status = NULL WHERE run_id = ?", (row["run_id"],))
                    return {"ok": True, "message": f"The LLM is asked again about {scope} (same numbers, same allocation by the rules)." + tail}
                newest = conn.execute("SELECT MAX(run_id) FROM osmosis_runs WHERE kind = 'suggest' AND region = ? AND delay = ?",
                                      (row["region"], row["delay"])).fetchone()[0]
                if busy:
                    return {"ok": False, "message": f"Points of {scope} are being changed right now."}
                if not get_path(cfg, "osmosis.apply.enabled", True):
                    return {"ok": False, "message": "The apply button is switched off (Settings tab, Osmosis)."}
                typed = " ".join(str(body.get("confirm") or "").upper().split())
                state = json.loads(row["apply_json"] or "{}")
                if action == "apply":
                    if row["status"] != "done" or not row["final_json"] or row["run_id"] != newest:
                        return {"ok": False, "message": "Only the newest finished suggestion of a scope can be applied."}
                    if row["apply_status"] == "applied":
                        return {"ok": False, "message": "This suggestion was already applied. Make a new one to change the points again."}
                    if typed != f"APPLY {scope}":
                        return {"ok": False, "message": f"Nothing was changed. To go on, type exactly: APPLY {scope}"}
                    conn.execute("UPDATE osmosis_runs SET apply_status = 'requested', apply_at = ?, apply_json = ?, note = NULL "
                                 "WHERE run_id = ?", (now, json.dumps({"mode": "apply"}), row["run_id"]))
                    return {"ok": True, "message": f"The agent now writes the points of {scope} to BRAIN, one alpha at a time, and "
                                                   "checks them afterwards." + tail}
                if state.get("before") is None or state.get("mode") == "restore" or row["apply_status"] not in ("applied", "failed"):
                    return {"ok": False, "message": "There is nothing to put back for this suggestion."}
                if typed != f"RESTORE {scope}":
                    return {"ok": False, "message": f"Nothing was changed. To go on, type exactly: RESTORE {scope}"}
                conn.execute("UPDATE osmosis_runs SET apply_status = 'requested', apply_at = ?, apply_json = ?, note = NULL WHERE run_id = ?",
                             (now, json.dumps({"mode": "restore", "target": state["before"]}), row["run_id"]))
                return {"ok": True, "message": f"The agent puts back the points {scope} had before the change." + tail}
            return {"ok": False, "message": "Nothing to do."}
        except sqlite3.OperationalError as exc:
            return {"ok": False, "message": f"Restart the dashboard and the agent once so the Osmosis tables exist ({exc})."}
        finally:
            conn.close()

    def _focus_rows(self, conn: sqlite3.Connection, rows: Any) -> list[dict[str, Any]]:
        out = []
        for f in rows("SELECT f.*, s.alpha_id AS seed_alpha, s.sharpe AS seed_sharpe, s.self_corr AS seed_self, "
                      "s.prod_corr AS seed_prod, p.alpha_id AS best_alpha, p.sharpe AS best_sharpe, p.self_corr AS best_self, "
                      "p.prod_corr AS best_prod FROM super_focus f JOIN super_candidates s ON s.cand_id = f.seed_cand "
                      "JOIN super_candidates p ON p.cand_id = f.parent_cand ORDER BY f.focus_id DESC LIMIT 6"):
            f.pop("state_json", None)
            f["variants"] = rows(
                "SELECT c.cand_id, c.alpha_id, c.focus_round, c.status, c.sharpe, c.fitness, c.turnover, c.self_corr, "
                "c.prod_corr, c.corr_status, c.change_note, c.error FROM super_candidates c WHERE c.focus_id = ? "
                "ORDER BY c.focus_round DESC, c.self_corr", f["focus_id"])
            f["pending_selections"] = rows(
                "SELECT status, COUNT(*) AS n FROM super_selections WHERE focus_id = ? GROUP BY 1", f["focus_id"])
            out.append(f)
        return out

    def super_focus(self, body: dict[str, Any]) -> dict[str, Any]:
        conn = self.conn()
        try:
            if body.get("check"):
                fid = int(body["check"])
                ids = [r[0] for r in conn.execute(
                    "SELECT alpha_id FROM super_candidates WHERE alpha_id IS NOT NULL AND corr_status IN ('pending', 'failed') "
                    "AND (focus_id = ? OR cand_id IN (SELECT parent_cand FROM super_focus WHERE focus_id = ?))", (fid, fid))]
                now = datetime.now(timezone.utc).isoformat(timespec="seconds")
                for alpha_id in ids:
                    conn.execute("INSERT INTO alpha_corr(alpha_id, source, status, requested_at) VALUES (?, 'manual', "
                                 "'requested', ?) ON CONFLICT(alpha_id) DO UPDATE SET status = 'requested', "
                                 "requested_at = excluded.requested_at WHERE alpha_corr.status NOT IN ('requested', 'running')",
                                 (alpha_id, now))
                return {"ok": True, "message": f"{len(ids)} correlation checks queued for focus {fid} (one at a time)."
                        if ids else "Nothing in this focus waits for a correlation check."}
            if body.get("stop"):
                conn.execute("UPDATE super_focus SET status = 'stopped' WHERE focus_id = ?", (int(body["stop"]),))
                conn.execute("UPDATE super_candidates SET status = 'cancelled' WHERE focus_id = ? AND status = 'queued'",
                             (int(body["stop"]),))
                return {"ok": True, "message": "Focus stopped; running simulations are still collected."}
            req: dict[str, Any] = {}
            if body.get("cand_id"):
                req["cand_id"] = int(body["cand_id"])
            elif str(body.get("alpha_id") or "").strip():
                req["alpha_id"] = str(body["alpha_id"]).strip()
            else:
                return {"ok": False, "message": "Pick a SuperAlpha (Focus button) or type a SuperAlpha id."}
            try:
                target = float(body.get("target") or 0.25)
            except ValueError:
                return {"ok": False, "message": "Target correlation must be a number like 0.25."}
            if not 0 < target < 1:
                return {"ok": False, "message": "Target correlation must be between 0 and 1."}
            req["target"] = target
            row = conn.execute("SELECT value FROM agent_state WHERE key = 'super_focus_requests'").fetchone()
            queue = json.loads(row[0]) if row and row[0] else []
            queue.append(req)
            self._set(conn, "super_focus_requests", json.dumps(queue))
            self._set(conn, "super_desired", "run")
            alive = self.heartbeat(conn)["alive"]
            return {"ok": True, "message": "Focus requested: the lab measures which of your submitted SuperAlphas it "
                                           "correlates with, then narrows it round by round."
                                           + ("" if alive else " Start the lab: the agent is not running.")}
        finally:
            conn.close()

    def _super_choices(self, conn: sqlite3.Connection) -> list[dict[str, Any]]:
        """Every region / delay your account can simulate, with how many submitted alphas you have there."""
        try:
            pairs = sorted({(c.region, c.delay) for c in combos(conn)})
        except Exception:
            pairs = []
        own = {(r[0], r[1]): r[2] for r in conn.execute(
            "SELECT region, delay, COUNT(*) FROM alphas WHERE status = 'ACTIVE' AND type = 'REGULAR' GROUP BY 1, 2")}
        sup = {(r[0], r[1]): r[2] for r in conn.execute(
            "SELECT region, delay, COUNT(*) FROM alphas WHERE type = 'SUPER' GROUP BY 1, 2")}
        return [{"key": f"{r}:{d}", "region": r, "delay": d, "own": own.get((r, d), 0), "supers": sup.get((r, d), 0)}
                for r, d in pairs]

    def save_super_scope(self, body: dict[str, Any]) -> dict[str, Any]:
        conn = self.conn()
        try:
            valid = {c["key"] for c in self._super_choices(conn)}
            targets = body.get("targets")
            overrides = load_overrides(conn)
            if targets in (None, "auto", []):
                overrides.pop("superalpha.targets", None)
            else:
                clean = []
                for item in targets:
                    key = str(item).upper().replace(" ", "")
                    if key not in valid:
                        return {"ok": False, "message": f"{key} is not a region / delay your account can simulate"}
                    clean.append(key)
                overrides["superalpha.targets"] = clean[:12]
            pool = str(body.get("pool") or "")
            if pool in ("own", "others", "all", "mixed"):
                overrides["superalpha.pool"] = pool
            if "neutralizations" in body:
                try:
                    overrides["superalpha.neutralizations"] = self._clean_neutralizations(conn, body.get("neutralizations"))
                except ValueError as exc:
                    return {"ok": False, "message": str(exc)}
            self._set(conn, "overrides", json.dumps(overrides))
            return {"ok": True, "message": "Saved. The running lab switches within seconds; waiting selections and queued "
                                           "SuperAlphas from another pool are dropped, those for other regions wait."}
        finally:
            conn.close()

    def super_action(self, action: str) -> dict[str, Any]:
        conn = self.conn()
        try:
            if action == "stop":
                self._set(conn, "super_desired", "stop")
                return {"ok": True, "message": "SuperAlpha lab: stop requested. Running simulations are still collected."}
            if action != "start":
                return {"ok": False, "message": "unknown action"}
            self._set(conn, "super_desired", "run")
            if self.heartbeat(conn)["alive"]:
                return {"ok": True, "message": "SuperAlpha lab started inside the running agent."}
            if self.session()["seconds_left"] < 120:
                return {"ok": False, "message": "Your BRAIN session has expired. Press Log in (top of the page) first."}
            self._spawn(("--super-only",))
            return {"ok": True, "message": "Agent starting with the SuperAlpha lab only. Regular alphas stay off until you "
                                           "press Start agent at the top of the page."}
        finally:
            conn.close()

    def super_selection(self, body: dict[str, Any]) -> dict[str, Any]:
        from vault.agent.superalpha import expr_key, selection_problem

        expression = str(body.get("expression") or "").replace("\r\n", "\n").strip()
        region = str(body.get("region") or "").strip().upper()
        handling = str(body.get("handling") or "POSITIVE").upper()
        try:
            delay = int(body.get("delay", 1))
        except (TypeError, ValueError):
            return {"ok": False, "message": "Delay must be 0 or 1."}
        if not expression or not region:
            return {"ok": False, "message": "Region and a selection expression are needed."}
        if handling not in ("POSITIVE", "NON_ZERO", "NON_NAN"):
            return {"ok": False, "message": "Handling must be POSITIVE, NON_ZERO or NON_NAN."}
        problem = selection_problem(expression)
        conn = self.conn()
        try:
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            cur = conn.execute(
                "INSERT OR IGNORE INTO super_selections(region, delay, handling, expression, expr_key, source, rationale, "
                "status, error, priority, created_at) VALUES (?, ?, ?, ?, ?, 'manual', ?, ?, ?, 100, ?)",
                (region, delay, handling, expression, expr_key(expression), (body.get("rationale") or "")[:600] or None,
                 "error" if problem else "new", problem, now))
            if not cur.rowcount:
                return {"ok": False, "message": "That selection was already tried for this region and delay."}
            if problem:
                return {"ok": False, "message": f"Not sent: {problem}"}
            return {"ok": True, "message": "Queued: the running lab counts it within seconds (limit 999) and simulates it "
                                           "with its best combos if the count is in range."}
        except sqlite3.OperationalError as exc:
            return {"ok": False, "message": f"Start the agent once so the SuperAlpha tables exist ({exc})."}
        finally:
            conn.close()

    # -- SPC lab ------------------------------------------------------------------------------

    def _gemini_key(self) -> str | None:
        return (env_file_values(self.env_file()).get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY") or "").strip() or None

    def _spc_chain(self, conn: sqlite3.Connection):
        cfg = load_agent_config(conn, self.settings.root)
        return build_chain(get_path(cfg, "research", {}) or {}, env_file=self.env_file())

    def spc_view(self) -> dict[str, Any]:
        conn = self.conn()
        try:
            if not self._spc_swept:
                # A test runs in a thread of the dashboard. One that was running when the dashboard closed left its
                # prompt on "testing" for good: no button worked on it any more. Found once, when the tab opens.
                self._spc_swept = True
                conn.execute("UPDATE spc_prompts SET status = 'draft', note = ? WHERE status = 'testing'",
                             ("The test was interrupted (the dashboard was closed while it ran). Press Test again.",))
            # the providers are built from the config and .env: not again on every 5-second refresh of the page
            others = self.cached("spc testers", 20, lambda: [p.name for p in self._spc_chain(conn).providers if p.available()])
            return {**spc.view(conn, self.settings.root), "gemini": bool(self._gemini_key()), "testers": others,
                    "draft": self.spc_draft}
        finally:
            conn.close()

    def spc_action(self, body: dict[str, Any]) -> dict[str, Any]:
        action = str(body.get("action") or "")
        conn = self.conn()
        try:
            if action == "add":
                added = spc.add_from_library(conn, 6)
                return {"ok": bool(added), "message": f"{added} prompts added from the library." if added else "The library has no more prompts."}
            if action == "draft":
                return self._spc_draft(conn)
            pid = int(body.get("prompt_id") or 0)
            row = conn.execute("SELECT * FROM spc_prompts WHERE prompt_id = ?", (pid,)).fetchone()
            if row is None:
                return {"ok": False, "message": "No such prompt."}
            if action == "open":
                return {"ok": True, "prompt": {k: row[k] for k in ("prompt_id", "name", "text", "sample_output", "model", "status",
                                                                  "frequency", "region", "sector", "note", "submitted_at")},
                        "report": json.loads(row["report_json"] or "null")}
            if action == "save":
                text = str(body.get("text") or "").strip()
                limit = spc.rules(self.settings.root)["max_prompt_chars"]
                if not text or len(text) > limit:
                    return {"ok": False, "message": f"The prompt text must have 1 to {limit:,} characters (it has {len(text):,})."}
                if text != row["text"]:      # outputs of the old text say nothing about the new one
                    conn.execute("UPDATE spc_prompts SET text = ?, status = 'draft', sample_output = NULL, report_json = NULL, "
                                 "stability = NULL, updated_at = ? WHERE prompt_id = ?", (text, spc.now_iso(), pid))
                return {"ok": True, "message": "Prompt text saved. Test it again: earlier outputs belonged to the old text."}
            if action == "paste":
                output = str(body.get("output") or "")
                if not output.strip():
                    return {"ok": False, "message": "Paste the model's output first."}
                result = spc.record_output(conn, pid, output, "pasted", str(body.get("model") or "").strip()[:100] or None)
                return {"ok": True, "message": SPC_SAID[result["status"]], **result}
            if action == "test":
                return self._spc_test(conn, row)
            if action == "submitted":
                conn.execute("UPDATE spc_prompts SET submitted_at = ? WHERE prompt_id = ?",
                             (spc.now_iso() if body.get("on") else None, pid))
                return {"ok": True, "message": "Marked as submitted." if body.get("on") else "Mark removed."}
            if action == "remove":
                conn.execute("DELETE FROM spc_runs WHERE prompt_id = ?", (pid,))
                conn.execute("DELETE FROM spc_prompts WHERE prompt_id = ?", (pid,))
                return {"ok": True, "message": "Prompt removed."}
            return {"ok": False, "message": "Unknown action."}
        finally:
            conn.close()

    def _spc_test(self, conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
        """Gemini with Google Search first (its free key allows it). When Gemini has no key or does not answer, the
        providers of the Settings tab are asked in their order: Claude searches the web, the others answer without."""
        key = self._gemini_key()
        chain = self._spc_chain(conn)
        if not key and not any(p.available() for p in chain.providers):
            return {"ok": False, "message": "No LLM can run the test. Add a key under Settings (the free Gemini key also "
                                            "searches the web), or run the prompt in the chat of your model and paste the output here."}
        pid, text = row["prompt_id"], row["text"]
        if pid in self._spc_running:
            return {"ok": False, "message": "This prompt is being tested."}
        before = row["status"] if row["status"] != "testing" else "draft"      # "testing" without a thread: left over
        self._spc_running.add(pid)
        conn.execute("UPDATE spc_prompts SET status = 'testing', note = NULL WHERE prompt_id = ?", (pid,))

        def work() -> None:
            own = self.conn()
            problems: list[str] = []
            try:
                output = model = source = note = None
                if key:
                    try:
                        if self._gemini_model is None:
                            self._gemini_model = build_chain({"providers": [{"name": "gemini"}]},
                                                             env_file=self.env_file()).providers[0].pick_model()
                        output, model, source = spc.run_gemini(text, key, self._gemini_model), self._gemini_model, "gemini"
                    except Exception as exc:
                        problems.append(f"Gemini with Google Search: {str(exc)[:200]}")
                if output is None:
                    reply = chain.ask_text(spc.TEST_SYSTEM, text, "review", web=True,
                                           on_error=lambda name, message: problems.append(f"{name}: {message[:160]}"))
                    web = bool(reply.data.get("web"))
                    output, model, source = reply.data.get("text"), reply.model, reply.provider + ("" if web else " (no web search)")
                    note = ((f"{problems[0]}. " if problems and problems[0].startswith("Gemini") else "")
                            + f"Run on {reply.provider} ({reply.model}) "
                            + ("with web search." if web else "WITHOUT web search: the format check counts, but the stocks come "
                               "from the model's memory, not from today's facts. Compare stability only between runs of one kind."))
                if not str(output or "").strip():      # an empty answer is a failed test, not an output to validate
                    raise ValueError(f"{source or 'the model'} returned an empty answer")
                # the note first: the status leaves 'testing' in record_output, and a reader must find both together
                own.execute("UPDATE spc_prompts SET note = ? WHERE prompt_id = ?", (note, pid))
                spc.record_output(own, pid, output, source, model)
            except Exception as exc:  # the prompt goes back to where it was, with the reason
                reason = "; ".join(problems) or str(exc)
                own.execute("UPDATE spc_prompts SET status = ?, note = ? WHERE prompt_id = ?",
                            (before, f"Test failed: {reason[:500]}", pid))
            finally:
                self._spc_running.discard(pid)
                own.close()

        threading.Thread(target=work, daemon=True).start()
        return {"ok": True, "message": ("Running the prompt on Gemini with Google Search" if key else "Running the prompt on your "
                                        "LLM providers") + "; if it does not answer, the next provider runs it. This takes a minute or two."}

    def _spc_draft(self, conn: sqlite3.Connection) -> dict[str, Any]:
        if self.spc_draft.get("state") == "running":
            return {"ok": False, "message": "Already drafting."}
        cfg = load_agent_config(conn, self.settings.root)
        current = spc.view(conn, self.settings.root)
        self.spc_draft = {"state": "running"}

        def work() -> None:
            own = self.conn()
            try:
                chain = build_chain(get_path(cfg, "research", {}) or {}, env_file=self.env_file())
                theses = spc.draft_theses(chain, current["prompts"], current["coverage"]["missing_segments"])
                base = own.execute("SELECT COALESCE(MAX(prompt_id), 0) FROM spc_prompts").fetchone()[0]
                for i, thesis in enumerate(theses, 1):
                    spc.insert(own, {**thesis, "id": f"ai_{base + i}"}, "ai")
                self.spc_draft = {"state": "done", "added": len(theses)}
            except Exception as exc:
                self.spc_draft = {"state": "error", "message": str(exc)[:300]}
            finally:
                own.close()

        threading.Thread(target=work, daemon=True).start()
        return {"ok": True, "message": "Asking the LLM chain for new theses."}

    def toggle_idea(self, idea_id: str, enabled: bool) -> dict[str, Any]:
        conn = self.conn()
        try:
            conn.execute("UPDATE agent_ideas SET enabled = ? WHERE idea_id = ?", (int(enabled), idea_id))
            return {"ok": True, "message": "Applies when the agent next starts."}
        finally:
            conn.close()

    def start_ideate(self) -> dict[str, Any]:
        if not self._ideate_lock.acquire(blocking=False):
            return {"ok": False, "message": "Already asking Claude."}
        self.ideate_status = {"state": "running"}

        def work() -> None:
            from vault.agent.researcher import ResearcherError, ideate
            try:
                conn = db.connect(self.settings.db_path)
                try:
                    result = ideate(conn, load_agent_config(conn))
                finally:
                    conn.close()
                self.ideate_status = {"state": "done", "accepted": result["accepted"], "rejected": len(result["rejected"])}
            except ResearcherError as exc:
                self.ideate_status = {"state": "error", "message": str(exc)}
            except Exception as exc:  # keep the dashboard alive whatever happens
                self.ideate_status = {"state": "error", "message": f"{type(exc).__name__}: {exc}"}
            finally:
                self._ideate_lock.release()

        threading.Thread(target=work, daemon=True).start()
        return {"ok": True, "message": "Asking Claude for new ideas."}


def make_handler(api: Api, allowed_hosts: set[str]):
    class Handler(BaseHTTPRequestHandler):
        server_version = "VaultDashboard"

        def log_message(self, format: str, *args: Any) -> None:  # quiet
            logger.debug("dashboard: " + format, *args)

        def _send(self, status: int, body: bytes, content_type: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self' 'unsafe-inline'; img-src 'self' data:")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data: Any, status: int = 200) -> None:
            self._send(status, json.dumps(data, default=str).encode())

        def _host_ok(self) -> bool:
            return (self.headers.get("Host") or "").lower() in allowed_hosts

        def do_GET(self) -> None:
            if not self._host_ok():
                return self._json({"error": "forbidden host"}, 403)
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            try:
                if url.path in ("/", "/index.html"):
                    page = PAGE.read_text(encoding="utf-8").replace("__TOKEN__", api.token)
                    return self._send(200, page.encode(), "text/html")
                if url.path == "/api/overview":
                    return self._json(api.overview())
                if url.path in ("/api/report", "/api/report.md"):
                    try:
                        days = int(query.get("days", ["1"])[0])
                    except ValueError:
                        days = 1
                    out = api.report(days)
                    if url.path.endswith(".md"):
                        body = out["markdown"].encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "text/markdown; charset=utf-8")
                        self.send_header("Content-Disposition", f'attachment; filename="alpha_vault_report_{out["today"]}.md"')
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return None
                    return self._json(out)
                if url.path in ("/api/candidates", "/api/candidates.csv"):
                    one = lambda k: (query.get(k, [""])[0] or None)  # noqa: E731
                    filters = {"region": one("region"), "category": one("category"), "q": one("q"), "sort": one("sort")}
                    if url.path.endswith(".csv"):
                        view_ = query.get("view", ["allpass"])[0]
                        self.send_response(200)
                        body = api.candidates_csv(view_, **filters).encode("utf-8-sig")
                        self.send_header("Content-Type", "text/csv; charset=utf-8")
                        self.send_header("Content-Disposition", f'attachment; filename="alphas_{re.sub("[^a-z]", "", view_)}.csv"')
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return None
                    return self._json(api.candidates(query.get("view", ["ready"])[0], int(query.get("limit", ["100"])[0]),
                                                     **filters))
                if url.path == "/api/ideas":
                    return self._json(api.ideas())
                if url.path == "/api/settings":
                    return self._json(api.settings_view())
                if url.path == "/api/research":
                    return self._json(api.research())
                if url.path == "/api/super":
                    return self._json(api.super_view())
                if url.path == "/api/explore":
                    return self._json(api.explore_view())
                if url.path == "/api/providers":
                    return self._json(api.providers_view())
                if url.path == "/api/spc":
                    return self._json(api.spc_view())
                if url.path == "/api/robust":
                    return self._json(api.robust_view())
                if url.path == "/api/osmosis":
                    return self._json(api.osmosis_view())
                if url.path == "/api/code":
                    return self._json(api.code_view())
                if url.path == "/api/aqp":
                    return self._json(api.aqp_view())
                if url.path == "/api/login":
                    return self._json({**api.session(), **api.login.state()})
                return self._json({"error": "not found"}, 404)
            except sqlite3.OperationalError as exc:
                return self._json({"error": f"database busy or not ready: {exc}"}, 503)

        def do_POST(self) -> None:
            if not self._host_ok() or not secrets.compare_digest(self.headers.get("X-Vault-Token") or "", api.token):
                return self._json({"error": "forbidden"}, 403)
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}") if length else {}
            except ValueError:
                return self._json({"error": "bad JSON"}, 400)
            path = urlsplit(self.path).path
            try:
                if path == "/api/settings":
                    return self._json(api.save_settings(dict(body.get("changes") or {})))
                if path.startswith("/api/agent/"):
                    return self._json(api.agent_action(path.rsplit("/", 1)[1]))
                if path == "/api/ideas/toggle":
                    return self._json(api.toggle_idea(str(body.get("idea_id")), bool(body.get("enabled"))))
                if path == "/api/ideate":
                    return self._json(api.start_ideate())
                if path == "/api/providers":
                    return self._json(api.save_providers(body.get("providers")))
                if path == "/api/providers/claude":
                    return self._json(api.add_claude())
                if path == "/api/providers/key":
                    return self._json(api.save_key(str(body.get("key_env") or ""), body.get("value")))
                if path == "/api/providers/models":
                    return self._json(api.provider_models(str(body.get("name") or "")))
                if path == "/api/providers/test":
                    return self._json(api.provider_test(str(body.get("name") or "")))
                if path == "/api/learn":
                    return self._json(api.start_learn())
                if path == "/api/spc":
                    return self._json(api.spc_action(dict(body)))
                if path == "/api/sync":
                    return self._json(api.start_sync(str(body.get("kind") or "")))
                if path == "/api/platform/sync":
                    return self._json(api.start_platform_sync())
                if path == "/api/super/action":
                    return self._json(api.super_action(str(body.get("action") or "")))
                if path == "/api/super/selection":
                    return self._json(api.super_selection(dict(body)))
                if path == "/api/super/scope":
                    return self._json(api.save_super_scope(dict(body)))
                if path == "/api/super/focus":
                    return self._json(api.super_focus(dict(body)))
                if path == "/api/robust":
                    return self._json(api.robust_action(dict(body)))
                if path == "/api/osmosis":
                    return self._json(api.osmosis_action(dict(body)))
                if path == "/api/code":
                    return self._json(api.code_action(dict(body)))
                if path == "/api/direction":
                    return self._json(api.direction_action(dict(body)))
                if path == "/api/aqp":
                    return self._json(api.aqp_action(dict(body)))
                if path == "/api/corr":
                    return self._json(api.request_corr(str(body.get("alpha_id") or "")))
                if path == "/api/focus":
                    return self._json(api.save_focus(dict(body)))
                if path == "/api/program":
                    return self._json(api.program_action(dict(body)))
                if path == "/api/universe-test":
                    return self._json(api.request_universe_tests(str(body.get("alphas") or "")))
                if path == "/api/login/password":
                    return self._json(api.login.password(body.get("email"), body.get("password"), bool(body.get("use_saved"))))
                if path == "/api/login/biometrics":
                    return self._json(api.login.biometrics())
                if path == "/api/login/reset":
                    return self._json(api.login.reset())
                if path == "/api/login/cookie":
                    return self._json(api.login.cookie(body.get("token")))
                return self._json({"error": "not found"}, 404)
            except (ValueError, TypeError, AttributeError, ScopeError) as exc:
                return self._json({"ok": False, "message": str(exc)}, 400)
            except sqlite3.OperationalError as exc:
                return self._json({"ok": False, "message": "The agent was writing to the database, so nothing was saved. "
                                                           f"Press the button once more. ({exc})"}, 503)

    return Handler


class LocalServer(ThreadingHTTPServer):
    """The standard server asks the system for the full name of its address when it starts. For 127.0.0.1 that
    answer is never used, and on some computers (Macs above all) the question takes many seconds."""

    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def serve(settings: Settings, port: int = 8765, open_browser: bool = True) -> None:
    db.connect(settings.db_path).close()  # make sure the schema is current
    api = Api(settings)
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    url = f"http://127.0.0.1:{port}/"
    try:
        server = LocalServer(("127.0.0.1", port), make_handler(api, hosts))
    except OSError:       # the port is taken: almost always this dashboard, started before
        print(f"Port {port} is in use. If the dashboard is already running, it is at {url}")
        if open_browser:
            webbrowser.open(url)
        return
    threading.Thread(target=api.warm, daemon=True).start()
    print(f"Dashboard: {url}  (Ctrl+C to stop; the agent keeps running)")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
