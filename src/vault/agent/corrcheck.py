"""Correlation checks, only when you press Check corr, strictly one alpha at a time.

Owner decisions 2026-11-18: nothing is checked automatically; a check measures both self correlation
(`GET /alphas/<id>/correlations/self`, for a SuperAlpha against your submitted SuperAlphas of the same
region) and production correlation (`.../correlations/prod`). BRAIN computes correlations in the background
and gets very slow when several are asked for at once, so the whole agent works through one queue: one
alpha, self then prod, until BRAIN answers, then the next request.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from typing import TYPE_CHECKING, Any

import requests

from vault.client.throttle import parse_retry_after
from vault.storage.db import Transaction

if TYPE_CHECKING:
    from vault.agent.engine import Engine

logger = logging.getLogger(__name__)


class CorrChecker:
    def __init__(self, engine: "Engine"):
        self.e = engine
        self.conn: sqlite3.Connection = engine.conn
        self.job: dict[str, Any] | None = None

    def c(self, key: str, default: Any = None) -> Any:
        return self.e.c(f"correlation.{key}", default)

    def limits(self) -> tuple[float | None, float | None]:
        """Your bars for a regular alpha's verdict (config/rules.yaml)."""
        rules = self.e.rules or {}
        out = []
        for key in ("self_correlation_max", "prod_correlation_max"):
            v = rules.get(key)
            out.append(float(v) if isinstance(v, (int, float)) else None)
        return out[0], out[1]

    def recover(self) -> None:
        """At start: checks you asked for that were interrupted go back in the queue; checks the agent once
        started on its own (before 2026-11-18) are dropped."""
        with Transaction(self.conn):
            self.conn.execute("DELETE FROM alpha_corr WHERE status IN ('requested', 'running') AND source != 'manual'")
            self.conn.execute("UPDATE alpha_corr SET status = 'requested' WHERE status = 'running'")

    def waiting(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM alpha_corr WHERE status = 'requested'").fetchone()[0] or 0

    def summary(self) -> dict[str, Any]:
        job = self.job
        return {"running": job["alpha_id"] if job else None, "kind": job["kind"] if job else None,
                "minutes": round((self.e.clock() - job["since"]) / 60, 1) if job else None, "waiting": self.waiting()}

    def step(self) -> bool:
        if self.job is None:
            row = self.conn.execute("SELECT alpha_id FROM alpha_corr WHERE status = 'requested' ORDER BY requested_at "
                                    "LIMIT 1").fetchone()
            if row is None:
                return False
            now = self.e.clock()
            self.job = {"alpha_id": row[0], "kind": "self", "since": now, "start": now, "next": now, "tries": 0}
            self.conn.execute("UPDATE alpha_corr SET status = 'running' WHERE alpha_id = ?", (row[0],))
        job = self.job
        if self.e.clock() < job["next"]:
            return False
        try:
            resp = self.e.client.send_once("GET", f"/alphas/{job['alpha_id']}/correlations/{job['kind']}")
        except (requests.ConnectionError, requests.Timeout):
            job["next"] = self.e.clock() + 30
            return False
        retry = parse_retry_after(resp.headers.get("Retry-After"))
        body = None
        if resp.status_code == 200 and resp.text.strip():
            try:
                body = resp.json()
            except ValueError:
                body = None
        computing = (resp.status_code == 200 and retry and not (body and "max" in body)) or resp.status_code == 429
        if computing and self.e.clock() - job["since"] < float(self.c("wait_minutes", 90)) * 60:
            job["tries"] += 1
            job["next"] = self.e.clock() + min(max(retry or 5.0, 5.0) * (1 + job["tries"] // 6), 60.0)
            return False
        result = body if (body and "max" in body) else None
        if job["kind"] == "self":
            job.update(self_body=result, kind="prod", since=self.e.clock(), next=self.e.clock(), tries=0)
            return True
        self.finish(job, job.get("self_body"), result)
        self.job = None
        return True

    def finish(self, job: dict[str, Any], self_body: dict[str, Any] | None, prod_body: dict[str, Any] | None) -> None:
        alpha_id = job["alpha_id"]
        top = [[r[0], r[5]] for r in ((self_body or {}).get("records") or []) if isinstance(r, list) and len(r) > 5][:10]
        self_max, prod_max = (self_body or {}).get("max"), (prod_body or {}).get("max")
        ok = self_body is not None or prod_body is not None
        seconds = round(self.e.clock() - job["start"], 1)
        with Transaction(self.conn):
            self.conn.execute("UPDATE alpha_corr SET status = ?, self_max = ?, prod_max = ?, top_json = ?, checked_at = ?, "
                              "seconds = ? WHERE alpha_id = ?", ("done" if ok else "failed", self_max, prod_max,
                                                                 json.dumps(top), self.e.now_iso(), seconds, alpha_id))
            self._apply_super(alpha_id, self_max, prod_max, top, ok)
            self._apply_agent(alpha_id, self_max, prod_max, ok)
        logger.info("correlation of %s: self %s, prod %s (%.0f s)", alpha_id, self_max, prod_max, seconds)

    def _apply_super(self, alpha_id: str, self_max: float | None, prod_max: float | None, top: list, ok: bool) -> None:
        lab = self.e.superlab
        for row in self.conn.execute("SELECT cand_id, score FROM super_candidates WHERE alpha_id = ?", (alpha_id,)).fetchall():
            corr = lab.focus.metric(self_max, prod_max)
            final = row["score"]
            if final is not None and corr is not None:
                free = float(lab.c("corr_free", 0.3))
                final = round(final * max(0.0, 1 - float(lab.c("corr_weight", 1.0)) * max(0.0, corr - free)), 4)
            self.conn.execute(
                "UPDATE super_candidates SET self_corr = COALESCE(?, self_corr), prod_corr = COALESCE(?, prod_corr), "
                "corr_top_json = COALESCE(?, corr_top_json), final_score = ?, corr_status = ? WHERE cand_id = ?",
                (self_max, prod_max, json.dumps(top) if self_max is not None else None, final,
                 "done" if ok else "failed", row["cand_id"]))

    def _apply_agent(self, alpha_id: str, self_max: float | None, prod_max: float | None, ok: bool) -> None:
        s_lim, p_lim = self.limits()
        for row in self.conn.execute("SELECT cand_id, verdict FROM agent_candidates WHERE alpha_id = ?", (alpha_id,)).fetchall():
            if self_max is not None:
                self.conn.execute("UPDATE agent_candidates SET self_corr = ? WHERE cand_id = ?", (self_max, row["cand_id"]))
            if row["verdict"] != "checking":
                continue
            fails = []
            if s_lim is not None and isinstance(self_max, (int, float)) and self_max >= s_lim:
                fails.append("SELF_CORRELATION")
            if p_lim is not None and isinstance(prod_max, (int, float)) and prod_max >= p_lim:
                fails.append("PROD_CORRELATION")
            if fails:
                verdict, error = "check_failed", None
            elif not ok or self_max is None or s_lim is None:
                verdict, error = "unverified", ("BRAIN gave no correlation in time" if not ok or self_max is None
                                                else "set self_correlation_max in config/rules.yaml to get a verdict")
            else:
                verdict, error = "ready", None
            self.conn.execute("UPDATE agent_candidates SET verdict = ?, fails = ?, error = ? WHERE cand_id = ?",
                              (verdict, ",".join(fails), error, row["cand_id"]))
            label = f"self {self_max}, prod {prod_max}"
            if verdict == "ready":
                self.e.event("info", f"READY TO SUBMIT: {alpha_id} ({label})")
            elif verdict == "check_failed":
                self.e.event("info", f"{alpha_id} correlation too high ({label}): {', '.join(fails)}")
            else:
                self.e.event("warning", f"{alpha_id}: {error}; listed as unverified")
