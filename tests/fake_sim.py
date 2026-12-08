"""In-memory imitation of BRAIN's simulation flow: POST /simulations, progress polling with
Retry-After, children, GET /alphas/<id>, PnL recordsets and the submission check."""

from __future__ import annotations

import json
import random
from datetime import date, timedelta
from typing import Any, Callable
from urllib.parse import urlsplit

Stats = dict[str, Any]


def make_alpha(alpha_id: str, payload: dict[str, Any], stats: Stats) -> dict[str, Any]:
    sharpe, fitness, turnover = stats.get("sharpe", 0.1), stats.get("fitness", 0.05), stats.get("turnover", 0.2)
    checks = [
        {"name": "LOW_SHARPE", "result": "PASS" if sharpe >= 1.58 else "FAIL", "limit": 1.58, "value": sharpe},
        {"name": "LOW_FITNESS", "result": "PASS" if fitness >= 1.0 else "FAIL", "limit": 1.0, "value": fitness},
        {"name": "HIGH_TURNOVER", "result": "PASS" if turnover <= 0.7 else "FAIL", "limit": 0.7, "value": turnover},
        {"name": "SELF_CORRELATION", "result": "PENDING"},
        {"name": "PROD_CORRELATION", "result": "PENDING"},
    ]
    checks += list(stats.get("checks") or [])        # region gates (Japan, Robust Universe ...) when a test sets them
    alpha = {
        "id": alpha_id, "type": payload.get("type", "REGULAR"), "status": "UNSUBMITTED", "hidden": False,
        "dateCreated": "2026-11-16T00:00:00-05:00", "settings": payload["settings"],
        "is": {"sharpe": sharpe, "fitness": fitness, "turnover": turnover, "returns": 0.05, "drawdown": 0.03,
               "margin": stats.get("margin", 0.0005), "checks": checks},
    }
    if payload.get("type") == "SUPER":
        alpha["selection"] = {"code": payload["selection"], "description": None}
        alpha["combo"] = {"code": payload["combo"], "description": None}
    else:
        alpha["regular"] = {"code": payload["regular"], "operatorCount": 1}
    for part in ("train", "test"):      # the split BRAIN reports when a test period is set
        if part in stats:
            alpha[part] = {"sharpe": stats[part]}
    return alpha


def pnl_recordset(seed: Any, days: int = 400, like: list[float] | None = None) -> dict[str, Any]:
    rng = random.Random(str(seed))
    daily = like if like is not None else [rng.gauss(0, 1) for _ in range(days)]
    total, records = 0.0, []
    for i, change in enumerate(daily):
        total += change
        records.append([(date(2025, 1, 1) + timedelta(days=i)).isoformat(), total])
    return {"schema": {"name": "pnl", "properties": [{"name": "date"}, {"name": "pnl"}]}, "records": records}


class FakeSimServer:
    def __init__(self, stats_fn: Callable[[str, dict[str, Any]], Stats]):
        self.stats_fn = stats_fn
        self.sims: dict[str, dict[str, Any]] = {}
        self.alphas: dict[str, dict[str, Any]] = {}
        self.pnl: dict[str, dict[str, Any]] = {}       # alpha id -> recordset override
        self.turnover: dict[str, dict[str, Any]] = {}  # alpha id -> /recordsets/turnover body (404 when not set)
        self.check_fail: dict[str, str] = {}           # alpha id -> failing check name
        self.patches: dict[str, Any] = {}              # alpha id -> last PATCH body (properties)
        self.posted = 0
        self.max_running: int | None = None
        # SuperAlpha "Run Selection": selection expression -> (count, ids) or an error message
        self.selection_fn: Callable[[str, dict[str, Any]], Any] | None = None
        self.selection_calls: list[dict[str, Any]] = []
        # alpha -> (self max, [[id, corr], ...], prod max) for /alphas/<id>/correlations/self|prod
        self.corr_fn: Callable[[dict[str, Any]], Any] | None = None
        self.payloads: list[Any] = []
        self.interrupt_after_posts: int | None = None
        # The daily limit (Learn page "Understanding simulation limits"): when set, every answer to POST /simulations
        # carries X-RateLimit-Limit / -Remaining / -Reset and each successful simulation is counted, unless
        # `free_fn(payload)` says the platform does not count it (only Alphas = 0 fields).
        self.daily_limit: int | None = None
        self.counted = 0
        self.free_fn: Callable[[dict[str, Any]], bool] | None = None
        self.reset_seconds = 36000
        self._n = 0

    def _id(self, prefix: str) -> str:
        self._n += 1
        return f"{prefix}{self._n:04d}"

    def running(self) -> int:
        return sum(1 for s in self.sims.values() if s.get("parent") is None and not s["done"])

    def quota_headers(self) -> dict[str, str]:
        if self.daily_limit is None:
            return {}
        return {"X-RateLimit-Limit": str(self.daily_limit), "X-RateLimit-Remaining": str(max(self.daily_limit - self.counted, 0)),
                "X-RateLimit-Reset": str(self.reset_seconds)}

    def handler(self, request):
        path, method = urlsplit(request.url).path, request.method
        if method == "POST" and path == "/simulations":
            if self.daily_limit is not None and self.counted >= self.daily_limit:
                return (429, {"detail": "SIMULATION_LIMIT_EXCEEDED"}, self.quota_headers())
            if self.max_running is not None and self.running() >= self.max_running:
                return (429, {"detail": "SIMULATION_LIMIT_EXCEEDED"}, self.quota_headers())
            if self.interrupt_after_posts is not None and self.posted >= self.interrupt_after_posts:
                raise KeyboardInterrupt
            body = json.loads(request.body)
            items = body if isinstance(body, list) else [body]
            self.payloads.append(body)
            self.posted += 1
            sim_id = self._id("S")
            children = []
            if isinstance(body, list):
                for payload in items:
                    child = self._id("C")
                    self.sims[child] = {"parent": sim_id, "payload": payload, "done": True}
                    children.append(child)
            self.sims[sim_id] = {"parent": None, "payload": None if children else items[0], "children": children,
                                 "polls": 0, "done": False}
            return (201, None, {"Location": f"/simulations/{sim_id}", **self.quota_headers()})
        if method == "GET" and path == "/simulations/super-selection" and self.selection_fn is not None:
            from urllib.parse import parse_qs
            params = {k: v[0] for k, v in parse_qs(urlsplit(request.url).query).items()}
            self.selection_calls.append(params)
            out = self.selection_fn(params["selection"], params)
            if isinstance(out, str):
                return (400, {"status": "ERROR", "message": out}, {})
            count, ids = out
            offset, limit = int(params.get("offset", 0)), int(params.get("limit", 10))
            page = [i if isinstance(i, dict) else {"id": i, "selected": False} for i in ids[offset:offset + limit]]
            return (200, {"count": count, "next": None, "previous": None, "results": page}, {})
        if method == "GET" and path.startswith("/simulations/"):
            sim = self.sims.get(path.rsplit("/", 1)[1])
            if sim is None:
                return (404, {"detail": "Not found."}, {})
            if sim["parent"] is None:
                sim["polls"] += 1
                if sim["polls"] < 2:
                    return (200, {"progress": 0.5}, {"Retry-After": "2"})
                sim["done"] = True
                if sim["children"]:
                    return (200, {"id": path, "status": "COMPLETE", "children": sim["children"]}, {})
            return (200, self._finished(sim), {})
        if method == "PATCH" and path.startswith("/alphas/"):
            import json as _json
            self.patches[path.split("/")[2]] = _json.loads(request.body)
            return (200, {"id": path.split("/")[2]}, {})
        if method == "GET" and path.startswith("/alphas/"):
            parts = path.split("/")
            alpha_id = parts[2]
            if len(parts) == 3:
                return (200, self.alphas[alpha_id], {}) if alpha_id in self.alphas else (404, {}, {})
            if parts[3] == "correlations":
                if self.corr_fn is not None:
                    self_max, top, prod_max = self.corr_fn(self.alphas[alpha_id])
                else:      # regular alphas: high when the test marked SELF_CORRELATION as failing
                    self_max = 0.9 if self.check_fail.get(alpha_id) == "SELF_CORRELATION" else 0.3
                    top, prod_max = [["REF1", self_max]], 0.4
                if parts[4] == "self":
                    records = [[i, None, "EQUITY", "USA", "TOP3000", v, 5.0, 0.1, 0.2, 4.0, 0.001] for i, v in top]
                    return (200, {"schema": {}, "records": records, "max": self_max, "min": -0.1}, {})
                return (200, {"schema": {}, "records": [], "max": prod_max, "min": -0.3}, {})
            if parts[3:] == ["recordsets", "pnl"]:
                return (200, self.pnl.get(alpha_id) or pnl_recordset(alpha_id), {})
            if parts[3:] == ["recordsets", "turnover"]:
                return (200, self.turnover[alpha_id], {}) if alpha_id in self.turnover else (404, {"detail": "Not found."}, {})
            if parts[3:] == ["check"]:
                alpha = self.alphas[alpha_id]
                checks = [dict(c) for c in alpha["is"]["checks"]]
                for check in checks:
                    if check["name"] in ("SELF_CORRELATION", "PROD_CORRELATION"):
                        failing = self.check_fail.get(alpha_id) == check["name"]
                        check.update(result="FAIL" if failing else "PASS", limit=0.7, value=0.9 if failing else 0.3)
                return (200, {"is": {"checks": checks}}, {})
        return None

    def _finished(self, sim: dict[str, Any]) -> dict[str, Any]:
        payload = sim["payload"]
        code = payload.get("regular") if payload.get("type", "REGULAR") == "REGULAR" else f"{payload['selection']} | {payload['combo']}"
        stats = self.stats_fn(code, payload["settings"])
        if stats.get("error"):
            return {"status": "ERROR", "message": stats["error"], "regular": payload.get("regular"),
                    "settings": payload["settings"]}
        if "alpha" not in sim:
            sim["alpha"] = self._id("AL")
            self.alphas[sim["alpha"]] = make_alpha(sim["alpha"], payload, stats)
            if self.free_fn is None or not self.free_fn(payload):      # "all successful simulations are counted"
                self.counted += 1
        return {"status": "COMPLETE", "alpha": sim["alpha"], "regular": payload.get("regular"), "settings": payload["settings"]}
