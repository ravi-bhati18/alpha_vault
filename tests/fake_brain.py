"""A tiny in-memory imitation of GET /users/self/alphas, enforcing the limits seen in discovery."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qsl, urlsplit

TZ = timezone(timedelta(hours=-5))


def make_alphas(n: int, start: datetime, step_seconds: float, status: str = "ACTIVE", prefix: str = "A") -> list[dict]:
    alphas = []
    for i in range(n):
        created = start + timedelta(seconds=int(i * step_seconds))
        alphas.append({
            "id": f"{prefix}{i:05d}",
            "type": "REGULAR",
            "status": status,
            "hidden": False,
            "dateCreated": created.astimezone(TZ).isoformat(),
            "dateModified": created.astimezone(TZ).isoformat(),
            "settings": {"region": "USA", "delay": 1, "universe": "TOP3000"},
            "regular": {"code": f"rank(x{i})", "operatorCount": 1},
            "is": {"sharpe": 1.0 + i / 1000, "fitness": 0.5, "checks": [{"name": "LOW_SHARPE", "result": "PASS"}]},
        })
    return alphas


class FakeAlphaServer:
    def __init__(self, alphas: list[dict], offset_cap: int = 1000, page_max: int = 100):
        self.alphas = alphas
        self.offset_cap = offset_cap
        self.page_max = page_max
        self.calls = 0
        self.interrupt_on_call: int | None = None

    def __call__(self, request):
        self.calls += 1
        if self.interrupt_on_call is not None and self.calls == self.interrupt_on_call:
            raise KeyboardInterrupt
        params = dict(parse_qsl(urlsplit(request.url).query))
        rows = self.alphas
        if "hidden" in params:
            rows = [a for a in rows if a.get("hidden") == (params["hidden"] == "true")]
        elif "status" not in params:
            # Conservative model: the unfiltered list may skip hidden alphas.
            rows = [a for a in rows if not a.get("hidden")]
        if "status" in params:
            rows = [a for a in rows if a["status"] == params["status"]]
        if "is.sharpe>" in params:
            rows = [a for a in rows if a["is"]["sharpe"] >= float(params["is.sharpe>"])]
        if "dateModified>" in params and not getattr(self, "ignore_modified", False):
            since = datetime.fromisoformat(params["dateModified>"])
            rows = [a for a in rows if datetime.fromisoformat(a["dateModified"]) >= since]
        if "dateCreated>" in params:
            lo = datetime.fromisoformat(params["dateCreated>"])
            rows = [a for a in rows if datetime.fromisoformat(a["dateCreated"]) >= lo]
        if "dateCreated<" in params:
            hi = datetime.fromisoformat(params["dateCreated<"])
            rows = [a for a in rows if datetime.fromisoformat(a["dateCreated"]) <= hi]
        rows = sorted(rows, key=lambda a: datetime.fromisoformat(a["dateCreated"]),
                      reverse=params.get("order") == "-dateCreated")
        offset = int(params.get("offset", 0))
        limit = min(int(params.get("limit", 10)), self.page_max)
        if offset > self.offset_cap:
            return (400, ["Cannot display more than the first 1,000 alphas."], {})
        return (200, {"count": min(len(rows), 10000), "results": rows[offset:offset + limit]}, {})
