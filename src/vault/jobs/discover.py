"""`vault discover`: fetch one small page from each endpoint, archive it, report its shape.

Endpoints and parameters not in the reference material (the alpha list) are tried with a
few candidate parameter sets; the first one the server accepts wins and failures are kept
in the report so nothing is assumed.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from vault.client.brain import ApiError, BrainClient, RetryExhaustedError
from vault.storage.raw import RawArchive, meta_from_response, utc_now

logger = logging.getLogger(__name__)

JOB = "discover"


@dataclass
class ProbeResult:
    name: str
    method: str
    path: str
    params: dict[str, Any] | None = None
    ok: bool = False
    status: int | None = None
    duration_ms: float | None = None
    rate_limit: dict[str, Any] | None = None
    summary: dict[str, Any] = field(default_factory=dict)
    shape: Any = None
    raw_file: str | None = None
    failed_attempts: list[dict[str, Any]] = field(default_factory=list)
    body: Any = field(default=None, repr=False)

    def to_report(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("body")
        return data


def describe(value: Any, max_depth: int = 6, _depth: int = 0) -> Any:
    """Type skeleton of a JSON value: dict keys kept, lists shown by their first item."""
    if isinstance(value, dict):
        if _depth >= max_depth:
            return f"object[{len(value)} keys]"
        return {k: describe(v, max_depth, _depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        if not value:
            return []
        if _depth >= max_depth:
            return f"array[{len(value)}]"
        return [describe(value[0], max_depth, _depth + 1), f"... {len(value)} items"]
    if value is None:
        return "null"
    return type(value).__name__


def summarize(body: Any) -> dict[str, Any]:
    summary: dict[str, Any] = {"top_level_type": type(body).__name__}
    results = None
    if isinstance(body, dict):
        summary["top_level_keys"] = sorted(body)
        for key in ("count", "next", "previous"):
            if key in body:
                summary[key] = body[key]
        results = body.get("results")
    elif isinstance(body, list):
        results = body
    if isinstance(results, list):
        summary["items_returned"] = len(results)
        if results and isinstance(results[0], dict):
            summary["item_keys"] = sorted(results[0])
            statuses = sorted({str(r["status"]) for r in results if isinstance(r, dict) and "status" in r})
            if statuses:
                summary["item_status_values"] = statuses
            # Lets a reader check whether a date or dataset filter was really applied.
            for key in ("dateCreated", "dateModified", "dateSubmitted"):
                dates = sorted(str(r[key]) for r in results if isinstance(r, dict) and r.get(key))
                if dates:
                    summary[f"{key}_range"] = [dates[0], dates[-1]]
            datasets = sorted({str(r["dataset"].get("id")) for r in results
                               if isinstance(r, dict) and isinstance(r.get("dataset"), dict)})
            if datasets:
                summary["dataset_ids"] = datasets[:5] + ([f"... {len(datasets)} total"] if len(datasets) > 5 else [])
            # A silently ignored stat filter would still return 200, so show the sharpe spread.
            sharpes = sorted(r["is"]["sharpe"] for r in results if isinstance(r, dict)
                             and isinstance(r.get("is"), dict) and isinstance(r["is"].get("sharpe"), (int, float)))
            if sharpes:
                summary["is_sharpe_range"] = [sharpes[0], sharpes[-1]]
            types = sorted({str(r["type"]) for r in results if isinstance(r, dict) and "type" in r})
            if types:
                summary["item_type_values"] = types
    return summary


def first_result_id(body: Any) -> str | None:
    results = body.get("results") if isinstance(body, dict) else body
    if isinstance(results, list) and results and isinstance(results[0], dict):
        value = results[0].get("id")
        return str(value) if value else None
    return None


class Discovery:
    def __init__(
        self,
        client: BrainClient,
        archive: RawArchive,
        scope: dict[str, Any],
        alphas_limit: int = 5,
        datafields_limit: int = 20,
        probe_limits: bool = False,
        probe_paging: bool = False,
        probe_windows: bool = False,
    ):
        self.client = client
        self.archive = archive
        self.scope = scope
        self.alphas_limit = alphas_limit
        self.datafields_limit = datafields_limit
        self.probe_limits = probe_limits
        self.probe_paging = probe_paging
        self.probe_windows = probe_windows

    def run(self) -> dict[str, Any]:
        started = utc_now()
        self.client.auth.ensure()
        user_id = self.client.auth.state.user_id or "self"
        n = self.alphas_limit
        results: list[ProbeResult] = []

        results.append(self.probe("auth_status", "GET", "/authentication"))
        results.append(self.probe("settings_options", "OPTIONS", "/simulations"))
        results.append(self.probe("operators", "GET", "/operators"))
        results.append(self.probe("datasets", "GET", "/data-sets", [self.scope]))
        results.append(
            self.probe("datafields", "GET", "/data-fields",
                       [{**self.scope, "limit": self.datafields_limit, "offset": 0}])
        )
        alphas = self.probe("my_alphas", "GET", "/users/self/alphas", [
            {"limit": n, "offset": 0, "order": "-dateCreated"},
            {"limit": n, "offset": 0},
            {"limit": n},
        ])
        results.append(alphas)

        detail = None
        alpha_id = first_result_id(alphas.body)
        if alpha_id:
            detail = self.probe("alpha_detail", "GET", f"/alphas/{alpha_id}")
            results.append(detail)

        results.append(self.probe("submitted_alphas", "GET", "/users/self/alphas", [
            {"limit": n, "offset": 0, "status": "ACTIVE"},
        ]))
        results.append(self.probe("diversity", "GET", f"/users/{user_id}/activities/diversity", [
            {"grouping": "region,delay,dataCategory"},
        ]))

        if self.probe_limits:
            results.append(self.probe("my_alphas_limit_100", "GET", "/users/self/alphas", [{"limit": 100, "offset": 0}]))
            results.append(self.probe("datafields_limit_50", "GET", "/data-fields",
                                      [{**self.scope, "limit": 50, "offset": 0}]))

        if self.probe_paging:
            datasets = next((r for r in results if r.name == "datasets"), None)
            results.extend(self.paging_probes(largest_dataset_id(datasets.body if datasets else None)))

        if self.probe_windows:
            results.extend(self.window_probes(first_result_field(alphas.body, "dateCreated")))

        report: dict[str, Any] = {
            "started_at": started.isoformat(),
            "finished_at": utc_now().isoformat(),
            "scope": self.scope,
            "requests_made": self.client.request_count,
            "probes": [r.to_report() for r in results],
        }
        if detail is not None and detail.ok:
            report["alpha_list_vs_detail"] = compare_list_and_detail(alphas.body, detail.body)
        return report

    def paging_probes(self, dataset_id: str | None) -> list[ProbeResult]:
        """Round 2: list `count` stops at 10000, so test offset caps, filters and page sizes."""
        alphas = "/users/self/alphas"
        probes = [
            ("alphas_offset_10000", alphas, {"limit": 1, "offset": 10000}),
            ("alphas_limit_500", alphas, {"limit": 500, "offset": 0}),
            ("alphas_created_before", alphas, {"limit": 5, "offset": 0, "dateCreated<": "2025-01-01T00:00:00-05:00"}),
            ("alphas_created_day", alphas, {"limit": 5, "offset": 0,
                                            "dateCreated>=": "2026-10-01T00:00:00-05:00",
                                            "dateCreated<": "2026-10-02T00:00:00-05:00"}),
            ("alphas_modified_since", alphas, {"limit": 5, "offset": 0, "order": "-dateModified",
                                               "dateModified>": "2026-11-01T00:00:00-05:00"}),
            ("alphas_order_asc", alphas, {"limit": 5, "offset": 0, "order": "dateCreated"}),
            ("alphas_hidden", alphas, {"limit": 5, "offset": 0, "hidden": "true"}),
            ("alphas_super", alphas, {"limit": 5, "offset": 0, "type": "SUPER"}),
            ("alphas_decommissioned", alphas, {"limit": 5, "offset": 0, "status": "DECOMMISSIONED"}),
            ("datafields_offset_10000", "/data-fields", {**self.scope, "limit": 1, "offset": 10000}),
            ("datafields_limit_100", "/data-fields", {**self.scope, "limit": 100, "offset": 0}),
            ("datafields_limit_1000", "/data-fields", {**self.scope, "limit": 1000, "offset": 0}),
        ]
        if dataset_id:
            probes.append(("datafields_by_dataset", "/data-fields",
                           {**self.scope, "dataset.id": dataset_id, "limit": 50, "offset": 0}))
        return [self.probe(name, "GET", path, [params]) for name, path, params in probes]

    def window_probes(self, created_at: str | None) -> list[ProbeResult]:
        """Round 3: real offset cap, and whether `dateCreated<` / `dateCreated>` include the boundary.

        `created_at` is the dateCreated of the newest alpha; querying with it as the bound shows
        whether that alpha is returned (inclusive) or not (exclusive).
        """
        alphas = "/users/self/alphas"
        page = {"limit": 5, "offset": 0}
        probes: list[tuple[str, list[dict[str, Any]]]] = [
            ("alphas_offset_900", [{"limit": 100, "offset": 900}]),
            ("alphas_offset_1000", [{"limit": 1, "offset": 1000}]),
            ("alphas_offset_9900", [{"limit": 100, "offset": 9900}]),
            ("alphas_modified_after", [{**page, "dateModified>": "2026-11-01T00:00:00-05:00"}]),
            # Stat filters: the parameter name is not documented, so try the likely spellings.
            ("alphas_sharpe_gt_1", [{**page, "is.sharpe>": 1}, {**page, "sharpe>": 1}]),
            ("alphas_sharpe_gt_1_before_2025", [{**page, "is.sharpe>": 1, "dateCreated<": "2025-01-01T00:00:00-05:00"},
                                                {**page, "sharpe>": 1, "dateCreated<": "2025-01-01T00:00:00-05:00"}]),
        ]
        if created_at:
            probes += [
                ("alphas_created_lt_boundary", [{**page, "order": "-dateCreated", "dateCreated<": created_at}]),
                ("alphas_created_gt_boundary", [{**page, "order": "dateCreated", "dateCreated>": created_at}]),
                ("alphas_created_window", [{**page, "dateCreated>": "2026-10-01T00:00:00-04:00",
                                            "dateCreated<": "2026-10-02T00:00:00-04:00"}]),
            ]
        results = [self.probe(name, "GET", alphas, attempts) for name, attempts in probes]
        for r in results:
            if r.name.endswith("_boundary") and r.ok:
                dates = r.summary.get("dateCreated_range") or []
                r.summary["boundary"] = created_at
                r.summary["boundary_included"] = created_at in dates
        return results

    def probe(
        self,
        name: str,
        method: str,
        path: str,
        attempts: list[dict[str, Any]] | None = None,
    ) -> ProbeResult:
        attempts = attempts or [None]  # type: ignore[list-item]
        result = ProbeResult(name=name, method=method, path=path)
        for params in attempts:
            result.params = params
            started = time.monotonic()
            try:
                resp = self.client.request(method, path, params)
            except RetryExhaustedError:
                raise
            except ApiError as exc:
                logger.warning("Probe %s failed with %s: %s", name, params, exc)
                result.failed_attempts.append({"params": params, "status": exc.status, "error": str(exc), "body": exc.body})
                continue
            result.duration_ms = round((time.monotonic() - started) * 1000)
            body = resp.json() if resp.content else None
            raw_path = self.archive.write(JOB, name, body, meta_from_response(resp))
            rl = self.client.last_rate_limit
            result.ok = True
            result.status = resp.status_code
            result.rate_limit = asdict(rl) if rl else None
            result.summary = summarize(body)
            result.shape = describe(body)
            result.raw_file = str(raw_path)
            result.body = body
            return result
        return result


def first_result_field(body: Any, key: str) -> str | None:
    results = body.get("results") if isinstance(body, dict) else body
    if isinstance(results, list) and results and isinstance(results[0], dict) and results[0].get(key):
        return str(results[0][key])
    return None


def largest_dataset_id(body: Any) -> str | None:
    results = body.get("results") if isinstance(body, dict) else None
    if not isinstance(results, list) or not results:
        return None
    best = max(results, key=lambda d: d.get("fieldCount") or 0 if isinstance(d, dict) else 0)
    return str(best.get("id")) if best.get("id") else None


def compare_list_and_detail(list_body: Any, detail_body: Any) -> dict[str, Any]:
    """Which keys a list item lacks versus GET /alphas/<id>; decides if per-alpha calls are needed."""
    results = list_body.get("results") if isinstance(list_body, dict) else list_body
    item = results[0] if isinstance(results, list) and results else {}
    list_keys = set(_flat_keys(item))
    detail_keys = set(_flat_keys(detail_body))
    return {
        "only_in_detail": sorted(detail_keys - list_keys),
        "only_in_list": sorted(list_keys - detail_keys),
        "shared_key_count": len(list_keys & detail_keys),
    }


def _flat_keys(value: Any, prefix: str = "", depth: int = 0) -> list[str]:
    if not isinstance(value, dict) or depth > 3:
        return []
    keys = []
    for k, v in value.items():
        full = f"{prefix}{k}"
        keys.append(full)
        keys.extend(_flat_keys(v, full + ".", depth + 1))
    return keys


def write_report(report: dict[str, Any], archive: RawArchive) -> Path:
    # Uncompressed for reading; timestamped so a second run the same day keeps the first report.
    path = archive.path_for(JOB, f"report_{utc_now():%H%M%S}").with_suffix("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
