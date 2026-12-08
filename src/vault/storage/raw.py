"""Raw response archive: data/raw/<job>/<YYYY-MM-DD>/<name>.json.gz.

Each file is an envelope {"meta": {...}, "body": <untouched API JSON>} so a parser can be
re-run later from disk without re-downloading. Only safe headers are kept (no cookies).
"""

from __future__ import annotations

import gzip
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import requests

SAFE_HEADERS = (
    "content-type",
    "retry-after",
    "x-ratelimit-limit-minute",
    "x-ratelimit-remaining-minute",
    "x-ratelimit-limit-second",
    "x-ratelimit-remaining-second",
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def meta_from_response(resp: requests.Response) -> dict[str, Any]:
    return {
        "method": resp.request.method if resp.request is not None else None,
        "url": resp.url,
        "status": resp.status_code,
        "headers": {h: resp.headers[h] for h in SAFE_HEADERS if h in resp.headers},
    }


class RawArchive:
    def __init__(self, raw_dir: Path, now: Callable[[], datetime] = utc_now):
        self.raw_dir = raw_dir
        self._now = now

    def path_for(self, job: str, name: str, day: str | None = None) -> Path:
        day = day or self._now().strftime("%Y-%m-%d")
        return self.raw_dir / job / day / f"{name}.json.gz"

    def write(self, job: str, name: str, body: Any, meta: dict[str, Any] | None = None) -> Path:
        path = self.path_for(job, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        envelope = {"meta": {**(meta or {}), "archived_at": self._now().isoformat()}, "body": body}
        tmp = path.with_name(path.name + ".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump(envelope, f, ensure_ascii=False)
        os.replace(tmp, path)
        return path

    def write_page(self, job: str, page: int, body: Any, meta: dict[str, Any] | None = None) -> Path:
        return self.write(job, f"page_{page:05d}", body, meta)


def read_raw(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)
