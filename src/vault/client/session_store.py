"""Persist the BRAIN session cookie between runs so restarts within the token lifetime skip
biometrics. The file lives outside the repo (default ~/.brain_vault_session.json) and holds a
live token: treat it like a password. Delete the file to force a fresh login.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from requests.cookies import RequestsCookieJar

logger = logging.getLogger(__name__)


class SessionStore:
    def __init__(self, path: Path):
        self.path = path

    def load(self) -> dict[str, Any] | None:
        if not self.path.exists():
            return None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.warning("Session file unreadable, ignoring it")
            return None
        if not isinstance(data, dict) or not isinstance(data.get("cookies"), list):
            return None
        return data

    def save(self, cookies: RequestsCookieJar, expires_at_epoch: float, user_id: str | None) -> None:
        data = {
            "user_id": user_id,
            "expires_at_epoch": expires_at_epoch,
            "cookies": [
                {"name": c.name, "value": c.value, "domain": c.domain, "path": c.path,
                 "secure": c.secure, "expires": c.expires}
                for c in cookies
            ],
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, self.path)
        try:
            os.chmod(self.path, 0o600)  # best effort; no-op for group/other on Windows
        except OSError:
            pass

    def clear(self) -> None:
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass

    @staticmethod
    def apply(data: dict[str, Any], cookies: RequestsCookieJar) -> None:
        for c in data["cookies"]:
            cookies.set(c["name"], c["value"], domain=c.get("domain") or "", path=c.get("path") or "/",
                        secure=bool(c.get("secure")), expires=c.get("expires"))
