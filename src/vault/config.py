"""Project paths and settings loading."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(os.environ.get("VAULT_HOME") or Path(__file__).resolve().parents[2])
DEFAULT_BASE_URL = "https://api.worldquantbrain.com"


@dataclass(frozen=True)
class ThrottleSettings:
    max_per_second: float = 1.0
    max_per_minute: int = 40
    min_remaining_second: int = 1
    min_remaining_minute: int = 5
    low_minute_pause_seconds: float = 20.0


@dataclass(frozen=True)
class RetrySettings:
    max_retries: int = 5
    network_max_retries: int = 12  # dropped connections: stay patient (~15 min) before failing a job
    backoff_base_seconds: float = 2.0
    backoff_max_seconds: float = 120.0
    max_retry_after_seconds: float = 900.0
    max_polls: int = 120


@dataclass(frozen=True)
class AuthSettings:
    relogin_threshold_seconds: float = 2000.0
    biometrics_max_attempts: int = 5
    persist_session: bool = False
    session_file: str = "~/.brain_vault_session.json"
    # Background agent: when the session has expired, log in again with the stored credentials. One attempt
    # per expiry, never repeated after a rejection (lockout risk); a biometrics request still needs you.
    background_relogin: bool = False


@dataclass(frozen=True)
class Settings:
    base_url: str = DEFAULT_BASE_URL
    timeout_seconds: float = 60.0
    throttle: ThrottleSettings = field(default_factory=ThrottleSettings)
    retry: RetrySettings = field(default_factory=RetrySettings)
    auth: AuthSettings = field(default_factory=AuthSettings)
    discover: dict[str, Any] = field(default_factory=dict)
    alphas: dict[str, Any] = field(default_factory=dict)
    datafields: dict[str, Any] = field(default_factory=dict)
    root: Path = PROJECT_ROOT

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "brain.db"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"


def load_settings(path: Path | None = None, root: Path = PROJECT_ROOT) -> Settings:
    """Load settings.yaml; missing file or sections fall back to conservative defaults."""
    path = path or root / "config" / "settings.yaml"
    data: dict[str, Any] = {}
    if path.exists():
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    api = data.get("api") or {}
    return Settings(
        base_url=api.get("base_url", DEFAULT_BASE_URL),
        timeout_seconds=float(api.get("timeout_seconds", 60.0)),
        throttle=ThrottleSettings(**(data.get("throttle") or {})),
        retry=RetrySettings(**(data.get("retry") or {})),
        auth=AuthSettings(**(data.get("auth") or {})),
        discover=dict(data.get("discover") or {}),
        alphas=dict(data.get("alphas") or {}),
        datafields=dict(data.get("datafields") or {}),
        root=root,
    )


def code_stamp(root: Path = PROJECT_ROOT) -> str:
    """When the code on disk last changed (newest source file or migration). A process remembers the stamp it
    started with; the dashboard compares, so a long-running agent that still runs older code is noticed."""
    newest = 0.0
    for pattern in ("src/vault/**/*.py", "db/migrations/*.sql", "knowledge/*.yaml"):
        for path in root.glob(pattern):
            try:
                newest = max(newest, path.stat().st_mtime)
            except OSError:
                pass
    return str(int(newest))
