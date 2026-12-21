"""Credential loading and email masking. Credentials are only ever read, never written."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from vault.config import PROJECT_ROOT

EMAIL_RE = re.compile(r"([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")


class CredentialsError(RuntimeError):
    pass


def load_credentials(path: Path | None = None, env_file: Path | None = None) -> tuple[str, str]:
    """Return (email, password) from ~/.brain_credentials, else BRAIN_EMAIL/BRAIN_PASSWORD in .env."""
    path = path or Path.home() / ".brain_credentials"
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            raise CredentialsError(f"{path} is not valid JSON") from None
        if isinstance(data, list) and len(data) == 2 and all(isinstance(x, str) and x for x in data):
            return data[0], data[1]
        raise CredentialsError(f'{path} must contain a JSON list: ["email","password"]')

    load_dotenv(env_file or PROJECT_ROOT / ".env", override=False)
    email = os.environ.get("BRAIN_EMAIL")
    password = os.environ.get("BRAIN_PASSWORD")
    if email and password:
        return email, password
    raise CredentialsError(
        'No credentials found. Create ~/.brain_credentials containing ["email","password"], '
        "or set BRAIN_EMAIL and BRAIN_PASSWORD in .env"
    )


def basic_auth(email: str, password: str) -> tuple[Any, Any]:
    """The pair as `requests` should send it. requests writes the Basic header in latin-1 and stops with an error
    on a character outside it (a password with such a character could never sign in): that pair goes as UTF-8."""
    try:
        f"{email}:{password}".encode("latin-1")
        return email, password
    except UnicodeEncodeError:
        return email.encode("utf-8"), password.encode("utf-8")


def mask_email(text: str) -> str:
    """Replace every email address in text with a masked form, e.g. r***@gmail.com."""
    return EMAIL_RE.sub(lambda m: f"{m.group(1)}***@{m.group(2)}", text)
