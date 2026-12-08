"""BRAIN login from the dashboard, two ways:

1. Email and password (typed in the browser, or the saved credentials file), with the biometrics
   step when BRAIN asks for it.
2. Pasting the session cookie (`t`) copied from a browser where you are already signed in.

Either way the result is the same saved session file the command line uses, so a running agent
picks it up by itself. The password is used for one request and then dropped: it is never
written to disk, the database or a log. Requests go through the guarded session, so only the
authentication routes can be reached from here.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urljoin, urlsplit

import requests

from vault import __version__
from vault.client.guard import GuardedSession
from vault.client.session_store import SessionStore
from vault.config import Settings
from vault.credentials import CredentialsError, load_credentials, mask_email


class DashboardLogin:
    MIN_GAP_SECONDS = 13.0      # BRAIN allows 5 authentication requests a minute; repeated failures lock the account

    def __init__(self, settings: Settings, session_factory: Callable[[], Any] | None = None,
                 wall: Callable[[], float] = time.time, credentials_loader: Callable[[], tuple[str, str]] = load_credentials):
        self.settings = settings
        self.base = settings.base_url.rstrip("/")
        self._factory = session_factory or self._new_session
        self._wall = wall
        self._credentials = credentials_loader
        self._lock = threading.Lock()
        self._pending: tuple[Any, str] | None = None      # (session, biometrics URL) between the two steps
        self._last_attempt = 0.0

    def _new_session(self) -> GuardedSession:
        session = GuardedSession(self.base)
        session.headers["User-Agent"] = f"brain-research-vault/{__version__} (dashboard login)"
        return session

    def _store(self) -> SessionStore:
        return SessionStore(Path(self.settings.auth.session_file).expanduser())

    def has_saved_credentials(self) -> bool:
        try:
            self._credentials()
            return True
        except CredentialsError:
            return False

    def state(self) -> dict[str, Any]:
        return {"has_saved_credentials": self.has_saved_credentials(),
                "biometrics_url": self._pending[1] if self._pending else None}

    def _send(self, session: Any, method: str, url: str, **kwargs: Any) -> requests.Response:
        return session.request(method, url, timeout=self.settings.timeout_seconds, allow_redirects=False, **kwargs)

    def _finish(self, session: Any) -> dict[str, Any]:
        """Confirm the session with GET /authentication and save it for the agent and the CLI."""
        resp = self._send(session, "GET", f"{self.base}/authentication")
        if resp.status_code != 200:
            return {"ok": False, "message": "BRAIN did not accept the session (not signed in or expired)."}
        try:
            body = resp.json()
        except ValueError:
            body = {}
        expiry = float(((body.get("token") or {}).get("expiry")) or 0)
        user_id = str((body.get("user") or {}).get("id") or "") or None
        if expiry <= 60:
            return {"ok": False, "message": "That session is about to expire. Sign in again and retry."}
        self._store().save(session.cookies, self._wall() + expiry, user_id)
        self._pending = None
        return {"ok": True, "message": f"Signed in. Session valid for {expiry / 3600:.1f} h; a running agent continues by itself.",
                "seconds_left": round(expiry), "user": user_id}

    def password(self, email: str | None, password: str | None, use_saved: bool = False) -> dict[str, Any]:
        with self._lock:
            if use_saved:
                try:
                    email, password = self._credentials()
                except CredentialsError as exc:
                    return {"ok": False, "message": str(exc)}
            email, password = (email or "").strip(), password or ""
            if not email or not password:
                return {"ok": False, "message": "Enter both email and password."}
            wait = self.MIN_GAP_SECONDS - (self._wall() - self._last_attempt)
            if wait > 0:
                return {"ok": False, "message": f"Wait {wait:.0f} s before trying again (BRAIN limits login attempts)."}
            self._last_attempt = self._wall()
            session = self._factory()
            try:
                resp = self._send(session, "POST", f"{self.base}/authentication", auth=(email, password))
            except requests.RequestException as exc:
                return {"ok": False, "message": f"Could not reach BRAIN ({type(exc).__name__})."}
            finally:
                password = ""       # nothing below needs it
            if resp.status_code in (200, 201):
                return self._finish(session)
            if resp.status_code == 401 and resp.headers.get("WWW-Authenticate", "").lower() == "persona":
                location = urljoin(resp.url or f"{self.base}/authentication", resp.headers.get("Location", ""))
                if urlsplit(location).netloc != urlsplit(self.base).netloc:
                    return {"ok": False, "message": "BRAIN sent an unexpected biometrics address; not following it."}
                self._pending = (session, location)
                return {"ok": True, "biometrics_url": location,
                        "message": "Biometric sign-in needed: open the link, finish it, then press \"I finished biometrics\"."}
            if resp.status_code == 401:
                return {"ok": False, "message": f"BRAIN rejected the login for {mask_email(email)}. Check the email and password. "
                                                "Not retrying, to avoid an account lock."}
            if resp.status_code == 429:
                return {"ok": False, "message": "BRAIN says too many login attempts. Wait a few minutes."}
            return {"ok": False, "message": f"Login failed with HTTP {resp.status_code}."}

    def biometrics(self) -> dict[str, Any]:
        with self._lock:
            if self._pending is None:
                return {"ok": False, "message": "No biometric sign-in is waiting. Start with email and password."}
            session, location = self._pending
            try:
                resp = self._send(session, "POST", location)
            except requests.RequestException as exc:
                return {"ok": False, "message": f"Could not reach BRAIN ({type(exc).__name__})."}
            if resp.status_code != 201:
                return {"ok": False, "biometrics_url": location,
                        "message": f"Biometrics is not complete yet (HTTP {resp.status_code}). Finish it in the browser and press again."}
            return self._finish(session)

    def cookie(self, token: str | None) -> dict[str, Any]:
        with self._lock:
            token = (token or "").strip().strip("\"'")
            if token.lower().startswith("t="):
                token = token[2:]
            token = token.split(";")[0].strip()
            if len(token) < 20 or any(ch.isspace() for ch in token):
                return {"ok": False, "message": "That does not look like the `t` cookie value. Paste only the value."}
            session = self._factory()
            session.cookies.set("t", token, domain=urlsplit(self.base).hostname or "", path="/", secure=True)
            try:
                result = self._finish(session)
            except requests.RequestException as exc:
                return {"ok": False, "message": f"Could not reach BRAIN ({type(exc).__name__})."}
            if not result["ok"]:
                result["message"] = "BRAIN did not accept that cookie. Copy a fresh `t` value while signed in on the platform."
            return result
