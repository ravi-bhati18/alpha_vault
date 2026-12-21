"""Login, token expiry tracking and the biometrics (persona) flow.

POST /authentication can trigger a reCAPTCHA and an account lockout after repeated failures,
so a rejected login is never retried automatically.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.parse import urljoin

import requests
from requests.cookies import RequestsCookieJar

from vault.client.session_store import SessionStore
from vault.config import AuthSettings
from vault.credentials import basic_auth, mask_email

logger = logging.getLogger(__name__)

Send = Callable[..., requests.Response]


class AuthError(RuntimeError):
    pass


@dataclass
class AuthState:
    user_id: str | None = None
    permissions: list[str] = field(default_factory=list)
    expires_at: float | None = None  # in clock() time


def _json_or_none(resp: requests.Response) -> Any:
    try:
        return resp.json()
    except ValueError:
        return None


class Authenticator:
    def __init__(
        self,
        send: Send,
        credentials_loader: Callable[[], tuple[str, str]],
        settings: AuthSettings,
        clock: Callable[[], float] = time.monotonic,
        prompt: Callable[[str], str] = input,
        echo: Callable[[str], None] = print,
        cookies: RequestsCookieJar | None = None,
        store: SessionStore | None = None,
        wall: Callable[[], float] = time.time,
        interactive: bool = True,
    ):
        self._send = send
        self._credentials_loader = credentials_loader
        self._settings = settings
        self._clock = clock
        self._prompt = prompt
        self._echo = echo
        self._cookies = cookies
        self._store = store
        self._wall = wall
        self._restore_tried = False
        # A background process cannot answer a biometrics prompt: it never sends credentials,
        # uses the saved session until it really expires, then waits for `vault login`.
        self.interactive = interactive
        self._bg_blocked = False      # a background login was tried for this expiry: do not try again
        self._base_threshold = settings.relogin_threshold_seconds if interactive else 60.0
        self._threshold = self._base_threshold
        self._stale_logged: object = None
        self.state = AuthState()

    def remaining(self) -> float:
        if self.state.expires_at is None:
            return 0.0
        return self.state.expires_at - self._clock()

    def ensure(self) -> None:
        """Log in if there is no token or it expires within the re-login threshold."""
        if not self.interactive:
            if self.state.expires_at is not None and self.remaining() >= self._threshold:
                return
            if self._restore():  # a session refreshed by `vault login` in a terminal or the dashboard
                self._bg_blocked = False
                return
            if getattr(self._settings, "background_relogin", False) and not self._bg_blocked:
                self._bg_blocked = True       # exactly one attempt per expiry, whatever happens
                self._login_request(allow_biometrics=False)
                self._bg_blocked = False
                return
            raise AuthError("Session expired. Press Log in on the dashboard (or run `vault login`); the agent then "
                            "continues by itself.")
        if self.state.expires_at is None and not self._restore_tried:
            self._restore_tried = True
            if self._restore():
                return
        if self.state.expires_at is None or self.remaining() < self._threshold:
            if self.state.expires_at is not None:
                logger.info("Token has %.0f s left, re-logging in", self.remaining())
            self.login()

    def reset(self) -> None:
        """Forget the current token so the next ensure() looks for a fresh saved session."""
        self.state = AuthState()
        self._restore_tried = False
        if self._cookies is not None:
            self._cookies.clear()

    def login(self) -> None:
        if not self.interactive:
            raise AuthError("Session expired. Press Log in on the dashboard (or run `vault login`); the agent then "
                            "continues by itself.")
        self._login_request(allow_biometrics=True)

    def _login_request(self, allow_biometrics: bool) -> None:
        email, password = self._credentials_loader()
        logger.info("Logging in as %s%s", mask_email(email), "" if allow_biometrics else " (background re-login)")
        resp = self._send("POST", "/authentication", auth=basic_auth(email, password))

        if resp.status_code == 401 and resp.headers.get("WWW-Authenticate", "").lower() == "persona":
            if not allow_biometrics:
                raise AuthError("BRAIN asks for biometric sign-in, which needs you: press Log in on the dashboard. "
                                "The agent continues by itself afterwards.")
            resp = self._biometrics(resp)
        elif resp.status_code == 401:
            body = _json_or_none(resp)
            if isinstance(body, dict) and "recaptcha" in body:
                raise AuthError(
                    "Login requires a reCAPTCHA. Sign in once on the BRAIN website in your browser, "
                    "wait a while, then retry. Not retrying automatically."
                )
            raise AuthError("Login rejected (401). Check your credentials. Not retrying, to avoid a lockout.")
        elif resp.status_code == 429:
            raise AuthError("Rate limited during login (429). Wait and retry later.")
        elif resp.status_code not in (200, 201):
            raise AuthError(f"Login failed with HTTP {resp.status_code}")

        self._apply(_json_or_none(resp))
        if self.state.expires_at is None:
            self.refresh_status()
        logger.info("Logged in (user %s, token valid %.0f s)", self.state.user_id, self.remaining())
        if self._store is not None and self._cookies is not None:
            self._store.save(self._cookies, self._wall() + self.remaining(), self.state.user_id)

    def _restore(self) -> bool:
        """Reuse a saved session cookie if it is still valid; never raises."""
        if self._store is None or self._cookies is None:
            return False
        data = self._store.load()
        if not data:
            return False
        left = float(data.get("expires_at_epoch") or 0) - self._wall()
        if left < self._threshold:
            # An agent that waits for a login asks this every half minute: say it once per saved session, not each time.
            stamp = data.get("expires_at_epoch")
            if stamp != self._stale_logged:
                self._stale_logged = stamp
                logger.info("Saved session has %.0f s left, logging in fresh", max(left, 0))
            return False
        SessionStore.apply(data, self._cookies)
        try:
            self.refresh_status()
        except AuthError:
            logger.info("Saved session was rejected, logging in fresh")
            self._cookies.clear()
            self._store.clear()
            self.state = AuthState()
            return False
        logger.info("Reusing saved session (user %s, %.0f s left)", self.state.user_id, self.remaining())
        return True

    def refresh_status(self) -> dict[str, Any]:
        """GET /authentication and update user id / expiry from it."""
        resp = self._send("GET", "/authentication")
        if resp.status_code == 204:
            raise AuthError("Not authenticated (GET /authentication returned 204)")
        if resp.status_code != 200:
            raise AuthError(f"GET /authentication failed with HTTP {resp.status_code}")
        body = _json_or_none(resp) or {}
        self._apply(body)
        return body

    def _biometrics(self, resp: requests.Response) -> requests.Response:
        location = urljoin(resp.url, resp.headers["Location"])
        logger.info("Biometric sign-in required; waiting for user confirmation")
        self._echo(
            "\nBiometric sign-in required. Open this URL in your browser and complete it:\n"
            f"  {location}\n"
        )
        for _ in range(self._settings.biometrics_max_attempts):
            self._prompt("Press Enter once biometrics is complete... ")
            done = self._send("POST", location)
            if done.status_code == 201:
                return done
            self._echo(f"Biometrics not complete yet (HTTP {done.status_code}). Try again.")
        raise AuthError("Biometric authentication was not completed")

    def _apply(self, body: Any) -> None:
        if not isinstance(body, dict):
            return
        user = body.get("user") or {}
        token = body.get("token") or {}
        if user.get("id"):
            self.state.user_id = str(user["id"])
        if isinstance(body.get("permissions"), list):
            self.state.permissions = list(body["permissions"])
        expiry = token.get("expiry")
        if expiry is not None:
            expiry = float(expiry)
            self.state.expires_at = self._clock() + expiry
            # A token shorter than the threshold would otherwise trigger a login on every request.
            self._threshold = min(self._base_threshold, expiry / 2)
