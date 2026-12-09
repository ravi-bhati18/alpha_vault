"""BrainClient: the single HTTP client every job uses. Single-threaded by design."""

from __future__ import annotations

import logging
import random
import threading
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlencode, urlsplit

import requests

from vault import __version__
from vault.client.auth import AuthError, Authenticator
from vault.client.guard import GuardedSession, check_request
from vault.client.session_store import SessionStore
from vault.client.throttle import RateLimitInfo, Throttle, parse_rate_limit, parse_retry_after
from vault.config import Settings
from vault.credentials import load_credentials

logger = logging.getLogger(__name__)


class ApiError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, path: str | None = None, body: str = ""):
        super().__init__(message)
        self.status = status
        self.path = path
        self.body = body


class RetryExhaustedError(ApiError):
    pass


class BrainClient:
    def __init__(
        self,
        settings: Settings,
        *,
        credentials_loader: Callable[[], tuple[str, str]] = load_credentials,
        session: requests.Session | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        prompt: Callable[[str], str] = input,
        echo: Callable[[str], None] = print,
        rng: Callable[[], float] = random.random,
        session_store: SessionStore | None = None,
        wall: Callable[[], float] = time.time,
        allow_simulation: bool = False,
        interactive: bool = True,
    ):
        self.settings = settings
        self.base_url = settings.base_url.rstrip("/")
        # Only the alpha agent passes allow_simulation=True; sync/extract clients stay read-only.
        self.allow_simulation = allow_simulation
        self.session = session or GuardedSession(self.base_url, allow_simulation)
        self._auth_lock = threading.RLock()
        self.session.headers["User-Agent"] = f"brain-research-vault/{__version__} ({'agent' if allow_simulation else 'read-only'})"
        self._clock = clock
        self._sleep = sleep
        self._rng = rng
        t = settings.throttle
        self.throttle = Throttle(
            t.max_per_second, t.max_per_minute, t.min_remaining_second, t.min_remaining_minute, clock, sleep,
            low_minute_pause_seconds=t.low_minute_pause_seconds,
        )
        if session_store is None and settings.auth.persist_session:
            session_store = SessionStore(Path(settings.auth.session_file).expanduser())
        self.auth = Authenticator(
            self._send, credentials_loader, settings.auth, clock, prompt, echo,
            cookies=self.session.cookies, store=session_store, wall=wall, interactive=interactive,
        )
        self.request_count = 0
        self.last_rate_limit: RateLimitInfo | None = None

    # -- public API -------------------------------------------------------------------------

    def get(self, path: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None,
            timeout: float | None = None) -> requests.Response:
        return self.request("GET", path, params, headers=headers, timeout=timeout)

    def options(self, path: str) -> requests.Response:
        return self.request("OPTIONS", path)

    def get_json(self, path: str, params: dict[str, Any] | None = None) -> Any:
        resp = self.get(path, params)
        return resp.json() if resp.content else None

    def send_once(self, method: str, path: str, params: dict[str, Any] | None = None,
                  json: Any = None) -> requests.Response:
        """One authenticated request with no retry or polling loop; returns the response whatever
        its status. A 401 triggers one re-login and one more try. Used by the simulation pool,
        which schedules its own polls and retries."""
        check_request(method, self.url(path), self.base_url, self.allow_simulation)
        with self._auth_lock:
            self.auth.ensure()
        resp = self._send(method, path, params=params, json=json)
        if resp.status_code == 401:
            logger.warning("%s %s returned 401, re-logging in once", method, path)
            with self._auth_lock:
                self.auth.login()
            resp = self._send(method, path, params=params, json=json)
            if resp.status_code == 401:
                raise AuthError(f"{method} {path}: still unauthorized after re-login; stopping")
        return resp

    def request(self, method: str, path: str, params: dict[str, Any] | None = None,
                json: Any = None, headers: dict[str, str] | None = None, timeout: float | None = None) -> requests.Response:
        """Authenticated, throttled request with retries. Raises instead of returning errors. `headers` are sent
        with this request only (the API version lives in Accept); `timeout` replaces the configured one."""
        check_request(method, self.url(path), self.base_url, self.allow_simulation)
        retry = self.settings.retry
        attempts = 0
        polls = 0
        relogged = False
        while True:
            with self._auth_lock:
                self.auth.ensure()
            try:
                resp = self._send(method, path, params=params, json=json, headers=headers, timeout=timeout)
            except (requests.ConnectionError, requests.Timeout) as exc:
                attempts += 1
                if attempts > retry.network_max_retries:
                    raise RetryExhaustedError(f"{method} {path}: network error after retries: {exc}", path=path) from exc
                self._wait(self._backoff(attempts), f"network error ({type(exc).__name__})", path)
                continue

            status = resp.status_code
            retry_after = parse_retry_after(resp.headers.get("Retry-After"))

            if status == 401:
                if relogged:
                    raise AuthError(f"{method} {path}: still unauthorized after re-login; stopping")
                relogged = True
                logger.warning("%s %s returned 401, re-logging in once", method, path)
                with self._auth_lock:
                    self.auth.login()
                continue

            if status == 429 or status >= 500:
                attempts += 1
                if attempts > retry.max_retries:
                    raise RetryExhaustedError(
                        f"{method} {path}: HTTP {status} after {retry.max_retries} retries",
                        status, path, _snippet(resp),
                    )
                delay = retry_after if retry_after is not None else self._backoff(attempts)
                self._wait(delay, f"HTTP {status}", path)
                continue

            if 200 <= status < 300 and retry_after:
                polls += 1
                if polls > retry.max_polls:
                    raise ApiError(f"{method} {path}: still not ready after {retry.max_polls} polls", status, path)
                self._wait(retry_after, "Retry-After (resource not ready)", path)
                continue

            if status >= 300:
                raise ApiError(f"{method} {path}: HTTP {status}", status, path, _snippet(resp))
            return resp

    def logout(self) -> None:
        if self.auth.state.expires_at is not None:
            self._send("DELETE", "/authentication")
            self.auth.state.expires_at = None

    def url(self, path_or_url: str) -> str:
        if path_or_url.startswith(("http://", "https://")):
            return path_or_url
        return f"{self.base_url}/{path_or_url.lstrip('/')}"

    # -- internals --------------------------------------------------------------------------

    def _send(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        auth: tuple[str, str] | None = None,
        json: Any = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> requests.Response:
        """One guarded, throttled, logged HTTP call. No retries, no auth handling."""
        url = self.url(path)
        check_request(method, url, self.base_url, self.allow_simulation)
        self.throttle.wait()
        started = self._clock()
        try:
            resp = self.session.request(
                method, url, params=params, auth=auth, json=json, headers=headers,
                timeout=timeout or self.settings.timeout_seconds, allow_redirects=False,
            )
        except requests.RequestException as exc:
            logger.warning("%s %s -> %s", method, _display(url, params), type(exc).__name__)
            raise
        finally:
            self.request_count += 1
        elapsed_ms = (self._clock() - started) * 1000
        rl = parse_rate_limit(resp.headers)
        rl_text = f" [rl s={rl.remaining_second}/{rl.limit_second} m={rl.remaining_minute}/{rl.limit_minute}]" if rl else ""
        logger.info("%s %s -> %s (%.0f ms)%s", method, _display(url, params), resp.status_code, elapsed_ms, rl_text)
        self.last_rate_limit = self.throttle.observe(resp.headers, started)
        return resp

    def _backoff(self, attempt: int) -> float:
        retry = self.settings.retry
        delay = min(retry.backoff_max_seconds, retry.backoff_base_seconds * 2 ** (attempt - 1))
        return delay / 2 + self._rng() * delay / 2

    def _wait(self, delay: float, reason: str, path: str) -> None:
        if delay > self.settings.retry.max_retry_after_seconds:
            raise ApiError(f"{path}: asked to wait {delay:.0f} s ({reason}), above the configured cap", path=path)
        logger.info("%s on %s, sleeping %.1f s", reason, path, delay)
        self._sleep(delay)


def _display(url: str, params: dict[str, Any] | None) -> str:
    """Path plus query for logs; authentication URLs are logged without their query."""
    path = urlsplit(url).path
    if path.startswith("/authentication") or not params:
        return path
    # Encoded exactly as sent, so filter keys like "dateCreated<" are not misread as "<=".
    return f"{path}?{urlencode(params, safe=':,')}"


def _snippet(resp: requests.Response, limit: int = 300) -> str:
    try:
        return resp.text[:limit]
    except Exception:
        return ""
