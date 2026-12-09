"""Mock HTTP layer: a requests adapter that serves canned responses. No network in tests."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, Callable
from urllib.parse import urlsplit

import pytest
import requests
from requests.adapters import BaseAdapter

from vault.client.brain import BrainClient
from vault.client.guard import GuardedSession
from vault.config import Settings, ThrottleSettings

BASE = "https://api.example.test"
EMAIL = "someone@example.com"
PASSWORD = "pw-secret-123"
LOGIN_OK = (201, {"user": {"id": "U1"}, "token": {"expiry": 14400}, "permissions": ["TEST"]}, {})

Spec = tuple[int, Any, dict[str, str]]


def make_response(request: requests.PreparedRequest, spec: Spec | Callable) -> requests.Response:
    if callable(spec):
        spec = spec(request)
    status, body, headers = spec
    resp = requests.Response()
    resp.status_code = status
    resp.headers.update(headers or {})
    resp._content = b"" if body is None else json.dumps(body).encode()
    resp.encoding = "utf-8"
    resp.url = request.url
    resp.request = request
    return resp


class FakeAdapter(BaseAdapter):
    """Serves responses from a queue, or by (METHOD, path) route; records every request."""

    def __init__(self, queue: list | None = None, routes: dict | None = None, handler=None):
        super().__init__()
        self.handler = handler  # callable(request) -> spec or None, tried first
        self.queue = list(queue or [])
        self.routes = routes or {}
        self.calls: list[requests.PreparedRequest] = []

    def send(self, request, **kwargs):
        self.calls.append(request)
        key = (request.method, urlsplit(request.url).path)
        handled = self.handler(request) if self.handler else None
        if handled is not None:
            spec = handled
        elif key in self.routes:
            spec = self.routes[key]
            if isinstance(spec, list):
                spec = spec.pop(0) if len(spec) > 1 else spec[0]
        else:
            if not self.queue:
                raise AssertionError(f"Unexpected request {request.method} {request.url}")
            spec = self.queue.pop(0)
        if isinstance(spec, Exception):
            raise spec
        return make_response(request, spec)

    def close(self):
        pass

    def paths(self) -> list[str]:
        return [f"{r.method} {urlsplit(r.url).path}" for r in self.calls]


class FakeClock:
    def __init__(self, start: float = 1000.0):
        self.t = start
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds


def test_settings(**overrides) -> Settings:
    settings = Settings(base_url=BASE, throttle=ThrottleSettings(max_per_second=1000, max_per_minute=100000))
    return replace(settings, **overrides)


test_settings.__test__ = False  # not a test


@pytest.fixture(autouse=True)
def no_desktop_notifications(monkeypatch):
    """Tests never show real desktop notifications; they are collected in a list instead."""
    shown: list[tuple[str, str]] = []
    import vault.agent.engine as engine_module
    monkeypatch.setattr(engine_module, "desktop_notify", lambda title, text: shown.append((title, text)))
    return shown


@pytest.fixture(autouse=True)
def no_private_combos(monkeypatch):
    """The SuperAlpha lab's optional private combo file is no part of the tests: with or without it on this
    computer, the lab under test starts from the built-in combos."""
    from vault.agent import superalpha
    monkeypatch.setattr(superalpha, "EXTRA_COMBOS_FILE", "knowledge/no-such-file.yaml")


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def make_client(clock):
    def factory(queue=None, routes=None, settings=None, prompt=None, echo=None, session_store=None, wall=None,
                allow_simulation=False, handler=None, interactive=True):
        adapter = FakeAdapter(queue, routes, handler)
        session = GuardedSession(BASE, allow_simulation)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        client = BrainClient(
            settings or test_settings(),
            credentials_loader=lambda: (EMAIL, PASSWORD),
            session=session,
            clock=clock,
            sleep=clock.sleep,
            prompt=prompt or (lambda _msg: ""),
            echo=echo or (lambda _msg: None),
            rng=lambda: 0.5,
            session_store=session_store,
            wall=wall or (lambda: 1_800_000_000.0),
            allow_simulation=allow_simulation,
            interactive=interactive,
        )
        return client, adapter

    return factory


def pytest_runtest_logreport(report):
    """On GitHub, a failed test becomes an annotation of the run (its name and the last line of the error), so
    a failure on a system nobody has at hand can be read without the full log."""
    import os

    if report.failed and os.environ.get("GITHUB_ACTIONS"):
        last = str(report.longrepr).strip().splitlines()[-1] if report.longrepr else ""
        text = f"{report.nodeid} ({report.when}): {last}".replace("%", "%25").replace("\r", " ").replace("\n", " ")
        print(f"\n::error title=test failed::{text[:900]}")
