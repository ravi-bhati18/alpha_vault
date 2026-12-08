"""Dashboard login: password (with biometrics) and pasted cookie; focus saving."""

import json
from dataclasses import replace

import pytest

from conftest import BASE, EMAIL, PASSWORD, FakeAdapter, test_settings
from vault.client.guard import GuardedSession
from vault.config import AuthSettings
from vault.credentials import CredentialsError
from vault.dashboard.login import DashboardLogin

STATUS = (200, {"user": {"id": "U1"}, "token": {"expiry": 43200}}, {})


class Wall:
    def __init__(self):
        self.t = 1_800_000_000.0

    def __call__(self):
        return self.t


def make(tmp_path, routes=None, handler=None, saved=None):
    settings = replace(test_settings(), auth=AuthSettings(session_file=str(tmp_path / "session.json")))
    adapter = FakeAdapter(routes=routes or {}, handler=handler)

    def factory():
        session = GuardedSession(BASE)
        session.mount("https://", adapter)
        adapter.sessions.append(session)
        return session

    adapter.sessions = []
    # The canned responses carry no real Set-Cookie, so a handler sets the cookie as the server would.
    adapter.set_cookie = lambda value: adapter.sessions[-1].cookies.set("t", value, domain="api.example.test", path="/")

    def loader():
        if saved is None:
            raise CredentialsError("No credentials found.")
        return saved

    wall = Wall()
    return DashboardLogin(settings, factory, wall, loader), adapter, tmp_path / "session.json", wall


def test_password_login_saves_the_session_and_never_the_password(tmp_path):
    def handler(request):
        if request.method == "POST":
            assert request.headers["Authorization"].startswith("Basic ")
            adapter.set_cookie("jwt-token-value-123456789")
            return (201, {"user": {"id": "U1"}}, {})
        assert "t=jwt-token-value-123456789" in request.headers.get("Cookie", "")
        return STATUS

    login, adapter, path, _ = make(tmp_path)
    adapter.handler = handler
    result = login.password(EMAIL, PASSWORD)
    assert result["ok"] and result["seconds_left"] == 43200 and "12.0 h" in result["message"]
    saved = path.read_text(encoding="utf-8")
    assert "jwt-token-value-123456789" in saved and PASSWORD not in saved and EMAIL not in saved
    assert json.loads(saved)["user_id"] == "U1"
    assert adapter.paths() == ["POST /authentication", "GET /authentication"]


def test_rejected_password_is_not_retried_and_attempts_are_spaced(tmp_path):
    login, adapter, path, wall = make(tmp_path, routes={("POST", "/authentication"): (401, {"detail": "bad"}, {})})
    result = login.password(EMAIL, "wrong")
    assert not result["ok"] and "s***@example.com" in result["message"] and "wrong" not in result["message"]
    assert not path.exists() and len(adapter.calls) == 1
    again = login.password(EMAIL, "wrong")
    assert not again["ok"] and "Wait" in again["message"] and len(adapter.calls) == 1      # no second request yet
    wall.t += 20
    login.password(EMAIL, "wrong")
    assert len(adapter.calls) == 2
    assert not login.password("", "")["ok"]


def test_biometrics_two_step(tmp_path):
    state = {"done": False}

    def handler(request):
        path = request.url.split(BASE)[1]
        if request.method == "POST" and path == "/authentication":
            return (401, {}, {"WWW-Authenticate": "persona", "Location": "/authentication/persona?inquiry=inq_1"})
        if request.method == "POST" and path.startswith("/authentication/persona"):
            if not state["done"]:
                return (401, {}, {})
            adapter.set_cookie("after-biometrics-token-12345")
            return (201, {}, {})
        return STATUS

    login, adapter, path, _ = make(tmp_path, saved=(EMAIL, PASSWORD))
    adapter.handler = handler
    assert login.state() == {"has_saved_credentials": True, "biometrics_url": None}
    first = login.password(None, None, use_saved=True)
    assert first["ok"] and first["biometrics_url"] == f"{BASE}/authentication/persona?inquiry=inq_1"
    assert login.state()["biometrics_url"] and not path.exists()
    early = login.biometrics()
    assert not early["ok"] and "not complete yet" in early["message"]
    state["done"] = True
    assert login.biometrics()["ok"] and "after-biometrics-token-12345" in path.read_text(encoding="utf-8")
    assert login.state()["biometrics_url"] is None
    assert not login.biometrics()["ok"]                                                    # nothing waiting any more


def test_biometrics_link_to_another_host_is_refused(tmp_path):
    login, _, _, _ = make(tmp_path, routes={("POST", "/authentication"): (401, {}, {
        "WWW-Authenticate": "persona", "Location": "https://evil.example/authentication/persona"})})
    result = login.password(EMAIL, PASSWORD)
    assert not result["ok"] and "unexpected" in result["message"] and login.state()["biometrics_url"] is None


def test_cookie_login(tmp_path):
    seen = []

    def handler(request):
        seen.append(request.headers.get("Cookie", ""))
        return STATUS if "t=good-cookie-value-1234567890" in seen[-1] else (204, None, {})

    login, adapter, path, _ = make(tmp_path, handler=handler)
    assert not login.cookie("short")["ok"] and not adapter.calls                           # obviously not a token: no request
    bad = login.cookie("some-other-cookie-value-000000")
    assert not bad["ok"] and "did not accept" in bad["message"] and not path.exists()
    for pasted in ("good-cookie-value-1234567890", " t=good-cookie-value-1234567890; Path=/ ", '"good-cookie-value-1234567890"'):
        path.unlink(missing_ok=True)
        assert login.cookie(pasted)["ok"]
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved["cookies"][0]["name"] == "t" and saved["cookies"][0]["value"] == "good-cookie-value-1234567890"
        assert saved["cookies"][0]["domain"] == "api.example.test" and saved["expires_at_epoch"] == pytest.approx(1_800_000_000 + 43200)
    assert adapter.paths() == ["GET /authentication"] * 4                                  # only the status route is ever called


def test_saved_session_is_what_the_agent_restores(tmp_path, make_client):
    """A cookie pasted in the dashboard is picked up by a background client without credentials."""
    from vault.client.session_store import SessionStore

    login, _, path, wall = make(tmp_path, handler=lambda r: STATUS)
    assert login.cookie("good-cookie-value-1234567890")["ok"]
    client, adapter = make_client(routes={("GET", "/authentication"): STATUS, ("GET", "/operators"): (200, [], {})},
                                  session_store=SessionStore(path), wall=wall, interactive=False)
    assert client.get_json("/operators") == []
    assert "POST /authentication" not in adapter.paths()
    assert "t=good-cookie-value-1234567890" in adapter.calls[-1].headers["Cookie"]
