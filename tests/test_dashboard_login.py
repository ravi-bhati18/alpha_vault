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


def test_the_script_of_the_page_parses():
    """One stray brace stops the whole page (it shows the header and nothing else). Checked with node where
    there is one; the page itself needs no node."""
    import re
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    import pytest

    import vault.dashboard as dashboard

    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    page = (Path(dashboard.__file__).parent / "index.html").read_text(encoding="utf-8")
    script = re.search(r"<script>(.*)</script>", page, re.S).group(1)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "page.js"
        path.write_text(script, encoding="utf-8")
        result = subprocess.run([node, "--check", str(path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-600:]
    # what the page's own buttons need: the Sync button at the top and its handler
    assert 'id="syncbtn"' in page and 'post("/api/sync",{kind:"all"})' in page


def test_a_good_sign_in_is_saved_from_its_own_answer_without_a_second_request(tmp_path):
    """The answer of POST /authentication carries the lifetime and the user: a second request could only fail
    (BRAIN allows few authentication requests a minute) and report a good sign-in as failed."""
    def handler(request):
        if request.method == "POST":
            adapter.set_cookie("jwt-token-value-123456789")
            return (201, {"user": {"id": "U1"}, "token": {"expiry": 14400}}, {})
        return (429, {}, {})                              # the status route is busy: it must not matter

    login, adapter, path, _ = make(tmp_path)
    adapter.handler = handler
    result = login.password(EMAIL, PASSWORD)
    assert result["ok"] and result["seconds_left"] == 14400 and result["user"] == "U1"
    assert adapter.paths() == ["POST /authentication"]
    assert json.loads(path.read_text(encoding="utf-8"))["user_id"] == "U1"


def test_a_confirmation_that_fails_says_so_and_never_breaks_the_page(tmp_path):
    import requests

    def handler(request):
        if request.method == "POST":
            adapter.set_cookie("jwt-token-value-123456789")
            return (201, {}, {})                          # an answer without the lifetime: the status route is asked
        if state["how"] == "busy":
            return (429, {}, {})
        raise requests.ConnectionError("down")

    state = {"how": "busy"}
    login, adapter, path, wall = make(tmp_path)
    adapter.handler = handler
    busy = login.password(EMAIL, PASSWORD)
    assert not busy["ok"] and "too many authentication requests" in busy["message"] and not path.exists()
    state["how"], wall.t = "down", wall.t + 20
    down = login.password(EMAIL, PASSWORD)
    assert not down["ok"] and "could not be reached" in down["message"] and not path.exists()


def test_a_waiting_biometric_sign_in_can_be_started_over(tmp_path):
    def handler(request):
        path = request.url.split(BASE)[1]
        if request.method == "POST" and path == "/authentication":
            if state["biometrics"]:
                return (401, {}, {"WWW-Authenticate": "persona", "Location": "/authentication/persona?inquiry=inq_1"})
            adapter.set_cookie("jwt-token-value-123456789")
            return (201, {"user": {"id": "U1"}, "token": {"expiry": 14400}}, {})
        return (401, {}, {})                              # the link expired: biometrics never completes

    state = {"biometrics": True}
    login, adapter, path, wall = make(tmp_path)
    adapter.handler = handler
    assert login.password(EMAIL, PASSWORD)["biometrics_url"]
    stuck = login.biometrics()
    assert not stuck["ok"] and "Start over" in stuck["message"] and login.state()["biometrics_url"]
    assert login.reset()["message"].startswith("Start again") and login.state()["biometrics_url"] is None
    # ... and a new sign-in drops a waiting one by itself
    wall.t += 20
    assert login.password(EMAIL, PASSWORD)["biometrics_url"]
    state["biometrics"], wall.t = False, wall.t + 20
    assert login.password(EMAIL, PASSWORD)["ok"] and login.state()["biometrics_url"] is None


def test_a_recaptcha_answer_is_named_and_unusual_characters_reach_brain(tmp_path):
    import base64

    seen = []

    def handler(request):
        seen.append(base64.b64decode(request.headers["Authorization"].split()[1]))
        return (401, {"recaptcha": "required"}, {})

    login, adapter, _, wall = make(tmp_path)
    adapter.handler = handler
    result = login.password(EMAIL, "pässwörd")
    assert not result["ok"] and "reCAPTCHA" in result["message"] and "paste the session cookie" in result["message"]
    assert seen[-1] == f"{EMAIL}:pässwörd".encode("latin-1")            # as requests always sent it
    wall.t += 20
    result = login.password(EMAIL, "pass€word✓")                        # outside latin-1: this used to stop with an error
    assert not result["ok"] and "reCAPTCHA" in result["message"]
    assert seen[-1] == f"{EMAIL}:pass€word✓".encode("utf-8")
