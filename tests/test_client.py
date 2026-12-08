import logging

import pytest
import requests

from conftest import EMAIL, LOGIN_OK, PASSWORD, test_settings
from vault.client import ApiError, AuthError, RetryExhaustedError, WriteBlockedError
from vault.config import RetrySettings

OK = (200, {"results": []}, {})


def test_login_then_get_basic_auth_only_on_login(make_client):
    client, adapter = make_client([LOGIN_OK, OK])
    assert client.get_json("/operators") == {"results": []}
    assert adapter.paths() == ["POST /authentication", "GET /operators"]
    assert adapter.calls[0].headers["Authorization"].startswith("Basic ")
    assert "Authorization" not in adapter.calls[1].headers
    assert client.auth.state.user_id == "U1"


def test_write_blocked_without_any_network(make_client):
    client, adapter = make_client([])
    with pytest.raises(WriteBlockedError):
        client.request("POST", "/simulations")
    with pytest.raises(WriteBlockedError):
        client.request("GET", "/alphas/abc/submit")
    assert adapter.calls == []


def test_429_honors_retry_after_exactly(make_client, clock):
    client, adapter = make_client([LOGIN_OK, (429, None, {"Retry-After": "7"}), OK])
    client.get("/operators")
    assert 7.0 in clock.sleeps
    assert adapter.paths().count("GET /operators") == 2


def test_5xx_backoff_with_jitter(make_client, clock):
    client, _ = make_client([LOGIN_OK, (502, None, {}), (503, None, {}), OK])
    client.get("/operators")
    # base 2: attempt 1 -> 2 s window, attempt 2 -> 4 s window; rng=0.5 gives 3/4 of each
    backoffs = [s for s in clock.sleeps if s >= 0.1]  # ignore the tiny test-throttle spacing
    assert backoffs == [pytest.approx(1.5), pytest.approx(3.0)]


def test_retries_exhausted_raises(make_client):
    settings = test_settings(retry=RetrySettings(max_retries=2))
    client, adapter = make_client([LOGIN_OK] + [(500, None, {})] * 3, settings=settings)
    with pytest.raises(RetryExhaustedError) as exc:
        client.get("/operators")
    assert exc.value.status == 500
    assert adapter.paths().count("GET /operators") == 3


def test_network_error_retried(make_client):
    client, adapter = make_client([LOGIN_OK, requests.ConnectionError("boom"), OK])
    client.get("/operators")
    assert adapter.paths().count("GET /operators") == 2


def test_401_relogs_in_once(make_client):
    client, adapter = make_client([LOGIN_OK, (401, {}, {}), LOGIN_OK, OK])
    client.get("/operators")
    assert adapter.paths() == ["POST /authentication", "GET /operators", "POST /authentication", "GET /operators"]


def test_401_twice_stops(make_client):
    client, adapter = make_client([LOGIN_OK, (401, {}, {}), LOGIN_OK, (401, {}, {})])
    with pytest.raises(AuthError):
        client.get("/operators")
    assert len(adapter.calls) == 4


def test_long_running_200_polls_retry_after(make_client, clock):
    client, _ = make_client([LOGIN_OK, (200, {}, {"Retry-After": "3"}), (200, {"done": True}, {})])
    assert client.get_json("/alphas/abc/check") == {"done": True}
    assert 3.0 in clock.sleeps


def test_retry_after_above_cap_aborts(make_client):
    settings = test_settings(retry=RetrySettings(max_retry_after_seconds=10))
    client, _ = make_client([LOGIN_OK, (429, None, {"Retry-After": "3600"})], settings=settings)
    with pytest.raises(ApiError):
        client.get("/operators")


def test_4xx_not_retried(make_client):
    client, adapter = make_client([LOGIN_OK, (404, {"detail": "Not found."}, {})])
    with pytest.raises(ApiError) as exc:
        client.get("/alphas/missing")
    assert exc.value.status == 404
    assert len(adapter.calls) == 2


def test_invalid_credentials_never_retried(make_client):
    client, adapter = make_client([(401, {"detail": "INVALID_CREDENTIALS"}, {})])
    with pytest.raises(AuthError, match="Not retrying"):
        client.get("/operators")
    assert len(adapter.calls) == 1


def test_recaptcha_required_stops(make_client):
    client, adapter = make_client([(401, {"detail": "x", "recaptcha": ["This field is required."]}, {})])
    with pytest.raises(AuthError, match="reCAPTCHA"):
        client.get("/operators")
    assert len(adapter.calls) == 1


def test_biometrics_flow(make_client):
    prompts, echoes = [], []
    persona = (401, None, {"WWW-Authenticate": "persona", "Location": "/authentication/persona?inquiry=inq_1"})
    status = (200, {"user": {"id": "U9"}, "token": {"expiry": 14400}, "permissions": []}, {})
    client, adapter = make_client(
        [persona, (400, None, {}), (201, None, {}), status, OK],
        prompt=prompts.append,
        echo=echoes.append,
    )
    client.get("/operators")
    assert adapter.paths() == [
        "POST /authentication",
        "POST /authentication/persona",
        "POST /authentication/persona",
        "GET /authentication",
        "GET /operators",
    ]
    assert len(prompts) == 2
    assert "inquiry=inq_1" in echoes[0]
    assert client.auth.state.user_id == "U9"


def test_relogin_before_expiry(make_client, clock):
    short = (201, {"user": {"id": "U1"}, "token": {"expiry": 5000}}, {})
    client, adapter = make_client([short, OK, short, OK])
    client.get("/operators")
    clock.t += 3500  # 1500 s left < 2000 s threshold
    client.get("/operators")
    assert adapter.paths() == ["POST /authentication", "GET /operators", "POST /authentication", "GET /operators"]


def test_short_token_does_not_relogin_every_request(make_client):
    tiny = (201, {"user": {"id": "U1"}, "token": {"expiry": 600}}, {})
    client, adapter = make_client([tiny, OK, OK])
    client.get("/operators")
    client.get("/operators")
    assert adapter.paths().count("POST /authentication") == 1


def test_logs_have_no_secrets(make_client, caplog):
    caplog.set_level(logging.DEBUG, logger="vault")
    client, _ = make_client([LOGIN_OK, OK])
    client.get("/operators", params={"limit": 5})
    text = caplog.text
    assert PASSWORD not in text
    assert EMAIL not in text
    assert "GET /operators?limit=5 -> 200" in text
