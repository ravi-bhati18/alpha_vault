import json

from conftest import LOGIN_OK
from vault.client.session_store import SessionStore

STATUS_OK = (200, {"user": {"id": "U1"}, "token": {"expiry": 40000}, "permissions": []}, {})
OK = (200, {"results": []}, {})
NOW = 1_800_000_000.0


def _client(make_client, queue, store):
    return make_client(queue, session_store=store, wall=lambda: NOW)


def test_login_saves_session_and_next_run_reuses_it(make_client, tmp_path):
    store = SessionStore(tmp_path / "session.json")
    first, _ = _client(make_client, [LOGIN_OK, OK], store)
    first.session.cookies.set("t", "jwt-value", domain="api.example.test", path="/")
    first.get("/operators")
    saved = json.loads((tmp_path / "session.json").read_text())
    assert saved["user_id"] == "U1" and saved["cookies"][0]["value"] == "jwt-value"
    assert saved["expires_at_epoch"] > NOW + 14000

    second, adapter = _client(make_client, [STATUS_OK, OK], store)
    second.get("/operators")
    assert adapter.paths() == ["GET /authentication", "GET /operators"]
    assert "t=jwt-value" in adapter.calls[0].headers["Cookie"]


def test_rejected_saved_session_falls_back_to_login(make_client, tmp_path):
    store = SessionStore(tmp_path / "session.json")
    (tmp_path / "session.json").write_text(json.dumps(
        {"user_id": "U1", "expires_at_epoch": NOW + 30000, "cookies": [{"name": "t", "value": "old"}]}))
    client, adapter = _client(make_client, [(204, None, {}), LOGIN_OK, OK], store)
    client.get("/operators")
    assert adapter.paths() == ["GET /authentication", "POST /authentication", "GET /operators"]


def test_nearly_expired_saved_session_not_used(make_client, tmp_path):
    store = SessionStore(tmp_path / "session.json")
    (tmp_path / "session.json").write_text(json.dumps(
        {"user_id": "U1", "expires_at_epoch": NOW + 100, "cookies": [{"name": "t", "value": "old"}]}))
    client, adapter = _client(make_client, [LOGIN_OK, OK], store)
    client.get("/operators")
    assert adapter.paths() == ["POST /authentication", "GET /operators"]


def test_corrupt_session_file_ignored(tmp_path):
    (tmp_path / "s.json").write_text("{not json")
    assert SessionStore(tmp_path / "s.json").load() is None
