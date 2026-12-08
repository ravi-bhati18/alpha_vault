import json
import logging

import pytest
import requests

from conftest import make_response
from vault.credentials import CredentialsError, load_credentials, mask_email
from vault.logging_setup import RedactFilter
from vault.storage.raw import RawArchive, meta_from_response, read_raw


def test_credentials_file(tmp_path):
    f = tmp_path / ".brain_credentials"
    f.write_text(json.dumps(["a@example.com", "pw"]))
    assert load_credentials(f) == ("a@example.com", "pw")


@pytest.mark.parametrize("content", ['{"email": "a@example.com"}', '["only-one"]', "not json"])
def test_credentials_file_bad_format(tmp_path, content):
    f = tmp_path / ".brain_credentials"
    f.write_text(content)
    with pytest.raises(CredentialsError):
        load_credentials(f)


def test_credentials_env_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAIN_EMAIL", "env@example.com")
    monkeypatch.setenv("BRAIN_PASSWORD", "envpw")
    assert load_credentials(tmp_path / "missing", tmp_path / "missing.env") == ("env@example.com", "envpw")


def test_credentials_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("BRAIN_EMAIL", raising=False)
    monkeypatch.delenv("BRAIN_PASSWORD", raising=False)
    with pytest.raises(CredentialsError):
        load_credentials(tmp_path / "missing", tmp_path / "missing.env")


def test_mask_email():
    assert mask_email("login as sam.k@example.com ok") == "login as s***@example.com ok"


def test_redact_filter_masks_args():
    record = logging.LogRecord("vault", logging.INFO, __file__, 1, "user %s", ("x.y@example.org",), None)
    RedactFilter().filter(record)
    assert record.getMessage() == "user x***@example.org"


def test_raw_roundtrip_and_safe_headers(tmp_path):
    req = requests.Request("GET", "https://api.example.test/operators").prepare()
    resp = make_response(req, (200, [{"name": "rank"}], {"Set-Cookie": "t=jwt", "x-ratelimit-remaining-second": "4"}))
    archive = RawArchive(tmp_path)
    path = archive.write_page("operators", 1, resp.json(), meta_from_response(resp))
    assert path.name == "page_00001.json.gz"
    data = read_raw(path)
    assert data["body"] == [{"name": "rank"}]
    assert data["meta"]["status"] == 200
    assert data["meta"]["headers"] == {"x-ratelimit-remaining-second": "4"}
    assert not list(tmp_path.rglob("*.tmp"))
