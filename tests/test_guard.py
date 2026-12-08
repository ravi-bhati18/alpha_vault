import pytest

from conftest import BASE, FakeAdapter
from vault.client.guard import GuardedSession, WriteBlockedError, check_request


@pytest.mark.parametrize(
    "method,path",
    [
        ("GET", "/authentication"),
        ("POST", "/authentication"),
        ("DELETE", "/authentication"),
        ("POST", "/authentication/persona?inquiry=inq_abc"),
        ("OPTIONS", "/simulations"),
        ("GET", "/operators"),
        ("GET", "/data-sets?region=USA&delay=1"),
        ("GET", "/data-fields?limit=50&offset=100"),
        ("GET", "/users/self/alphas?limit=100&offset=0"),
        ("GET", "/users/U1/activities/diversity?grouping=region,delay,dataCategory"),
        ("GET", "/alphas/abc123"),
        ("GET", "/alphas/abc123/recordsets"),
        ("GET", "/alphas/abc123/recordsets/yearly-stats"),
        ("GET", "/alphas/abc123/check"),
        ("GET", "/alphas/abc123/correlations/self"),
        ("get", "/operators"),
    ],
)
def test_allowed(method, path):
    check_request(method, BASE + path, BASE)


@pytest.mark.parametrize(
    "method,path",
    [
        ("POST", "/simulations"),
        ("GET", "/simulations/abc"),
        ("POST", "/alphas/abc/submit"),
        ("GET", "/alphas/abc/submit"),
        ("PATCH", "/alphas/abc"),
        ("PUT", "/alphas/abc"),
        ("DELETE", "/alphas/abc"),
        ("POST", "/alphas/abc"),
        ("OPTIONS", "/alphas/abc"),
        ("HEAD", "/operators"),
        ("POST", "/operators"),
        ("PATCH", "/users/self"),
        ("GET", "/alphas/abc/../../simulations"),
        ("GET", "/alphas/abc%2Fsubmit"),
        ("GET", "/teams/T1/alphas"),
        ("DELETE", "/authentication/persona"),
    ],
)
def test_blocked(method, path):
    with pytest.raises(WriteBlockedError):
        check_request(method, BASE + path, BASE)


@pytest.mark.parametrize("url", ["https://evil.test/operators", "http://api.example.test/operators"])
def test_foreign_host_or_scheme_blocked(url):
    with pytest.raises(WriteBlockedError):
        check_request("GET", url, BASE)


def test_session_blocks_before_network():
    adapter = FakeAdapter([(201, {}, {})])
    session = GuardedSession(BASE)
    session.mount("https://", adapter)
    with pytest.raises(WriteBlockedError):
        session.post(BASE + "/simulations", json={"regular": "close"})
    with pytest.raises(WriteBlockedError):
        session.patch(BASE + "/alphas/abc", json={"name": "x"})
    assert adapter.calls == []


def test_session_never_follows_redirects():
    adapter = FakeAdapter([(302, None, {"Location": BASE + "/simulations"})])
    session = GuardedSession(BASE)
    session.mount("https://", adapter)
    resp = session.get(BASE + "/operators")
    assert resp.status_code == 302
    assert len(adapter.calls) == 1
