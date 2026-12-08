from conftest import LOGIN_OK
from vault.jobs.discover import Discovery, describe, summarize
from vault.storage.raw import RawArchive, read_raw

SCOPE = {"instrumentType": "EQUITY", "region": "USA", "delay": 1, "universe": "TOP3000"}
ALPHA_ITEM = {"id": "A1", "status": "UNSUBMITTED", "settings": {"region": "USA"}, "is": {"sharpe": 1.2}}


def routes():
    return {
        ("POST", "/authentication"): LOGIN_OK,
        ("GET", "/authentication"): (200, {"user": {"id": "U1"}, "token": {"expiry": 14000}}, {}),
        ("OPTIONS", "/simulations"): (200, {"actions": {"POST": {"settings": {"children": {}}}}}, {}),
        ("GET", "/operators"): (200, [{"name": "rank", "scope": ["REGULAR"]}], {}),
        ("GET", "/data-sets"): (200, {"count": 1, "results": [{"id": "pv1"}]}, {}),
        ("GET", "/data-fields"): (200, {"count": 900, "results": [{"id": "close"}]}, {}),
        # First attempt (with order=) rejected, second accepted, then the status=ACTIVE probe.
        ("GET", "/users/self/alphas"): [
            (400, {"order": ["invalid"]}, {}),
            (200, {"count": 3, "next": "x", "results": [ALPHA_ITEM]}, {}),
            (200, {"count": 1, "results": [{**ALPHA_ITEM, "status": "ACTIVE"}]}, {}),
        ],
        ("GET", "/alphas/A1"): (200, {**ALPHA_ITEM, "regular": {"code": "rank(close)"}}, {}),
        ("GET", "/users/U1/activities/diversity"): (200, {"count": 0, "alphas": []}, {}),
    }


def test_discovery_end_to_end(make_client, tmp_path):
    client, adapter = make_client(routes=routes())
    report = Discovery(client, RawArchive(tmp_path), SCOPE).run()
    probes = {p["name"]: p for p in report["probes"]}

    assert all(p["ok"] for p in probes.values()), [n for n, p in probes.items() if not p["ok"]]
    assert probes["my_alphas"]["params"] == {"limit": 5, "offset": 0}
    assert probes["my_alphas"]["failed_attempts"][0]["status"] == 400
    assert probes["my_alphas"]["summary"]["count"] == 3
    assert probes["submitted_alphas"]["summary"]["item_status_values"] == ["ACTIVE"]
    assert report["alpha_list_vs_detail"]["only_in_detail"] == ["regular", "regular.code"]
    assert read_raw(tmp_path.joinpath(probes["operators"]["raw_file"]))["body"][0]["name"] == "rank"
    # Only reads (plus the login POST) ever went out.
    assert {c.method for c in adapter.calls} <= {"GET", "OPTIONS", "POST"}
    assert [c for c in adapter.calls if c.method == "POST"][0].url.endswith("/authentication")


def test_paging_probes(make_client, tmp_path):
    page = (200, {"count": 10000, "results": [{**ALPHA_ITEM, "dateCreated": "2024-05-01T00:00:00-05:00",
                                               "dataset": {"id": "pv1"}}]}, {})
    client, adapter = make_client(
        [LOGIN_OK],
        routes={("GET", "/users/self/alphas"): page, ("GET", "/data-fields"): page},
    )
    client.auth.ensure()
    results = Discovery(client, RawArchive(tmp_path), SCOPE).paging_probes("pv1")
    assert len(results) == 13 and all(r.ok for r in results)
    by_name = {r.name: r for r in results}
    assert by_name["alphas_created_before"].summary["dateCreated_range"][0].startswith("2024-05-01")
    assert by_name["datafields_by_dataset"].summary["dataset_ids"] == ["pv1"]
    urls = [c.url for c in adapter.calls]
    assert any("dateCreated%3C=2025-01-01T00%3A00%3A00-05%3A00" in u for u in urls)
    assert any("dataset.id=pv1" in u for u in urls)


def test_window_probes_flag_boundary(make_client, tmp_path):
    t = "2026-11-03T00:29:45-05:00"
    page = (200, {"count": 2, "results": [{**ALPHA_ITEM, "dateCreated": t}, {**ALPHA_ITEM, "dateCreated": "2026-11-02T10:00:00-05:00"}]}, {})
    client, adapter = make_client([LOGIN_OK], routes={("GET", "/users/self/alphas"): page})
    client.auth.ensure()
    results = {r.name: r for r in Discovery(client, RawArchive(tmp_path), SCOPE).window_probes(t)}
    assert len(results) == 9
    assert results["alphas_created_lt_boundary"].summary["boundary_included"] is True
    assert results["alphas_sharpe_gt_1"].summary["is_sharpe_range"] == [1.2, 1.2]
    assert any("dateCreated%3E=2026-10-01T00%3A00%3A00-04%3A00" in c.url for c in adapter.calls)
    assert any("is.sharpe%3E=1" in c.url for c in adapter.calls)


def test_describe_and_summarize():
    body = {"count": 2, "results": [{"id": "a", "tags": [], "is": {"sharpe": 1.0}}, {"id": "b"}]}
    assert describe(body) == {"count": "int", "results": [{"id": "str", "tags": [], "is": {"sharpe": "float"}}, "... 2 items"]}
    s = summarize(body)
    assert s["items_returned"] == 2 and s["item_keys"] == ["id", "is", "tags"]
