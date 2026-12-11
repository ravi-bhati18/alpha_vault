"""Data fields a whole market at a time (`datafields.bulk: true`), with the paged download as the way back."""
import json
from dataclasses import replace
from urllib.parse import parse_qsl, urlsplit

import pytest

from conftest import LOGIN_OK, test_settings
from test_catalog import OPTIONS
from vault.jobs.base import JobContext, get_state, run_job
from vault.jobs.catalog import BULK_ACCEPT, DatafieldsJob, DatasetsJob, describe_plan
from vault.jobs.sync import SettingsJob
from vault.storage import db
from vault.storage.raw import RawArchive

FIELDS = {"pv1": 7, "fund2": 3}          # dataset id -> number of fields, the same in every market


class FakeMarkets:
    """A platform that hands a market over whole at API version 3.0 and pages 50 fields with `dataset.id`."""

    def __init__(self):
        self.listed = dict(FIELDS)       # what the dataset list says
        self.bulk, self.paged = [], []   # the requests of each kind
        self.empty: set[tuple] = set()   # markets answered with an empty list
        self.refused: set[tuple] = set()  # markets answered with HTTP 400
        self.short: dict[tuple, int] = {}  # (region, delay, universe, dataset) -> fields missing from the whole answer
        self.interrupt_on_bulk = None
        self.whole, self.whole_ok = [], True   # datasets asked for in one request, and whether the platform gives them so

    @staticmethod
    def _params(request):
        return dict(parse_qsl(urlsplit(request.url).query))

    def datasets(self, request):
        assert "version" not in request.headers.get("Accept", "")       # only the bulk read asks for a version
        p = self._params(request)
        if p["region"] == "KOR":
            return (400, {"detail": "Invalid universe"}, {})
        results = [{"id": k, "name": k.upper(), "fieldCount": n, "category": {"id": "pv", "name": "Price Volume"}}
                   for k, n in self.listed.items()]
        return (200, {"count": len(results), "results": results}, {})

    @staticmethod
    def _fields(dataset, n, market):
        return [{"id": f"{dataset}_f{i}", "dataset": {"id": dataset, "name": dataset}, "type": "MATRIX",
                 "coverage": 0.5 if market[2] == "TOP500" else 0.9} for i in range(n)]

    def datafields(self, request):
        p = self._params(request)
        market = (p["region"], int(p["delay"]), p["universe"])
        if "dataset.id" in p and "limit" not in p:      # one dataset asked for whole
            assert request.headers["Accept"] == BULK_ACCEPT["Accept"] and "offset" not in p
            self.whole.append((*market, p["dataset.id"]))
            fields = self._fields(p["dataset.id"], FIELDS[p["dataset.id"]], market)
            return (200, {"count": len(fields), "results": fields if self.whole_ok else fields[:20]}, {})
        if "dataset.id" in p:
            self.paged.append((*market, p["dataset.id"]))
            fields = self._fields(p["dataset.id"], FIELDS[p["dataset.id"]], market)
            offset = int(p["offset"])
            return (200, {"count": len(fields), "results": fields[offset:offset + 50]}, {})
        assert request.headers["Accept"] == BULK_ACCEPT["Accept"] and "limit" not in p and "offset" not in p
        self.bulk.append(market)
        if len(self.bulk) == self.interrupt_on_bulk:
            raise KeyboardInterrupt
        if market in self.refused:
            return (400, ["Invalid query"], {})
        if market in self.empty:
            return (200, {"count": 0, "results": []}, {})
        fields = [f for d, n in FIELDS.items() for f in self._fields(d, n - self.short.get((*market, d), 0), market)]
        return (200, {"count": len(fields), "results": fields}, {})


@pytest.fixture
def setup(make_client, tmp_path):
    fake = FakeMarkets()
    routes = {("OPTIONS", "/simulations"): OPTIONS, ("GET", "/data-sets"): fake.datasets,
              ("GET", "/data-fields"): fake.datafields}
    client, _ = make_client([LOGIN_OK], routes=routes)
    conn = db.connect(tmp_path / "brain.db")
    messages = []
    ctx = JobContext(client=client, archive=RawArchive(tmp_path / "raw"),
                     settings=replace(test_settings(root=tmp_path), datafields={"bulk": True}), conn=conn, echo=messages.append)
    run_job(SettingsJob(ctx))
    run_job(DatasetsJob(ctx))
    return ctx, fake, messages


def count(conn, sql, *args):
    return conn.execute(sql, args).fetchone()[0]


def in_sync(conn):
    return count(conn, "SELECT COUNT(*) FROM datasets WHERE field_count > 0 AND fields_synced_count = field_count")


def test_a_market_is_one_request(setup):
    ctx, fake, messages = setup
    plan = describe_plan(ctx.conn, None, bulk=True)
    assert (plan["requests"], plan["fields"], plan["tasks"]) == (4, 40, 8) and not fake.bulk       # no network for the plan

    run_job(DatafieldsJob(ctx))
    assert sorted(fake.bulk) == [("USA", 0, "TOP3000"), ("USA", 0, "TOP500"), ("USA", 1, "TOP3000"), ("USA", 1, "TOP500")]
    assert not fake.paged
    assert count(ctx.conn, "SELECT COUNT(*) FROM datafields") == 40 and in_sync(ctx.conn) == 8
    # every universe has its own statistics now, none is a copy of another one
    assert count(ctx.conn, "SELECT COUNT(*) FROM datafields WHERE stats_from IS NOT NULL OR stats_synced_at IS NULL") == 0
    assert count(ctx.conn, "SELECT COUNT(*) FROM datafields WHERE universe = 'TOP500' AND coverage = 0.5") == 20
    row = ctx.conn.execute("SELECT dataset_id, raw_ref FROM datafields WHERE field_id = 'pv1_f6' AND universe = 'TOP500' AND delay = 0").fetchone()
    assert row["dataset_id"] == "pv1" and "#" in row["raw_ref"]
    assert any("4 of 4 markets came whole" in m for m in messages)
    assert get_state(ctx.conn, "datafields")["status"] == "done" and get_state(ctx.conn, "datafields")["cursor_json"] is None

    run_job(DatafieldsJob(ctx))                      # nothing changed: no request at all
    assert len(fake.bulk) == 4 and "nothing to download" in messages[-1]


def test_only_the_market_with_a_changed_dataset_is_asked_again(setup):
    ctx, fake, _ = setup
    run_job(DatafieldsJob(ctx))
    ctx.conn.execute("UPDATE datasets SET field_count = 8 WHERE dataset_id = 'pv1' AND delay = 1 AND universe = 'TOP3000'")
    FIELDS["pv1"] = 8
    try:
        run_job(DatafieldsJob(ctx))
    finally:
        FIELDS["pv1"] = 7
    assert fake.bulk[4:] == [("USA", 1, "TOP3000")] and not fake.paged
    assert count(ctx.conn, "SELECT COUNT(*) FROM datafields") == 41


def test_a_dataset_that_came_short_is_paged(setup):
    ctx, fake, messages = setup
    for universe in ("TOP3000", "TOP500"):                # the whole answers miss two fields of one dataset
        fake.short[("USA", 1, universe, "pv1")] = 2
    run_job(DatafieldsJob(ctx))
    assert len(fake.bulk) == 4 and fake.paged == [("USA", 1, "TOP3000", "pv1")]      # once, for both universes
    assert count(ctx.conn, "SELECT COUNT(*) FROM datafields") == 40 and in_sync(ctx.conn) == 8
    assert any("1 datasets differ" in m for m in messages)
    run_job(DatafieldsJob(ctx))                           # and it is settled: nothing is asked again
    assert len(fake.bulk) == 4 and len(fake.paged) == 1


def test_a_dataset_short_in_one_universe_is_filled_from_the_other(setup):
    ctx, fake, messages = setup
    fake.short[("USA", 1, "TOP3000", "pv1")] = 2
    run_job(DatafieldsJob(ctx))
    assert len(fake.bulk) == 4 and not fake.paged          # the other universe has the same dataset complete
    assert count(ctx.conn, "SELECT COUNT(*) FROM datafields") == 40 and in_sync(ctx.conn) == 8
    assert count(ctx.conn, "SELECT COUNT(*) FROM datafields WHERE universe = 'TOP3000' AND stats_from = 'TOP500'") == 2


@pytest.mark.parametrize("how", ["empty", "refused"])
def test_a_market_that_does_not_come_whole_is_paged(setup, how):
    ctx, fake, messages = setup
    getattr(fake, how).update({("USA", 0, "TOP3000"), ("USA", 0, "TOP500")})
    run_job(DatafieldsJob(ctx))
    assert len(fake.bulk) == 4
    # the old way: each dataset once for the wider universe, the other universe filled from it
    assert sorted(fake.paged) == [("USA", 0, "TOP3000", "fund2"), ("USA", 0, "TOP3000", "pv1")]
    assert count(ctx.conn, "SELECT COUNT(*) FROM datafields") == 40 and in_sync(ctx.conn) == 8
    assert count(ctx.conn, "SELECT COUNT(*) FROM datafields WHERE delay = 0 AND universe = 'TOP500' AND stats_from = 'TOP3000'") == 10
    assert any("not handed over whole" in m for m in messages)
    assert get_state(ctx.conn, "datafields")["status"] == "done"


def test_a_full_pass_goes_on_where_it_stopped(setup):
    ctx, fake, _ = setup
    run_job(DatafieldsJob(ctx))
    ctx.full = True
    fake.bulk.clear()
    fake.interrupt_on_bulk = 3
    with pytest.raises(KeyboardInterrupt):
        run_job(DatafieldsJob(ctx))
    state = get_state(ctx.conn, "datafields")
    cursor = json.loads(state["cursor_json"])
    assert state["status"] == "interrupted" and cursor["full"] is True and len(cursor["bulk_done"]) == 2
    assert cursor["progress"]["unit"] == "markets" and (cursor["progress"]["done"], cursor["progress"]["total"]) == (2, 4)

    ctx.full = False                                      # the button of the dashboard: an interrupted full pass stays one
    fake.interrupt_on_bulk = None
    run_job(DatafieldsJob(ctx))
    assert len(fake.bulk) == 5 and len(set(fake.bulk)) == 4          # two before, the interrupted one, the two that were left
    assert not fake.paged and get_state(ctx.conn, "datafields")["cursor_json"] is None


def test_a_full_pass_fills_a_market_that_does_not_come_whole(setup):
    ctx, fake, messages = setup
    run_job(DatafieldsJob(ctx))
    ctx.full = True
    fake.empty.add(("USA", 1, "TOP500"))
    run_job(DatafieldsJob(ctx))
    assert len(fake.bulk) == 8
    assert not fake.paged          # the other universe of the region came whole: the field list is taken from it
    assert any("no requests" in m for m in messages)
    assert count(ctx.conn, "SELECT COUNT(*) FROM datafields") == 40 and in_sync(ctx.conn) == 8


def test_my_research_targets_come_first(setup):
    ctx, fake, _ = setup
    ctx.settings = replace(ctx.settings, datafields={"bulk": True, "order": "targets"})
    ctx.conn.executemany("INSERT INTO alphas (alpha_id, region, delay, first_seen_at, last_synced_at) VALUES (?, 'USA', 1, 'x', 'x')",
                         [(f"a{i}",) for i in range(3)])
    run_job(DatafieldsJob(ctx))
    assert [m[1] for m in fake.bulk] == [1, 1, 0, 0]


def test_without_the_switch_fields_are_paged_as_before(setup):
    ctx, fake, _ = setup
    ctx.settings = replace(ctx.settings, datafields={})
    run_job(DatafieldsJob(ctx))
    assert not fake.bulk and len(fake.paged) == 4 and count(ctx.conn, "SELECT COUNT(*) FROM datafields") == 40



@pytest.mark.parametrize("whole_ok", [True, False])
def test_a_large_dataset_of_a_market_that_does_not_come_whole_is_asked_for_in_one_request(setup, monkeypatch, whole_ok):
    """Region ALL answers a whole-market request with nothing (public edition, 9 Dec 2026: 774 paged requests).
    Its datasets are then asked for whole, one request each; a platform that does not do that is paged as before."""
    ctx, fake, messages = setup
    for name in ("big3", "big4", "big5"):
        monkeypatch.setitem(FIELDS, name, 120)
        fake.listed[name] = 120
    run_job(DatasetsJob(ctx))
    fake.empty.update({("USA", 0, "TOP3000"), ("USA", 0, "TOP500")})
    fake.whole_ok = whole_ok
    run_job(DatafieldsJob(ctx))
    big = [d for *_, d in fake.paged if d.startswith("big")]
    if whole_ok:
        assert sorted(d for *_, d in fake.whole) == ["big3", "big4", "big5"] and not big     # 3 requests, not 9
    else:
        assert len(fake.whole) == 2 and len(big) == 9          # two tries, then this market is only paged
    assert not any(d in ("pv1", "fund2") for *_, d in fake.whole)                             # one page anyway
    assert count(ctx.conn, "SELECT COUNT(*) FROM datafields WHERE dataset_id LIKE 'big%' AND delay = 0 AND universe = 'TOP3000'") == 360
    assert in_sync(ctx.conn) == count(ctx.conn, "SELECT COUNT(*) FROM datasets WHERE field_count > 0")
    assert get_state(ctx.conn, "datafields")["status"] == "done"
