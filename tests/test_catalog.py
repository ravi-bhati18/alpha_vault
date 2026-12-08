from dataclasses import replace
from urllib.parse import parse_qsl, urlsplit

import pytest

from conftest import LOGIN_OK, test_settings
from vault.jobs.base import JobContext, get_state, run_job
from vault.jobs.catalog import DatafieldsJob, DatasetsJob, describe_plan
from vault.jobs.scope import Combo, combos
from vault.jobs.sync import SettingsJob
from vault.storage import db
from vault.storage.raw import RawArchive

OPTIONS = (200, {"actions": {"POST": {"settings": {"children": {
    "region": {"type": "choice", "choices": {"instrumentType": {"EQUITY": [
        {"value": "USA", "label": "USA"}, {"value": "KOR", "label": "KOR"}]}}},
    "universe": {"type": "choice", "choices": {"instrumentType": {"EQUITY": {"region": {
        "USA": [{"value": "TOP3000"}, {"value": "TOP500"}], "KOR": [{"value": "TOP600"}]}}}}},
    "delay": {"type": "choice", "choices": {"instrumentType": {"EQUITY": {"region": {
        "USA": [{"value": 1}, {"value": 0}], "KOR": [{"value": 1}]}}}}},
}}}}}, {})

# dataset id -> number of fields, the same in every combo
DATASETS = {"pv1": 7, "fund2": 3, "empty": 0}


class FakeCatalog:
    def __init__(self):
        self.calls = 0
        self.interrupt_on_call = None
        self.bad_combo = ("KOR", "1", "TOP600")

    def _params(self, request):
        return dict(parse_qsl(urlsplit(request.url).query))

    def datasets(self, request):
        p = self._params(request)
        if (p["region"], p["delay"], p["universe"]) == self.bad_combo:
            return (400, {"detail": "Invalid universe"}, {})
        results = [{"id": k, "name": k.upper(), "fieldCount": n, "category": {"id": "pv", "name": "Price Volume"}}
                   for k, n in DATASETS.items()]
        return (200, {"count": len(results), "results": results}, {})

    def datafields(self, request):
        self.calls += 1
        if self.calls == self.interrupt_on_call:
            raise KeyboardInterrupt
        p = self._params(request)
        ds, offset, limit = p["dataset.id"], int(p["offset"]), min(int(p["limit"]), 50)
        fields = [{"id": f"{ds}_f{i}", "dataset": {"id": ds, "name": ds}, "type": "MATRIX", "coverage": 0.9}
                  for i in range(DATASETS[ds])]
        return (200, {"count": len(fields), "results": fields[offset:offset + limit]}, {})


@pytest.fixture
def setup(make_client, tmp_path):
    fake = FakeCatalog()
    routes = {("OPTIONS", "/simulations"): OPTIONS, ("GET", "/data-sets"): fake.datasets,
              ("GET", "/data-fields"): fake.datafields}
    client, adapter = make_client([LOGIN_OK], routes=routes)
    conn = db.connect(tmp_path / "brain.db")
    messages = []
    ctx = JobContext(client=client, archive=RawArchive(tmp_path / "raw"), settings=replace(test_settings(root=tmp_path)),
                     conn=conn, echo=messages.append)
    run_job(SettingsJob(ctx))
    return ctx, fake, messages


def test_combos_from_settings(setup):
    ctx, _, _ = setup
    assert combos(ctx.conn) == sorted([
        Combo("EQUITY", "KOR", 1, "TOP600"),
        Combo("EQUITY", "USA", 0, "TOP3000"), Combo("EQUITY", "USA", 0, "TOP500"),
        Combo("EQUITY", "USA", 1, "TOP3000"), Combo("EQUITY", "USA", 1, "TOP500"),
    ])
    assert len(combos(ctx.conn, ["KOR"])) == 1


def test_datasets_job_skips_bad_combo_and_records_note(setup):
    ctx, _, _ = setup
    run_job(DatasetsJob(ctx))
    assert ctx.conn.execute("SELECT COUNT(*) FROM datasets").fetchone()[0] == 4 * 3
    error = ctx.conn.execute("SELECT error FROM extraction_runs WHERE job='datasets'").fetchone()[0]
    assert "KOR/D1/TOP600" in error


def test_datafields_plan_needs_no_network(setup):
    ctx, fake, _ = setup
    run_job(DatasetsJob(ctx))
    plan = describe_plan(ctx.conn, None)
    # USA D0 and D1, each with pv1 (7 fields) and fund2 (3): one download per dataset serves both universes
    assert (plan["tasks"], plan["requests"], plan["fields"], plan["rows"], plan["combos"]) == (4, 4, 20, 40, 4)
    assert fake.calls == 0


def test_datafields_full_then_resume_after_interrupt(setup):
    ctx, fake, _ = setup
    run_job(DatasetsJob(ctx))
    fake.interrupt_on_call = 3
    with pytest.raises(KeyboardInterrupt):
        run_job(DatafieldsJob(ctx))
    partial = ctx.conn.execute("SELECT COUNT(*) FROM datafields").fetchone()[0]
    assert 0 < partial < 40 and get_state(ctx.conn, "datafields")["status"] == "interrupted"

    fake.interrupt_on_call = None
    run_job(DatafieldsJob(ctx))
    assert ctx.conn.execute("SELECT COUNT(*) FROM datafields").fetchone()[0] == 40
    assert get_state(ctx.conn, "datafields")["status"] == "done"
    assert fake.calls == 5          # 2 before the interrupt, the interrupted one, 2 after: nothing downloaded twice
    row = ctx.conn.execute("SELECT dataset_id, region, delay, universe, raw_ref, stats_from FROM datafields "
                           "WHERE field_id='pv1_f6' AND universe='TOP500' AND delay=0").fetchone()
    assert tuple(row)[:4] == ("pv1", "USA", 0, "TOP500") and "#" in row["raw_ref"]
    # the wider universe is the one downloaded; the other one says whose statistics it carries
    assert row["stats_from"] == "TOP3000"
    assert ctx.conn.execute("SELECT COUNT(*) FROM datafields WHERE universe='TOP3000' AND stats_from IS NOT NULL").fetchone()[0] == 0


def test_datafields_pages_large_dataset(setup, monkeypatch):
    ctx, fake, _ = setup
    DATASETS["pv1"] = 120  # 3 pages of 50
    try:
        ctx.settings = replace(ctx.settings, datafields={"regions": ["KOR", "USA"]})
        run_job(DatasetsJob(ctx))
        run_job(DatafieldsJob(ctx))
        n = ctx.conn.execute("SELECT COUNT(*) FROM datafields WHERE dataset_id='pv1'").fetchone()[0]
        assert n == 120 * 4
        assert fake.calls == 2 * 3 + 2      # pv1: 3 pages per delay; fund2: 1 page per delay
    finally:
        DATASETS["pv1"] = 7


def test_datafields_second_sync_downloads_only_what_changed(setup):
    ctx, fake, messages = setup
    run_job(DatasetsJob(ctx))
    run_job(DatafieldsJob(ctx))
    assert fake.calls == 4
    ctx.conn.execute("UPDATE datafields SET coverage = 0.5, alpha_count = 9 WHERE universe = 'TOP500'")   # its own statistics

    run_job(DatasetsJob(ctx))
    run_job(DatafieldsJob(ctx))                      # nothing changed: no data-field request at all
    assert fake.calls == 4 and "nothing to download" in messages[-1]

    DATASETS["fund2"] = 5                            # the platform added two fields to one dataset
    try:
        run_job(DatasetsJob(ctx))
        assert describe_plan(ctx.conn, None)["requests"] == 2
        run_job(DatafieldsJob(ctx))
    finally:
        DATASETS["fund2"] = 3
    assert fake.calls == 6                           # fund2 for delay 0 and delay 1, nothing else
    assert ctx.conn.execute("SELECT COUNT(*) FROM datafields").fetchone()[0] == 48
    old, new = (ctx.conn.execute("SELECT coverage, alpha_count, stats_from FROM datafields WHERE field_id = ? AND universe = 'TOP500' "
                                 "AND delay = 1", (f,)).fetchone() for f in ("fund2_f0", "fund2_f4"))
    assert tuple(old) == (0.5, 9, "TOP3000")         # a row that was there keeps its own statistics
    assert tuple(new) == (0.9, None, "TOP3000")      # a new one takes the downloaded values and says from where

    ctx.full = True                                  # --full: everything again, still one universe per dataset
    run_job(DatafieldsJob(ctx))
    assert fake.calls == 10


def test_datafields_new_universe_is_filled_without_requests(setup):
    ctx, fake, messages = setup
    run_job(DatasetsJob(ctx))
    run_job(DatafieldsJob(ctx))
    ctx.conn.execute("DELETE FROM datafields WHERE universe = 'TOP500'")
    ctx.conn.execute("UPDATE datasets SET fields_synced_count = NULL WHERE universe = 'TOP500'")
    run_job(DatafieldsJob(ctx))
    assert fake.calls == 4
    assert ctx.conn.execute("SELECT COUNT(*) FROM datafields WHERE universe = 'TOP500' AND stats_from = 'TOP3000'").fetchone()[0] == 20
    assert any("no requests" in m for m in messages)
