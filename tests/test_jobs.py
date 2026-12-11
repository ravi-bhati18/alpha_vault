from dataclasses import replace
from datetime import datetime

import pytest

from conftest import LOGIN_OK, test_settings
from fake_brain import TZ, FakeAlphaServer, make_alphas
from vault.jobs.alpha_walker import AlphaWalker, initial_cursor
from vault.jobs.base import JobContext, get_state, run_job
from vault.jobs.sync import DiversityJob, OperatorsJob, SettingsJob, SubmittedJob, reparse_alphas
from vault.storage import db
from vault.storage.raw import RawArchive

START = datetime(2024, 4, 9, tzinfo=TZ)
ALPHAS_KEY = ("GET", "/users/self/alphas")


def small_settings(tmp_path):
    return replace(test_settings(root=tmp_path),
                   alphas={"page_size": 2, "window_cap": 6, "history_start": "2024-04-01", "workers": 3})


def make_ctx(make_client, tmp_path, server, limit=None, dry_run=False):
    client, adapter = make_client([LOGIN_OK], routes={ALPHAS_KEY: server})
    settings = small_settings(tmp_path)
    conn = None if dry_run else db.connect(tmp_path / "brain.db")
    ctx = JobContext(client=client, archive=RawArchive(tmp_path / "raw"), settings=settings, conn=conn,
                     dry_run=dry_run, limit=limit, echo=lambda _m: None)
    return ctx, adapter


def alpha_ids(conn):
    return {r[0] for r in conn.execute("SELECT alpha_id FROM alphas")}


def test_walker_covers_every_alpha_despite_cap(make_client):
    alphas = make_alphas(25, START, step_seconds=3600)
    alphas += make_alphas(4, START, step_seconds=0, prefix="SAME")  # 4 alphas in one second
    server = FakeAlphaServer(alphas, offset_cap=6, page_max=2)
    client, _ = make_client([LOGIN_OK], routes={ALPHAS_KEY: server})
    walker = AlphaWalker(client, page_size=2, window_cap=3)
    seen, truncated = set(), []
    for page in walker.pages({}, initial_cursor(START, datetime(2024, 4, 12, tzinfo=TZ))):
        seen |= {a["id"] for a in page.items}
        truncated += [page.window] if page.truncated else []
    # Only the 1-second cluster can exceed the cap; everything else is reachable.
    assert {a["id"] for a in alphas if not a["id"].startswith("SAME")} <= seen
    assert truncated


def test_submitted_job_end_to_end(make_client, tmp_path):
    alphas = make_alphas(12, START, 7200) + make_alphas(5, START, 5000, status="DECOMMISSIONED", prefix="D")
    alphas += make_alphas(3, START, 3000, status="UNSUBMITTED", prefix="U")
    ctx, _ = make_ctx(make_client, tmp_path, FakeAlphaServer(alphas, offset_cap=6, page_max=2))
    run = run_job(SubmittedJob(ctx))
    ids = alpha_ids(ctx.conn)
    assert ids == {a["id"] for a in alphas if a["status"] != "UNSUBMITTED"}
    assert run.rows_upserted >= 17
    state = get_state(ctx.conn, "submitted")
    assert state["status"] == "done" and state["cursor_json"] is None
    assert ctx.conn.execute("SELECT status FROM extraction_runs").fetchone()[0] == "done"
    assert ctx.conn.execute("SELECT COUNT(*) FROM alpha_checks").fetchone()[0] == 17
    ref = ctx.conn.execute("SELECT raw_ref FROM alphas LIMIT 1").fetchone()[0]
    assert ref.startswith("submitted/") and "#" in ref


def test_reparse_rebuilds_from_raw_without_network(make_client, tmp_path):
    alphas = make_alphas(4, START, 7200)
    alphas[0].update(type="RA_PARENT", children=["A00001"])
    alphas[1].update(type="RA_CHILD", parent="A00000")
    server = FakeAlphaServer(alphas, offset_cap=6, page_max=2)
    ctx, _ = make_ctx(make_client, tmp_path, server)
    run_job(SubmittedJob(ctx))
    ctx.conn.execute("DELETE FROM alphas")
    calls = server.calls
    files, rows = reparse_alphas(ctx.conn, tmp_path / "raw", "submitted")
    assert server.calls == calls and files > 0
    family = dict(ctx.conn.execute("SELECT alpha_id, COALESCE(parent_id, children_json) FROM alphas "
                                   "WHERE type LIKE 'RA_%'").fetchall())
    assert family == {"A00000": '["A00001"]', "A00001": "A00000"}
    assert alpha_ids(ctx.conn) == {a["id"] for a in alphas}


def test_interrupt_then_resume_has_no_gaps_or_duplicates(make_client, tmp_path):
    alphas = make_alphas(15, START, 7200)
    server = FakeAlphaServer(alphas, offset_cap=6, page_max=2)
    server.interrupt_on_call = 6
    ctx, _ = make_ctx(make_client, tmp_path, server)
    with pytest.raises(KeyboardInterrupt):
        run_job(SubmittedJob(ctx))
    state = get_state(ctx.conn, "submitted")
    assert state["status"] == "interrupted" and state["cursor_json"]
    partial = alpha_ids(ctx.conn)
    assert 0 < len(partial) < 15

    server.interrupt_on_call = None
    run_job(SubmittedJob(ctx))
    assert alpha_ids(ctx.conn) == {a["id"] for a in alphas}
    statuses = [r[0] for r in ctx.conn.execute("SELECT status FROM extraction_runs ORDER BY run_id")]
    assert statuses == ["interrupted", "done"]


def test_limit_stops_partial_and_resumes(make_client, tmp_path):
    alphas = make_alphas(10, START, 7200)
    ctx, _ = make_ctx(make_client, tmp_path, FakeAlphaServer(alphas, offset_cap=6, page_max=2), limit=3)
    run_job(SubmittedJob(ctx))
    assert get_state(ctx.conn, "submitted")["status"] == "partial"
    ctx.limit = None
    run_job(SubmittedJob(ctx))
    assert alpha_ids(ctx.conn) == {a["id"] for a in alphas}


def test_dry_run_writes_nothing(make_client, tmp_path):
    server = FakeAlphaServer(make_alphas(5, START, 60))
    ctx, adapter = make_ctx(make_client, tmp_path, server, dry_run=True)
    messages = []
    ctx.echo = messages.append
    assert run_job(SubmittedJob(ctx)) is None
    assert "5 ACTIVE" in messages[0]
    assert server.calls == 1
    assert not (tmp_path / "brain.db").exists()
    assert not (tmp_path / "raw").exists()


def test_small_jobs(make_client, tmp_path):
    routes = {
        ("OPTIONS", "/simulations"): (200, {"actions": {"POST": {"settings": {"children": {
            "pasteurization": {"type": "choice", "choices": [{"value": "ON", "label": "On"}, {"value": "OFF", "label": "Off"}]},
        }}}}}, {}),
        ("GET", "/operators"): (200, [{"name": "rank", "category": "Cross Sectional", "scope": ["REGULAR"]}], {}),
        ("GET", "/users/U1/activities/diversity"): (200, {"count": 1, "alphas": [
            {"region": "USA", "delay": 1, "alphaCount": 1, "dataCategory": {"id": "pv", "name": "Price Volume"}}]}, {}),
    }
    client, _ = make_client([LOGIN_OK], routes=routes)
    conn = db.connect(tmp_path / "brain.db")
    ctx = JobContext(client=client, archive=RawArchive(tmp_path / "raw"), settings=small_settings(tmp_path),
                     conn=conn, echo=lambda _m: None)
    for job in (SettingsJob, OperatorsJob, DiversityJob, SettingsJob):  # settings twice: re-run is safe
        run_job(job(ctx))
    assert conn.execute("SELECT COUNT(*) FROM settings_options").fetchone()[0] == 2
    assert conn.execute("SELECT scope_json FROM operators").fetchone()[0] == '["REGULAR"]'
    assert conn.execute("SELECT data_category_id FROM diversity_snapshots").fetchone()[0] == "pv"
    assert conn.execute("SELECT COUNT(*) FROM extraction_runs WHERE status='done'").fetchone()[0] == 4


def walk(make_client, alphas, workers, stop_after=None, cursor=None, cap=6):
    server = FakeAlphaServer(alphas, offset_cap=cap, page_max=2)
    client, _ = make_client([LOGIN_OK], routes={ALPHAS_KEY: server})
    walker = AlphaWalker(client, page_size=2, window_cap=cap, workers=workers)
    seen, last = [], cursor
    for n, page in enumerate(walker.pages({}, cursor or initial_cursor(START, datetime(2024, 4, 12, tzinfo=TZ))), 1):
        seen += [] if page.split else [a["id"] for a in page.items]
        last = page.cursor
        if stop_after is not None and n >= stop_after:
            break
    return seen, last, server.calls


def test_windows_ahead_are_fetched_together_and_nothing_is_lost(make_client):
    alphas = make_alphas(57, START, 4000)
    everything = {a["id"] for a in alphas}      # an alpha on a window's edge may come twice: it is upserted
    for workers in (1, 3):
        seen, last, _ = walk(make_client, alphas, workers)
        assert set(seen) == everything and last is None
    # stopped in the middle (pages fetched ahead are thrown away) and started again from the saved cursor
    first, cursor, _ = walk(make_client, alphas, 3, stop_after=9)
    rest, last, _ = walk(make_client, alphas, 3, cursor=cursor)
    assert set(first + rest) == everything and last is None

