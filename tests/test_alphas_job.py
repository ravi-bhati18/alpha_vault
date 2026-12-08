from dataclasses import replace
from datetime import datetime, timedelta

import pytest

from conftest import LOGIN_OK, test_settings
from fake_brain import TZ, FakeAlphaServer, make_alphas
from vault.jobs.alphas import AlphasJob, build_passes
from vault.jobs.base import JobContext, get_state, run_job
from vault.storage import db
from vault.storage.lock import SyncLocked, sync_lock
from vault.storage.raw import RawArchive

START = datetime(2024, 4, 9, tzinfo=TZ)
ALPHAS_KEY = ("GET", "/users/self/alphas")
CFG = {"page_size": 2, "window_cap": 3, "history_start": "2024-04-01",
       "recent_count": 5, "min_sharpe": 1.5, "include_submitted": True, "include_hidden": True}


def universe():
    """30 unsubmitted alphas (sharpe 1.0..1.029, one every 6 h), plus special cases."""
    alphas = make_alphas(30, START, 6 * 3600, status="UNSUBMITTED")
    alphas[2]["is"]["sharpe"] = 2.0          # old but good: sharpe pass
    alphas[3]["hidden"] = True               # hidden: hidden pass
    alphas += make_alphas(2, START + timedelta(hours=1), 3600 * 50, status="ACTIVE", prefix="S")
    return alphas


def expected_backfill(alphas):
    visible = sorted((a for a in alphas if not a["hidden"] and a["status"] == "UNSUBMITTED"),
                     key=lambda a: a["dateCreated"])
    newest = {a["id"] for a in visible[-5:]}
    good = {a["id"] for a in alphas if a["is"]["sharpe"] >= 1.5}
    hidden = {a["id"] for a in alphas if a["hidden"]}
    submitted = {a["id"] for a in alphas if a["status"] == "ACTIVE"}
    return newest | good | hidden | submitted


@pytest.fixture
def make_ctx(make_client, tmp_path):
    def factory(server, cfg=CFG, dry_run=False):
        client, _ = make_client([LOGIN_OK], routes={ALPHAS_KEY: server})
        settings = replace(test_settings(root=tmp_path), alphas=dict(cfg))
        conn = db.connect_readonly(tmp_path / "brain.db") if dry_run else db.connect(tmp_path / "brain.db")
        return JobContext(client=client, archive=RawArchive(tmp_path / "raw"), settings=settings, conn=conn,
                          dry_run=dry_run, echo=lambda _m: None)
    return factory


def ids(conn):
    return {r[0] for r in conn.execute("SELECT alpha_id FROM alphas")}


def test_build_passes():
    assert [p["name"] for p in build_passes(CFG, "backfill", None)] == \
        ["recent", "sharpe", "active", "decommissioned", "hidden"]
    assert [p["name"] for p in build_passes(CFG, "incremental", "x")] == ["modified", "hidden"]
    assert build_passes({**CFG, "include_hidden": False, "min_sharpe": None}, "backfill", None)[1]["name"] == "active"


def test_backfill_scope(make_ctx):
    alphas = universe()
    ctx = make_ctx(FakeAlphaServer(alphas, offset_cap=3, page_max=2))
    run_job(AlphasJob(ctx))
    got = ids(ctx.conn)
    assert expected_backfill(alphas) <= got
    # Only the newest-N pass should bring in ordinary alphas: old, low-sharpe, visible ones stay out.
    assert "A00000" not in got
    assert get_state(ctx.conn, "alphas")["status"] == "done"


def test_interrupt_in_recent_pass_then_resume(make_ctx):
    alphas = universe()
    server = FakeAlphaServer(alphas, offset_cap=3, page_max=2)
    server.interrupt_on_call = 3
    ctx = make_ctx(server)
    with pytest.raises(KeyboardInterrupt):
        run_job(AlphasJob(ctx))
    state = get_state(ctx.conn, "alphas")
    assert state["status"] == "interrupted" and '"pass": 0' in state["cursor_json"]
    server.interrupt_on_call = None
    run_job(AlphasJob(ctx))
    assert expected_backfill(alphas) <= ids(ctx.conn)


def test_second_run_is_incremental(make_ctx):
    alphas = universe()
    server = FakeAlphaServer(alphas, offset_cap=3, page_max=2)
    ctx = make_ctx(server)
    run_job(AlphasJob(ctx))
    before = ids(ctx.conn)

    now = datetime.now(TZ).replace(microsecond=0)
    alphas[0]["dateModified"] = now.isoformat()          # an old alpha edited today
    alphas[0]["name"] = "renamed"
    new = make_alphas(1, now - timedelta(hours=1), 1, status="UNSUBMITTED", prefix="NEW")[0]
    alphas.append(new)
    run_job(AlphasJob(ctx))

    after = ids(ctx.conn)
    assert after == before | {"A00000", new["id"]}
    assert ctx.conn.execute("SELECT name FROM alphas WHERE alpha_id='A00000'").fetchone()[0] == "renamed"
    cursor_modes = [r[0] for r in ctx.conn.execute("SELECT status FROM extraction_runs WHERE job='alphas'")]
    assert cursor_modes == ["done", "done"]


def test_full_flag_forces_backfill(make_ctx):
    ctx = make_ctx(FakeAlphaServer(universe(), offset_cap=3, page_max=2))
    run_job(AlphasJob(ctx))
    ctx.full = True
    job = AlphasJob(ctx)
    assert job._mode() == ("backfill", None)


def test_dry_run_one_probe_and_no_writes(make_ctx, tmp_path):
    server = FakeAlphaServer(universe())
    ctx = make_ctx(server, dry_run=True)
    messages = []
    ctx.echo = messages.append
    assert run_job(AlphasJob(ctx)) is None
    assert server.calls == 1 and "backfill" in messages[0]
    assert not (tmp_path / "brain.db").exists()


def test_sync_lock_blocks_second_holder(tmp_path):
    with sync_lock(tmp_path / ".sync.lock"):
        with pytest.raises(SyncLocked):
            with sync_lock(tmp_path / ".sync.lock"):
                pass
    with sync_lock(tmp_path / ".sync.lock"):  # released after the first holder exits
        pass
