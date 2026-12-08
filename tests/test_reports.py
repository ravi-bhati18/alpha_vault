from dataclasses import replace

from conftest import LOGIN_OK, test_settings
from fake_brain import TZ, FakeAlphaServer, make_alphas
from vault.jobs.base import JobContext, run_job
from vault.jobs.sync import SubmittedJob
from vault.reports import format_section, report_sections, verify_checks
from vault.storage import db
from vault.storage.raw import RawArchive
from datetime import datetime

START = datetime(2024, 4, 9, tzinfo=TZ)


def loaded(make_client, tmp_path, alphas):
    server = FakeAlphaServer(alphas, offset_cap=3, page_max=2)
    routes = {("GET", "/users/self/alphas"): server,
              ("GET", "/users/U1/activities/diversity"): (200, {"count": 0, "alphas": []}, {})}
    client, _ = make_client([LOGIN_OK], routes=routes)
    settings = replace(test_settings(root=tmp_path), alphas={"page_size": 2, "window_cap": 3,
                                                             "history_start": "2024-04-01", "min_sharpe": 1.0})
    conn = db.connect(tmp_path / "brain.db")
    run_job(SubmittedJob(JobContext(client=client, archive=RawArchive(tmp_path / "raw"), settings=settings,
                                    conn=conn, echo=lambda _m: None)))
    return conn, client, server, settings


def test_report_sections_render(make_client, tmp_path):
    conn, *_ = loaded(make_client, tmp_path, make_alphas(6, START, 3600))
    sections = {s.title: s for s in report_sections(conn)}
    assert sections["Alphas by status and type"].rows == [("ACTIVE", "REGULAR", 6)]
    assert sections["IS sharpe distribution"].rows == [("1.0 to 1.5", 6, 0)]
    text = format_section(sections["Datasets and data fields by region / delay"])
    assert "(no data yet)" in text


def test_verify_flags_mismatch(make_client, tmp_path):
    alphas = make_alphas(6, START, 3600)
    conn, client, server, settings = loaded(make_client, tmp_path, alphas)
    alphas.extend(make_alphas(2, START, 60, prefix="LATE"))  # platform now has 2 more ACTIVE
    checks = {c.name: c for c in verify_checks(conn, client, settings.alphas)}
    assert checks["alphas status=ACTIVE"].status == "MISMATCH"
    assert (checks["alphas status=ACTIVE"].local, checks["alphas status=ACTIVE"].remote) == (6, 8)
    assert checks["alphas status=DECOMMISSIONED"].status == "OK"
