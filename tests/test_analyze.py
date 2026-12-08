from vault.analysis.analyze import analyze
from vault.jobs.sync import _stamp, store_alphas
from vault.storage import db

NOW = "2026-11-04T00:00:00+00:00"


def setup_db(tmp_path):
    conn = db.connect(tmp_path / "t.db")
    with db.Transaction(conn):
        for name in ("rank", "ts_mean", "group_neutralize"):
            db.upsert(conn, "operators", _stamp({"name": name, "raw_json": "{}"}, NOW), ("name",))
        for fid, ds in (("close", "pv1"), ("volume", "pv1"), ("eps", "fund1"), ("subindustry", "univ1")):
            db.upsert(conn, "datafields", _stamp({"field_id": fid, "instrument_type": "EQUITY", "region": "USA",
                                                  "delay": 1, "universe": "TOP3000", "dataset_id": ds, "type": "MATRIX"},
                                                 NOW), ("field_id", "instrument_type", "region", "delay", "universe"))
        db.upsert(conn, "datafields", _stamp({"field_id": "unused_one", "instrument_type": "EQUITY", "region": "USA",
                                              "delay": 1, "universe": "TOP3000", "dataset_id": "fund1", "coverage": 0.9},
                                             NOW), ("field_id", "instrument_type", "region", "delay", "universe"))
        alphas = [
            {"id": "A1", "type": "REGULAR", "status": "ACTIVE", "dateSubmitted": "2026-01-01T00:00:00-05:00",
             "settings": {"region": "USA", "delay": 1}, "regular": {"code": "rank(ts_mean(close, 20))"},
             "is": {"sharpe": 2.0}},
            {"id": "A2", "type": "REGULAR", "status": "UNSUBMITTED", "settings": {"region": "USA", "delay": 1},
             "regular": {"code": "x = eps / volume; group_neutralize(mystery_op(x), subindustry)"},
             "is": {"sharpe": 1.0}},
            {"id": "S1", "type": "SUPER", "status": "ACTIVE", "settings": {"region": "USA", "delay": 1},
             "combo": {"code": "stats = generate_stats(alpha); 1"}, "selection": {"code": "self_correlation <= 0.6"},
             "is": {"sharpe": 3.0}},
        ]
        store_alphas(conn, alphas, "test", NOW)
    return conn


def test_analyze_links_fields_operators_params(tmp_path):
    conn = setup_db(tmp_path)
    r = analyze(conn)
    assert (r.alphas, r.with_errors) == (3, 0)
    assert (r.field_refs, r.matched_refs) == (4, 4)          # A1: close; A2: eps, volume, subindustry
    assert ("mystery_op", 1) in r.unknown_operators

    fields = dict(conn.execute("SELECT field_id, dataset_id FROM alpha_datafields WHERE alpha_id='A2'").fetchall())
    assert fields == {"eps": "fund1", "volume": "pv1", "subindustry": "univ1"}
    assert conn.execute("SELECT value FROM alpha_params WHERE alpha_id='A1' AND operator='ts_mean'").fetchone()[0] == "20"
    sel = conn.execute("SELECT field_id FROM alpha_datafields WHERE alpha_id='S1' AND part='selection'").fetchall()
    assert [r[0] for r in sel] == ["self_correlation"]


def test_usage_views(tmp_path):
    conn = setup_db(tmp_path)
    analyze(conn)
    close = conn.execute("SELECT alphas, submitted, avg_is_sharpe FROM v_field_usage WHERE field_id='close'").fetchone()
    assert tuple(close) == (1, 1, 2.0)
    pv1 = conn.execute("SELECT alphas, fields_used FROM v_dataset_usage WHERE dataset_id='pv1'").fetchone()
    assert tuple(pv1) == (2, 2)
    unused = [r[0] for r in conn.execute("SELECT field_id FROM v_unused_fields")]
    assert unused == ["unused_one"]
    ops = {r["operator"]: r["known"] for r in conn.execute("SELECT * FROM v_operator_usage")}
    assert ops["rank"] == 1 and ops["mystery_op"] == 0 and ops["/"] == 0


def test_analyze_only_new_adds_without_rebuilding(tmp_path):
    conn = setup_db(tmp_path)
    analyze(conn)
    stamp = conn.execute("SELECT parsed_at FROM alpha_analysis WHERE alpha_id='A1'").fetchone()[0]
    with db.Transaction(conn):
        store_alphas(conn, [{"id": "A3", "type": "REGULAR", "status": "UNSUBMITTED",
                             "settings": {"region": "USA", "delay": 1}, "regular": {"code": "rank(eps)"},
                             "is": {"sharpe": 0.5}}], "test", NOW)
    r = analyze(conn, only_new=True)
    assert r.alphas == 1
    assert conn.execute("SELECT dataset_id FROM alpha_datafields WHERE alpha_id='A3'").fetchone()[0] == "fund1"
    assert conn.execute("SELECT parsed_at FROM alpha_analysis WHERE alpha_id='A1'").fetchone()[0] == stamp
    assert conn.execute("SELECT COUNT(*) FROM alpha_analysis").fetchone()[0] == 4


def test_analyze_is_rerunnable(tmp_path):
    conn = setup_db(tmp_path)
    analyze(conn)
    first = conn.execute("SELECT COUNT(*) FROM alpha_datafields").fetchone()[0]
    analyze(conn)
    assert conn.execute("SELECT COUNT(*) FROM alpha_datafields").fetchone()[0] == first
