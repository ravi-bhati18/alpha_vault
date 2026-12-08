import pytest

from vault import parsers
from vault.storage import db


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "t.db")
    yield c
    c.close()


def test_migrations_apply_once(tmp_path):
    c = db.connect(tmp_path / "t.db")
    assert db.migrate(c) == []
    tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"alphas", "alpha_stats", "alpha_checks", "datasets", "datafields", "sync_state"} <= tables
    assert c.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    c.close()


def test_upsert_keeps_first_seen(conn):
    row = {"name": "rank", "category": "A", "raw_json": "{}", "first_seen_at": "t1", "last_synced_at": "t1"}
    db.upsert(conn, "operators", row, ("name",))
    db.upsert(conn, "operators", {**row, "category": "B", "first_seen_at": "t2", "last_synced_at": "t2"}, ("name",))
    r = conn.execute("SELECT category, first_seen_at, last_synced_at FROM operators").fetchone()
    assert tuple(r) == ("B", "t1", "t2")


def test_transaction_rolls_back(conn):
    with pytest.raises(RuntimeError):
        with db.Transaction(conn):
            db.upsert(conn, "operators", {"name": "x", "raw_json": "{}", "first_seen_at": "t", "last_synced_at": "t"},
                      ("name",))
            raise RuntimeError
    assert conn.execute("SELECT COUNT(*) FROM operators").fetchone()[0] == 0


def test_settings_options_flatten_all_nesting_forms():
    body = {"actions": {"POST": {"settings": {"children": {
        "instrumentType": {"type": "choice", "label": "Instrument type", "choices": [{"value": "EQUITY", "label": "Equity"}]},
        "region": {"type": "choice", "choices": {"instrumentType": {"EQUITY": [{"value": "USA", "label": "USA"}]}}},
        "delay": {"type": "choice", "choices": {"instrumentType": {"EQUITY": {"region": {
            "USA": [{"value": 1, "label": "1"}, {"value": 0, "label": "0"}]}}}}},
        "decay": {"type": "integer", "label": "Decay", "minValue": 0, "maxValue": 512},
        "simulationMode": {"type": "choice", "default": "FULL", "choices": [{"value": "FULL", "label": "FULL"}]},
    }}}}}
    rows = {(r["option"], r["instrument_type"], r["region"], r["value"]): r for r in parsers.settings_option_rows(body)}
    assert ("instrumentType", "", "", "EQUITY") in rows
    assert ("region", "EQUITY", "", "USA") in rows
    assert ("delay", "EQUITY", "USA", "0") in rows and ("delay", "EQUITY", "USA", "1") in rows
    decay = rows[("decay", "", "", "")]
    assert (decay["kind"], decay["min_value"], decay["max_value"]) == ("integer", "0", "512")
    assert rows[("simulationMode", "", "", "FULL")]["default_value"] == "FULL"


ALPHA = {
    "id": "zq3", "type": "REGULAR", "status": "ACTIVE", "hidden": False, "favorite": True,
    "dateCreated": "2026-11-03T00:17:28-05:00", "dateSubmitted": None, "tags": ["ace_tag"],
    "settings": {"instrumentType": "EQUITY", "region": "GLB", "universe": "TOPDIV3000", "delay": 1, "decay": 4,
                 "neutralization": "STATISTICAL", "truncation": 0.08, "visualization": False, "maxPosition": "OFF"},
    "regular": {"code": "rank(close)", "description": "desc", "operatorCount": 1},
    "is": {"sharpe": 1.59, "fitness": 0.75, "turnover": 0.14, "selfCorrelation": 0.4,
           "glbAmer": {"sharpe": 1.28, "pnl": 10},
           "checks": [{"name": "LOW_SHARPE", "result": "PASS", "limit": 1.58, "value": 1.59},
                      {"name": "LOW_SHARPE", "result": "FAIL"}, {"result": "PENDING"}]},
    "test": {"sharpe": 1.18, "fitness": 0.52},
    "os": {"startDate": "2024-01-01", "osISSharpeRatio": None, "checks": [{"name": "PROD_CORRELATION", "result": "PENDING"}]},
}


def test_alpha_row():
    row = parsers.alpha_row(ALPHA, "submitted/2026-11-03/run00001_page_00001.json.gz#0")
    assert row["date_created"] == "2026-11-03T05:17:28+00:00"
    assert (row["region"], row["universe"], row["max_position"], row["visualization"]) == ("GLB", "TOPDIV3000", "OFF", 0)
    assert (row["regular_code"], row["description"], row["operator_count"]) == ("rank(close)", "desc", 1)
    assert (row["is_sharpe"], row["is_self_correlation"], row["test_sharpe"]) == (1.59, 0.4, 1.18)
    assert row["tags_json"] == '["ace_tag"]' and row["favorite"] == 1


def test_alpha_stats_and_checks():
    stats = {(r["period"], r["subset"]): r for r in parsers.alpha_stat_rows(ALPHA)}
    assert stats[("IS", "all")]["sharpe"] == 1.59
    assert stats[("IS", "glbAmer")]["sharpe"] == 1.28
    assert ("TEST", "all") in stats and ("TRAIN", "all") not in stats
    checks = [(r["phase"], r["name"]) for r in parsers.alpha_check_rows(ALPHA)]
    assert checks == [("IS", "LOW_SHARPE"), ("IS", "LOW_SHARPE_1"), ("IS", "UNNAMED_2"), ("OS", "PROD_CORRELATION")]


def test_diversity_rows():
    body = {"count": 3, "alphas": [{"region": "AMR", "delay": 0, "alphaCount": 3,
                                    "dataDiversity": {"check": "PASS", "limit": 0.3},
                                    "dataCategory": {"id": "analyst", "name": "Analyst"}}]}
    body["alphas"].append({"region": "AMR", "delay": None, "dataCategory": {"name": None, "id": None}, "alphaCount": 34})
    row, subtotal = parsers.diversity_rows(body, "2026-11-03")
    assert (row["data_category_id"], row["diversity_check"], row["diversity_limit"]) == ("analyst", "PASS", 0.3)
    assert (subtotal["delay"], subtotal["data_category_id"], subtotal["alpha_count"]) == (-1, "", 34)


def test_to_utc_passthrough():
    assert parsers.to_utc("2023-07-01") == "2023-07-01"
    assert parsers.to_utc(None) is None


def test_a_long_transaction_lets_another_writer_in(tmp_path):
    """The agent computes for long while it queues candidates. breathe() commits what is written and gives a waiting
    writer (a Save on the dashboard) its turn; without it that writer waits for the whole transaction."""
    import sqlite3
    import threading
    import time

    path = tmp_path / "lock.db"
    conn = db.connect(path)
    conn.execute("CREATE TABLE t(x INTEGER)")
    done: list[int] = []

    def dashboard() -> None:
        other = sqlite3.connect(str(path), timeout=10, isolation_level=None)
        other.execute("INSERT INTO t VALUES (2)")
        other.close()
        done.append(1)

    txn = db.Transaction(conn)
    with txn:
        conn.execute("INSERT INTO t VALUES (1)")
        thread = threading.Thread(target=dashboard)
        thread.start()
        time.sleep(0.4)
        assert not done                              # it waits: one writer at a time
        txn.breathe(after=10)                        # the lock is young: nothing happens
        assert not done
        txn.breathe(after=0.0, pause=0.5)
        thread.join(5)
        assert done                                  # the other writer got in during the pause
        conn.execute("INSERT INTO t VALUES (3)")     # and the transaction goes on
    assert [r[0] for r in conn.execute("SELECT x FROM t ORDER BY x")] == [1, 2, 3]
    conn.close()
