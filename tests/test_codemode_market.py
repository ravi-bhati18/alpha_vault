"""Code mode, the faults seen in real sessions: a goal that names a market ran in another one, an `import` line
ended a whole step, a refusal only showed when the queue was fed, and reviews repeated themselves."""

import sqlite3

import pytest

from test_agent import CONFIG, NOW, _stamp, world  # noqa: F401  (fixture)
from test_codemode import Coder, engine_for
from test_widesearch import drive
from vault.agent import directions
from vault.agent.codemode import request_session
from vault.agent.research import tidy_expression
from vault.agent.sandbox import Sandbox
from vault.agent.settings import deep_merge
from vault.storage import db

WIDE = deep_merge(CONFIG, {
    "codemode": {"enabled": True, "call_timeout_seconds": 1e9, "step_gap_seconds": 0,
                 "wide": {"max_datasets": 2, "min_fields": 20, "max_expressions": 60, "max_per_field": 2, "plan_steps": 1,
                          "review_steps": 3, "review_every": 1000, "reorder_every": 10, "queue_ahead": 8, "feed_chunk": 4,
                          "feed_gap_seconds": 0}},
    "lanes": {"enabled": False}})

OPTIONS = [("region", "", "USA"), ("region", "", "EUR"), ("region", "", "ASI"), ("region", "", "CHN"), ("region", "", "GLB"),
           ("universe", "USA", "TOP3000"), ("universe", "USA", "TOP500"), ("universe", "USA", "TOPSP500"),
           ("universe", "EUR", "TOP2500"), ("universe", "EUR", "TOP800"), ("universe", "ASI", "MINVOL1M"),
           ("universe", "CHN", "TOP2000U"), ("universe", "GLB", "TOP3000"),
           ("delay", "USA", "1"), ("delay", "USA", "0"), ("delay", "EUR", "1"), ("delay", "EUR", "0"), ("delay", "ASI", "1"),
           ("delay", "CHN", "1"), ("delay", "CHN", "0"), ("delay", "GLB", "1")]


def options(conn):
    conn.execute("CREATE TABLE IF NOT EXISTS settings_options(option, instrument_type, region, value)")
    conn.executemany("INSERT INTO settings_options(option, instrument_type, region, value) VALUES (?, 'EQUITY', ?, ?)", OPTIONS)
    return conn


@pytest.mark.parametrize("text, market", [
    ("create alpha in the EUR region in top 800 universe such that it have turnover under 25% and have higher sharpe",
     ("EUR", None, "TOP800")),
    ("I want to build good alpha in the ASi region", ("ASI", None, None)),
    ("low turnover ideas for Europe on TOP2500, delay 0", ("EUR", 0, "TOP2500")),
    ("China competition alphas, D0, top2000u", ("CHN", 0, "TOP2000U")),
    ("USA topsp 500, delay-1", ("USA", 1, "TOPSP500")),
    ("US fundamentals held for weeks", ("USA", None, None)),
    ("ASI delay 0 analyst data", ("ASI", None, None)),                 # this account has no delay 0 there: not taken
    ("help us find a global macro signal priced in eur", None),        # ordinary words are not a region
    ("slow fundamentals, low turnover", None),
])
def test_the_market_a_direction_names(text, market):
    found = directions.market_in(options(sqlite3.connect(":memory:")), text)
    assert (found and (found["region"], found["delay"], found["universe"])) == market


def test_an_import_of_what_is_already_there_is_harmless():
    box = Sandbox({})
    r = box.run("import math\nimport json, statistics as st\nfrom collections import Counter, defaultdict\n"
                "from math import sqrt as root, floor\nfrom typing import Any\nimport collections\n"
                "c = collections.Counter('aab')\nd = defaultdict(int)\nd['x'] += 2\n"
                "[root(16), st.mean([1, 3]), floor(2.7), c['a'], d['x'], json.loads('[1]')[0], math.sqrt(9)]")
    assert r.error is None and r.value == [4.0, 2, 2, 2, 2, 1, 3.0]
    for code, says in (("import os", "no import of os"), ("from subprocess import run", "no import of subprocess"),
                       ("import math as print", "choose another name"), ("from math import system", "math has no system"),
                       ("from . import x", "no import")):
        assert says in Sandbox({}).run(code).error, code
    assert "not defined" in Sandbox({}).run("import math\nos").error


def test_scientific_notation_is_written_as_the_decimal():
    assert tidy_expression("rank(x)  + 1e-4") == "rank(x) + 0.0001"
    assert tidy_expression("ts_mean(x, 20) / (ts_std_dev(x, 20) + 1E-6) * 2.5e3") == "ts_mean(x, 20) / (ts_std_dev(x, 20) + 0.000001) * 2500"
    assert tidy_expression("rank(mdl1e5_x) + fnd2e3") == "rank(mdl1e5_x) + fnd2e3"      # a field name is not a number


def europe(conn, fields=24):
    """A second market outside the agent's focus (USA TOP3000): EUR TOP800 with one dataset."""
    with db.Transaction(conn):
        for option, region, value in (("region", "", "EUR"), ("universe", "EUR", "TOP800"), ("universe", "EUR", "TOP2500"),
                                      ("delay", "EUR", "1"), ("neutralization", "EUR", "MARKET"),
                                      ("neutralization", "EUR", "SUBINDUSTRY")):
            db.upsert(conn, "settings_options", _stamp({"option": option, "instrument_type": "EQUITY", "region": region,
                                                        "value": value, "kind": "choice", "raw_json": "{}"}, NOW),
                      ("option", "instrument_type", "region", "value"))
        db.upsert(conn, "datasets", _stamp({"dataset_id": "eu1", "instrument_type": "EQUITY", "region": "EUR", "delay": 1,
                                            "universe": "TOP800", "field_count": fields, "category_id": "model",
                                            "name": "Scores of Europe", "value_score": 3, "pyramid_multiplier": 1.2,
                                            "raw_json": "{}"}, NOW),
                  ("dataset_id", "instrument_type", "region", "delay", "universe"))
        for n in range(1, fields + 1):
            db.upsert(conn, "datafields", _stamp({"field_id": f"e{n:02d}", "instrument_type": "EQUITY", "region": "EUR",
                                                  "delay": 1, "universe": "TOP800", "dataset_id": "eu1", "type": "MATRIX",
                                                  "coverage": 0.9, "category_id": "model"}, NOW),
                      ("field_id", "instrument_type", "region", "delay", "universe"))


PLAN = '''
import math
from collections import Counter
print(target()["region"], target()["universe"], len(fields(dataset="eu1", limit=500)))
print(pick_dataset("eu1", "the scores of Europe"))
print(plan("rank(e01) + 1e-4", family="level"))
print(plan("ts_rank(e02, 0.5)", family="broken"))
for f in fields(dataset="eu1", limit=500):
    plan(f"rank(ts_backfill({f['field_id']}, 120))", belief=3, family="level")
print(launch())
'''
REVIEW = '''
print(len(sims()), len(sims(limit=5, best_first=True)), plan_status()["simulated"])
'''


def test_a_goal_that_names_a_market_runs_there_and_a_review_with_nothing_new_ends_the_search(world, clock):  # noqa: F811
    conn = world[0]
    europe(conn)
    coder = Coder([PLAN, REVIEW])
    engine = engine_for(world, clock, coder, WIDE)
    assert [t.key for t in engine.targets] == ["USA|1|TOP3000"]            # the focus is elsewhere
    with db.Transaction(conn):
        sid = request_session(conn, "create alpha in the EUR region in top 800 universe with low turnover", NOW, wide=True)
    session = lambda: conn.execute("SELECT * FROM code_sessions WHERE session_id = ?", (sid,)).fetchone()  # noqa: E731
    assert (session()["region"], session()["delay"], session()["universe"]) == ("EUR", None, "TOP800")

    drive(engine, clock, lambda: session()["status"] not in ("requested", "running", "waiting"))
    steps = conn.execute("SELECT n, output, error FROM code_steps WHERE session_id = ? ORDER BY n", (sid,)).fetchall()
    assert steps[0]["error"] is None, steps[0]["error"]
    lines = steps[0]["output"].splitlines()
    assert lines[0] == "EUR TOP800 24"
    assert lines[2] == "planned"                                           # 1e-4 became 0.0001
    assert lines[3] == "refused: ts_rank: 0.5 given by position is read as a lookback; give it by name"   # told at once
    assert conn.execute("SELECT expression FROM code_plan WHERE session_id = ? AND family = 'level' ORDER BY plan_id LIMIT 1",
                        (sid,)).fetchone()[0] == "rank(e01) + 0.0001"
    # every simulation of the session ran in the market the goal named, none was refused at the queue
    assert conn.execute("SELECT DISTINCT region, delay, universe FROM agent_candidates WHERE code_session = ?",
                        (sid,)).fetchall()[0][:] == ("EUR", 1, "TOP800")
    assert conn.execute("SELECT COUNT(*) FROM code_plan WHERE session_id = ? AND status = 'refused'", (sid,)).fetchone()[0] == 0
    done = conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE code_session = ? AND status = 'done'", (sid,)).fetchone()[0]
    assert done == 25
    # the review saw all of them, planned nothing new, and the search ended there: no step was spent on a repeat
    assert steps[1]["output"].splitlines()[0] == "25 5 25"
    assert "nothing new was planned" in steps[1]["output"]
    assert (session()["status"], session()["steps"]) == ("done", 2)
    assert len(coder.prompts) == 2


def test_a_named_market_without_data_fails_with_the_reason_and_never_runs_elsewhere(world, clock):  # noqa: F811
    conn = world[0]
    europe(conn)
    engine = engine_for(world, clock, Coder([PLAN]), WIDE)
    with db.Transaction(conn):
        sid = request_session(conn, "calm alphas in the EUR region on TOP2500", NOW, wide=True)
    drive(engine, clock, lambda: conn.execute("SELECT status FROM code_sessions WHERE session_id = ?", (sid,)).fetchone()[0] == "failed")
    row = conn.execute("SELECT error, steps FROM code_sessions WHERE session_id = ?", (sid,)).fetchone()
    assert row["steps"] == 0 and "no data fields of EUR TOP2500 are in the vault" in row["error"]
    assert conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE code_session = ?", (sid,)).fetchone()[0] == 0


def test_a_last_planning_step_that_broke_gets_one_more(world, clock):  # noqa: F811
    conn = world[0]
    europe(conn)
    coder = Coder(["import os\nprint(1)", PLAN, REVIEW])
    engine = engine_for(world, clock, coder, WIDE)
    with db.Transaction(conn):
        sid = request_session(conn, "scores of Europe", NOW, target="EUR|1|TOP800", wide=True)
    session = lambda: conn.execute("SELECT * FROM code_sessions WHERE session_id = ?", (sid,)).fetchone()  # noqa: E731
    drive(engine, clock, lambda: session()["status"] not in ("requested", "running", "waiting"))
    steps = conn.execute("SELECT output, error FROM code_steps WHERE session_id = ? ORDER BY n", (sid,)).fetchall()
    assert "no import of os" in steps[0]["error"] and "one more planning step" in steps[0]["output"]
    assert session()["status"] == "done" and session()["phase"] == "run"
    assert conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE code_session = ? AND status = 'done'", (sid,)).fetchone()[0] == 25
