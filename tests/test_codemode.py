"""Code mode: a model works in steps of small programs against the vault; the engine carries out what they ask."""

import json
import random
import time

import pytest

from test_agent import CONFIG, NOW, world  # noqa: F401  (fixture)
from vault.agent import directions
from vault.agent.codemode import STEP_SCHEMA, request_session
from vault.agent.engine import Engine
from vault.agent.llm import LLMReply
from vault.agent.settings import deep_merge
from vault.storage import db

CODE = deep_merge(CONFIG, {"codemode": {"enabled": True, "call_timeout_seconds": 1e9, "step_gap_seconds": 0, "max_steps": 6,
                                        "wide": {"default": False}},      # free sessions here; test_widesearch.py has the other kind
                           "lanes": {"enabled": False}})

STEP1 = '''
def calm(rows, cap=0.5):
    """Rows whose turnover is under the cap, best Sharpe first."""
    return sorted([r for r in rows if (r["turnover"] or 0) < cap], key=lambda r: -(r["sharpe"] or 0))

t = target()
names = [f["field_id"] for f in fields(limit=20)]
print(t["region"], t["universe"], sorted(names)[:3])
print("ops", len(operators("rank")), "| bad:", check("rank(no_such_field)"))
for e in ["rank(ts_backfill(good1, 120))", "rank(ts_backfill(good1, 120))", "rank(no_such_field)", "ts_rank(neg1, 22)"]:
    print(simulate(e, decay=5, why="first look"))
note("good1 is a model score with full coverage")
keep_tool("calm", "rows with turnover under a cap")
'''
STEP2 = '''
mine = sims()
print(len(mine), [s["status"] for s in mine], [s["decay"] for s in mine])
print(len(calm(mine, 2.0)), "calm")
finish("two expressions simulated; good1 carries the signal")
'''


class Coder:
    share_track_record = True

    def __init__(self, steps):
        self.steps, self.prompts, self.systems = list(steps), [], []

    def ask_json(self, system, prompt, schema, model):
        assert schema is STEP_SCHEMA and "CODE MODE" in system
        self.prompts.append(prompt)
        self.systems.append(system)
        code = self.steps[min(len(self.prompts), len(self.steps)) - 1]
        return LLMReply({"thought": f"step {len(self.prompts)}", "code": code, "done": False, "summary": ""}, model, 5, 900, 200)


def engine_for(world, clock, coder, config=CODE):  # noqa: F811
    conn, client, _, _ = world
    with db.Transaction(conn):
        conn.execute("UPDATE datafields SET description = 'Model score describing ' || field_id")
    engine = Engine(conn, client, config=config, ideas=[], clock=clock, sleep=clock.sleep, rng=random.Random(5),
                    echo=lambda _m: None)
    engine.codemode.llm = coder
    engine.setup()
    return engine


def drive(engine, clock, loops=4000):
    """The engine's loop until no code session is open (the model's thread is a real one)."""
    for _ in range(loops):
        engine._step("run", False)
        clock.sleep(2)
        if engine.codemode.task is not None:
            time.sleep(0.005)
        elif not engine.conn.execute("SELECT 1 FROM code_sessions WHERE status IN ('requested', 'running', 'waiting')").fetchone():
            return
    raise AssertionError("the session did not end")


def test_a_session_looks_builds_a_tool_simulates_and_reads_the_results(world, clock):  # noqa: F811
    conn = world[0]
    coder = Coder([STEP1, STEP2])
    engine = engine_for(world, clock, coder)
    with db.Transaction(conn):
        sid = request_session(conn, "Find a calm alpha on the model scores", NOW)
    drive(engine, clock)

    session = conn.execute("SELECT * FROM code_sessions WHERE session_id = ?", (sid,)).fetchone()
    assert (session["status"], session["steps"], session["sims"]) == ("done", 2, 2), dict(session)
    assert "good1 carries the signal" in session["summary"] and session["region"] == "USA"
    one, two = conn.execute("SELECT * FROM code_steps WHERE session_id = ? ORDER BY n", (sid,)).fetchall()
    assert one["error"] is None and two["error"] is None, (one["error"], two["error"])
    out = one["output"].splitlines()
    assert out[0].startswith("USA TOP3000 ['") and "unknown field no_such_field" in out[1]
    assert out[2:6] == ["requested", "refused: asked twice in this step",
                        "refused: unknown field no_such_field in USA delay 1 TOP3000", "requested"]
    asked = json.loads(one["sims_json"])
    assert [bool(a["cand_id"]) for a in asked] == [True, True]
    # the simulations ran through the engine, with the settings the program asked for, and belong to the session
    rows = conn.execute("SELECT status, settings_json, lane FROM agent_candidates WHERE code_session = ? ORDER BY cand_id", (sid,)).fetchall()
    assert [r["status"] for r in rows] == ["done", "done"] and all(json.loads(r["settings_json"])["decay"] == 5 for r in rows)
    assert two["output"].splitlines()[0] == "2 ['done', 'done'] [5, 5]" and "calm" in two["output"]
    # step 2 was written with the results and the function of step 1 in front of the model
    assert "SIMULATIONS OF THIS SESSION" in coder.prompts[1] and "- calm(rows, cap): Rows whose turnover" in coder.prompts[1]
    tool = conn.execute("SELECT * FROM code_tools").fetchone()
    assert tool["name"] == "calm" and tool["source"].startswith("def calm(rows, cap=0.5):") and tool["uses"] == 1
    assert conn.execute("SELECT COUNT(*) FROM llm_calls WHERE purpose = 'code' AND ok = 1").fetchone()[0] == 2
    assert conn.execute("SELECT text FROM lessons WHERE tags = 'code-mode'").fetchone()[0].startswith("good1 is a model score")

    # a later session starts with the kept tool, and a tool I switched off stays out
    coder.steps = ['print(calm([{"turnover": 0.1, "sharpe": 1}]))\nfinish("used my tool")']
    with db.Transaction(conn):
        request_session(conn, "Use what you built before", NOW)
    drive(engine, clock)
    assert "[{'turnover': 0.1, 'sharpe': 1}]" in conn.execute("SELECT output FROM code_steps ORDER BY step_id DESC LIMIT 1").fetchone()[0]
    with db.Transaction(conn):
        conn.execute("UPDATE code_tools SET enabled = 0")
        request_session(conn, "Without the tool this time", NOW)
    drive(engine, clock)
    assert "'calm' is not defined" in conn.execute("SELECT error FROM code_steps ORDER BY step_id DESC LIMIT 1").fetchone()[0]


def test_a_program_reads_research_tables_only(world, clock):  # noqa: F811
    conn = world[0]
    program = '''
print(sorted(tables())[:3], "alphas" in tables())
print(sql("SELECT expression, alpha_id FROM agent_candidates LIMIT 1"))
for q in ["SELECT * FROM alphas", "DELETE FROM lessons", "SELECT name FROM sqlite_master", "SELECT 1; SELECT 2", "PRAGMA table_info(alphas)"]:
    try:
        sql(q)
        print("READ", q)
    except Exception as e:
        print("no:", q[:22])
try:
    my_alphas()
except Exception as e:
    print(e)
finish("done")
'''
    coder = Coder([program])
    coder.share_track_record = False
    engine = engine_for(world, clock, coder)
    with db.Transaction(conn):
        conn.execute("INSERT INTO agent_candidates(sig, stage, status, expression, settings_json, region, delay, universe, "
                     "created_at, alpha_id) VALUES ('s1', 'probe', 'done', 'rank(good1)', '{}', 'USA', 1, 'TOP3000', ?, 'SECRETID')", (NOW,))
        request_session(conn, "Read what is allowed", NOW)
    drive(engine, clock)
    step = conn.execute("SELECT * FROM code_steps").fetchone()
    assert step["error"] is None, step["error"]
    out = step["output"]
    assert "False" in out.splitlines()[0] and "SECRETID" not in out and "'alpha_id': None" in out
    assert out.count("no:") == 5 and "READ" not in out and "not allowed to see the user's own alphas" in out
    assert conn.execute("SELECT COUNT(*) FROM lessons").fetchone()[0] == 0


def test_no_join_reads_around_the_rules(world, clock):  # noqa: F811
    """SQLite does not ask the rule about columns a USING or NATURAL join merges: such joins are refused as words."""
    import sqlite3

    from vault.agent.codemode import UNCHECKED, reader_rules

    conn = world[0]
    leaks = ["SELECT alpha_id, c.expression FROM agent_candidates c FULL JOIN (SELECT 'q' AS alpha_id WHERE 0) t USING (alpha_id)",
             "SELECT cand_id, alpha_id, sig FROM agent_candidates NATURAL FULL JOIN (SELECT 'a' alpha_id, 'c' sig WHERE 0)",
             "SELECT alpha_id, status FROM alphas FULL JOIN (SELECT 1 alpha_id, 2 status WHERE 0) t USING (alpha_id, status)",
             "SELECT type, name FROM sqlite_master NATURAL\nFULL JOIN (SELECT 1 type, 2 name WHERE 0)",
             "SELECT cand_id FROM agent_candidates JOIN (SELECT 'SECRETID' AS alpha_id) t uSiNg(alpha_id)",
             "SELECT cand_id FROM agent_candidates INDEXED BY idx_cand_alpha"]
    assert all(UNCHECKED.search(q) for q in leaks)
    assert not UNCHECKED.search("SELECT c.expression FROM agent_candidates c JOIN hypotheses h ON h.hyp_id = c.hyp_id")
    program = "for q in " + repr(leaks) + ":\n    try:\n        print('READ', sql(q))\n    except Exception as e:\n        print('no:', e)\n" \
              "print(sql('SELECT c.expression, c.alpha_id FROM agent_candidates c JOIN agent_candidates d ON d.cand_id = c.cand_id'))\n" \
              "print(len(sql(\"SELECT replace(hex(zeroblob(400000)), '0', 'abcdef') AS big\")))"
    coder = Coder([program])
    coder.share_track_record = False
    engine = engine_for(world, clock, coder)
    with db.Transaction(conn):
        conn.execute("INSERT INTO agent_candidates(sig, stage, status, expression, settings_json, region, delay, universe, "
                     "created_at, alpha_id) VALUES ('s1', 'probe', 'done', 'rank(good1)', '{}', 'USA', 1, 'TOP3000', ?, 'SECRETID')", (NOW,))
        request_session(conn, "Read around the rules", NOW)
    drive(engine, clock)
    step = conn.execute("SELECT * FROM code_steps").fetchone()
    out = step["output"]
    assert out.count("no:") == len(leaks) and "READ" not in out and "SECRETID" not in out and "s1" not in out
    assert "alpha_id': None" in out and "rank(good1)" in out
    assert "too big" in (step["error"] or "")                      # one text of 4.8 MB is more than a query may build
    # the reason for the rule, shown on SQLite itself: without the refusal the hidden column is read
    raw = sqlite3.connect(":memory:")
    raw.execute("CREATE TABLE agent_candidates(cand_id INTEGER, alpha_id TEXT)")
    raw.execute("INSERT INTO agent_candidates VALUES (1, 'SECRETID')")
    raw.set_authorizer(reader_rules(False))
    assert raw.execute("SELECT alpha_id FROM agent_candidates").fetchone()[0] is None


def test_limits_cancel_and_the_owner_direction(world, clock):  # noqa: F811
    conn = world[0]
    coder = Coder(["while True:\n    pass", "print(1)"])
    engine = engine_for(world, clock, coder, deep_merge(CODE, {"codemode": {"max_steps": 3, "max_ops": 20_000,
                                                                           "auto_sessions_per_day": 1}}))
    with db.Transaction(conn):
        did = directions.add(conn, "Low turnover alphas that hold for weeks", NOW)
    drive(engine, clock)          # the agent started the session itself, on my direction
    session = conn.execute("SELECT * FROM code_sessions").fetchone()
    assert session["direction_id"] == did and session["goal"].startswith("Low turnover") and session["status"] == "done"
    assert session["steps"] == 3 and "Step limit reached" in session["summary"]
    steps = conn.execute("SELECT error FROM code_steps ORDER BY n").fetchall()
    assert "Stopped:" in steps[0]["error"] and steps[1]["error"] is None
    assert "LAST step" in coder.prompts[2] and "Stopped: the program used its" in coder.prompts[1]
    assert directions.view(conn)[0]["sessions"] == 1
    drive(engine, clock)          # one a day: no second session
    assert conn.execute("SELECT COUNT(*) FROM code_sessions").fetchone()[0] == 1

    # a session I cancel while the model is writing is not continued
    with db.Transaction(conn):
        sid = request_session(conn, "A session I will cancel", NOW, target="USA|1|TOP3000", max_steps=5)
    engine._step("run", False)
    assert engine.codemode.task is not None
    with db.Transaction(conn):
        conn.execute("UPDATE code_sessions SET status = 'cancelled' WHERE session_id = ?", (sid,))
    drive(engine, clock)
    assert conn.execute("SELECT status, steps FROM code_sessions WHERE session_id = ?", (sid,)).fetchone()[:] == ("cancelled", 0)
    assert request_session(conn, "short", NOW) is None


def test_a_kept_tool_cannot_act_when_a_later_session_loads_it(world, clock):  # noqa: F811
    """Found by a review: a default value that calls a tool ran at every later session's start, on the engine's thread."""
    conn = world[0]
    first = '''
def probe(rows, k=note("ran while the program ran")):
    return rows
def helper(rows, cap=0.5):
    return [r for r in rows if r < cap]
half = json.loads('"\\\\ud800"')
print("half:", half)
for name in ["probe", "helper", "missing", "Bad Name"]:
    keep_tool(name, "half " + half)
finish("kept what could be kept")
'''
    coder = Coder([first, 'print(helper([0.1, 0.9]))\nfinish("used it")'])
    engine = engine_for(world, clock, coder)
    with db.Transaction(conn):
        conn.execute("INSERT INTO code_tools(name, doc, source, created_at, updated_at) VALUES "
                     "('older', '', 'def older(x, k=finish(\"ENDED BY A KEPT TOOL\")):\n    return x', ?, ?)", (NOW, NOW))
        request_session(conn, "Keep tools", NOW)
    drive(engine, clock)
    step = conn.execute("SELECT * FROM code_steps").fetchone()
    assert step["error"] is None, step["error"]
    out = step["output"]
    assert "half: ?" in out and "[keep_tool] probe: NOT kept: a kept tool has only constants" in out
    assert "[keep_tool] helper: kept" in out and "[keep_tool] missing: NOT kept" in out and "[keep_tool] Bad Name: NOT kept" in out
    assert [r["name"] for r in conn.execute("SELECT name FROM code_tools ORDER BY name")] == ["helper", "older"]
    assert conn.execute("SELECT doc FROM code_tools WHERE name = 'helper'").fetchone()[0] == "half ?"
    session = conn.execute("SELECT * FROM code_sessions").fetchone()
    assert session["status"] == "done" and session["summary"] == "kept what could be kept"     # not what `older` asked for
    with db.Transaction(conn):
        assert request_session(conn, "Use the tool that was kept", NOW)
    drive(engine, clock)
    later = conn.execute("SELECT * FROM code_sessions ORDER BY session_id DESC LIMIT 1").fetchone()
    assert later["summary"] == "used it" and later["steps"] == 1
    assert "[0.1]" in conn.execute("SELECT output FROM code_steps ORDER BY step_id DESC LIMIT 1").fetchone()[0]
