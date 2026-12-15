"""Wide search: a code-mode session that picks datasets, takes many fields, plans many expressions, and lets the
engine order the plan (belief and diversity first) and feed the simulation queue from it."""

import json
import time

from test_agent import CONFIG, NOW, _stamp, world  # noqa: F401  (fixture)
from test_codemode import Coder, engine_for
from vault.agent import widesearch
from vault.agent.codemode import request_session
from vault.agent.settings import deep_merge
from vault.storage import db

WIDE = deep_merge(CONFIG, {
    "codemode": {"enabled": True, "call_timeout_seconds": 1e9, "step_gap_seconds": 0,
                 "wide": {"max_datasets": 2, "min_fields": 20, "max_expressions": 60, "max_per_field": 2, "plan_steps": 3,
                          "review_steps": 2, "review_every": 15, "reorder_every": 10, "queue_ahead": 8, "feed_chunk": 4,
                          "feed_gap_seconds": 0}},
    "lanes": {"enabled": False}})

PLAN = '''
print(len(datasets()), dataset_info("ds2")["fields"], dataset_info("nope")["error"])
print(launch())
print(pick_dataset("ds2", "wide model scores"))
print(pick_dataset("ds1", "the known scores"))
print(pick_dataset("ds3", "one too many"))
print(simulate("rank(good1)"))
print(plan("rank(ts_backfill(w01, 120))", belief=2, family="level", why="scan"))
print(launch())
said = Counter()
for f in fields(dataset="ds2", limit=500):
    said[plan(f"rank(ts_backfill({f['field_id']}, 120))", belief=2, family="level", why="scan")] += 1
for name in ["good1", "neg1"]:
    said[plan(f"ts_zscore(ts_backfill({name}, 120), 60)", belief=5, family="zscore", why="known scores")] += 1
print(sorted(said.items()))
print(plan("rank(v1)"))
print(plan("ts_rank(w01, 20)", belief=9, family="rank in time"), "|", plan("ts_rank(w01, 40)"))
print(plan("rank(no_such_field)"))
status = plan_status()
print(status["expressions"], status["fields"], [p["dataset_id"] for p in status["picked"]])
print(launch())
'''
REVIEW = '''
status = plan_status()
by = {f["family"]: f for f in status["families"]}
print(status["phase"], status["simulated"] >= 15, by["zscore"]["signals"], by["level"]["signals"] > 0)
print(drop(family="rank in time"), "|", drop())
print(plan("ts_delta(ts_backfill(w02, 120), 5)", belief=5, family="refine"))
note("the level of the w scores carries the signal")
'''
LAST = '''
print(plan("rank(w03)"))
finish("levels of the w scores work; z-scores of the known scores do not")
'''


def more_data(conn, fields=40):
    """Two more datasets: ds2 with many fields (the first ten carry a signal), ds3 that is never picked."""
    with db.Transaction(conn):
        for dataset_id, count in (("ds2", fields), ("ds3", 3)):
            db.upsert(conn, "datasets", _stamp({"dataset_id": dataset_id, "instrument_type": "EQUITY", "region": "USA", "delay": 1,
                                                "universe": "TOP3000", "field_count": count, "category_id": "model",
                                                "name": f"Scores {dataset_id}", "value_score": 3, "pyramid_multiplier": 1.2,
                                                "raw_json": "{}"}, NOW),
                      ("dataset_id", "instrument_type", "region", "delay", "universe"))
            for n in range(1, count + 1):
                field_id = f"w{n:02d}" if dataset_id == "ds2" else f"v{n}"
                db.upsert(conn, "datafields", _stamp({"field_id": field_id, "instrument_type": "EQUITY", "region": "USA",
                                                      "delay": 1, "universe": "TOP3000", "dataset_id": dataset_id,
                                                      "type": "MATRIX", "coverage": 0.9, "category_id": "model"}, NOW),
                          ("field_id", "instrument_type", "region", "delay", "universe"))


def signal_in_the_first_ten(expr, settings):
    if expr.startswith("rank(ts_backfill(w0") or expr.startswith("rank(ts_backfill(w10"):
        return {"sharpe": 1.3, "fitness": 0.8}
    return {"sharpe": 0.1, "fitness": 0.02}


def drive(engine, clock, until, loops=6000, watch=None):
    for _ in range(loops):
        engine._step("run", False)
        clock.sleep(2)
        if watch:
            watch()
        if engine.codemode.task is not None:
            time.sleep(0.005)
        elif until():
            return
    raise AssertionError("the session did not get there")


def test_a_wide_search_picks_plans_orders_and_feeds_the_queue(world, clock):  # noqa: F811
    conn, server = world[0], world[2]
    more_data(conn)
    server.stats_fn = signal_in_the_first_ten
    coder = Coder([PLAN, REVIEW, LAST])
    engine = engine_for(world, clock, coder, WIDE)
    with db.Transaction(conn):
        sid = request_session(conn, "Find calm alphas on the model scores", NOW, wide=True, max_steps=3)
    session = lambda: conn.execute("SELECT * FROM code_sessions WHERE session_id = ?", (sid,)).fetchone()  # noqa: E731

    # -- step 1: the model picks datasets and plans; the engine keeps the limits ----------------------
    drive(engine, clock, lambda: session()["phase"] == "run")
    out = conn.execute("SELECT output, error FROM code_steps WHERE session_id = ? AND n = 1", (sid,)).fetchone()
    assert out["error"] is None, out["error"]
    lines = out["output"].splitlines()
    assert lines[0] == "3 40 no dataset nope in USA delay 1 TOP3000"
    assert lines[1] == "refused: nothing is planned"
    assert lines[2] == "picked (1 of 2): Scores ds2, 40 fields" and lines[3].startswith("picked (2 of 2)")
    assert lines[4] == "refused: 2 datasets are picked, that is the limit"
    assert lines[5].startswith("refused: a wide search plans its simulations")
    assert lines[6] == "planned"
    assert lines[7].startswith("refused: the plan uses 1 data fields, a wide search wants 20 or more")
    assert lines[8] == "[('planned', 41), ('refused: planned already', 1)]"       # w01's level was planned before the loop
    assert lines[9] == "refused: v1 is in dataset ds3, which is not picked"
    assert lines[10] == "planned | refused: w01 is in 2 planned expressions already: take other fields"
    assert lines[11].startswith("refused: unknown field no_such_field")
    assert lines[12] == "43 42 ['ds2', 'ds1']"
    assert lines[13] == "the plan of 43 expressions on 42 fields of 2 datasets goes to the queue after this step"
    assert lines[14] == "[plan] 43 expressions on 42 data fields of 2 picked datasets (43 added in this step)"
    assert "WIDE SEARCH" in coder.systems[0] and "PHASE: PLANNING, step 1 of 2" in coder.prompts[0]
    assert [p["dataset_id"] for p in json.loads(session()["picks_json"])] == ["ds2", "ds1"]

    # -- the order of the plan: belief first, and every field before one comes twice -------------------
    drive(engine, clock, lambda: conn.execute("SELECT 1 FROM code_plan WHERE session_id = ? AND cand_id IS NOT NULL", (sid,)).fetchone())
    plan = conn.execute("SELECT p.*, c.priority FROM code_plan p LEFT JOIN agent_candidates c ON c.cand_id = p.cand_id "
                        "WHERE p.session_id = ? ORDER BY p.plan_id", (sid,)).fetchall()
    first = sorted((p for p in plan if p["cand_id"]), key=lambda p: -p["priority"])
    assert [p["belief"] for p in first[:3]] == [5.0, 5.0, 5.0]                     # a belief of 9 counts as 5
    assert [p["family"] for p in first[:3]] == ["zscore", "rank in time", "zscore"]    # a second family before a family's second
    assert len(first) > 3 and len({p["fields"] for p in first}) == len(first)      # no field twice while others wait
    assert all(82 <= p["priority"] < 83 for p in first)

    # -- the queue is fed a few at a time; the model is asked again when results are in ----------------
    most = [0]

    def watch():
        n = conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE code_session = ? AND status IN ('queued', 'running')", (sid,)).fetchone()[0]
        most[0] = max(most[0], n)

    drive(engine, clock, lambda: session()["steps"] == 2, watch=watch)
    assert 0 < most[0] <= 8
    two = conn.execute("SELECT output, error FROM code_steps WHERE session_id = ? AND n = 2", (sid,)).fetchone()
    assert two["error"] is None, two["error"]
    lines = two["output"].splitlines()
    assert lines[0] == "run True 0 True"
    assert lines[1] in ("dropped 1 planned expressions | refused: name a family or a dataset",
                        "dropped 0 planned expressions | refused: name a family or a dataset")      # 0: it was queued already
    assert lines[2] == "planned"
    assert "PHASE: THE PLAN IS RUNNING" in coder.prompts[1] and "BY FAMILY" in coder.prompts[1]
    assert "BEST RESULTS OF THE PLAN SO FAR" in coder.prompts[1]

    # -- results reorder what is left: the family and the dataset that showed signals come first -------
    left = conn.execute("SELECT family, dataset_id, belief FROM code_plan WHERE session_id = ? AND status = 'planned' "
                        "ORDER BY rank LIMIT 1", (sid,)).fetchone()
    assert left is None or left["family"] in ("refine", "level")

    # -- the plan runs out, the model sums up ---------------------------------------------------------
    drive(engine, clock, lambda: session()["status"] == "done", watch=watch)
    done = session()
    assert done["steps"] == 3 and done["summary"].startswith("levels of the w scores work")
    three = conn.execute("SELECT output FROM code_steps WHERE session_id = ? AND n = 3", (sid,)).fetchone()[0]
    assert three.splitlines()[0] == "refused: this is the last step: nothing more can be planned"
    assert "This is the LAST step" in coder.prompts[2]
    found = widesearch.stats(conn, sid)
    assert found["left"] == 0 and found["active"] == 0 and found["simulated"] >= 40 and found["signals"] >= 10
    assert found["simulated"] == conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE code_session = ? AND status = 'done'",
                                              (sid,)).fetchone()[0] == done["sims"]
    assert {r[0] for r in conn.execute("SELECT status FROM code_plan WHERE session_id = ?", (sid,))} <= {"queued", "dropped", "refused"}
    assert conn.execute("SELECT text FROM lessons WHERE tags = 'code-mode'").fetchone()[0].startswith("the level of the w scores")
    assert most[0] <= 8


def test_a_plan_can_wait_for_my_go_and_i_can_take_a_family_out(world, clock, tmp_path, monkeypatch):  # noqa: F811
    import sqlite3
    from dataclasses import replace

    from conftest import test_settings
    from vault.dashboard.server import Api

    def opened(_self):
        other = sqlite3.connect(str(tmp_path / "brain.db"), timeout=30, isolation_level=None)
        other.row_factory = sqlite3.Row
        return other

    monkeypatch.setattr(Api, "conn", opened)             # the dashboard's own connection to the test's database
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "agent.yaml").write_text("codemode: {wide: {max_expressions: 60}}\n", encoding="utf-8")

    conn = world[0]
    more_data(conn)
    step = PLAN.replace('print(launch())\nprint(pick_dataset("ds2"', 'print(pick_dataset("ds2"', 1)
    coder = Coder([step, 'finish("nothing in it")'])
    engine = engine_for(world, clock, coder, WIDE)
    base = test_settings()
    api = Api(replace(base, root=tmp_path, auth=replace(base.auth, session_file=str(tmp_path / "no_session.json"))))
    said = api.code_action({"action": "start", "goal": "Find calm alphas on the model scores", "ask_first": True, "max_sims": 30})
    assert said["ok"] and said["message"].startswith("Wide search 1 is asked for")
    sid = 1
    session = lambda: conn.execute("SELECT * FROM code_sessions WHERE session_id = ?", (sid,)).fetchone()  # noqa: E731
    assert (session()["mode"], session()["phase"], session()["ask_first"], session()["max_sims"]) == ("wide", "plan", 1, 30)

    drive(engine, clock, lambda: session()["phase"] == "approve")
    for _ in range(40):                          # the plan waits: nothing is queued, the model is not asked
        engine._step("run", False)
        clock.sleep(2)
    assert conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE code_session = ?", (sid,)).fetchone()[0] == 0
    assert session()["status"] == "waiting" and len(coder.prompts) == 1
    view = next(s for s in api.code_view()["sessions"] if s["session_id"] == sid)
    assert view["wide"]["expressions"] == 30 and view["wide"]["left"] == 30 and len(view["wide"]["next"]) == 15
    assert [p["dataset_id"] for p in view["wide"]["picked"]] == ["ds2", "ds1"] and view["wide"]["picked"][0]["name"] == "Scores ds2"
    assert "picks_json" not in view

    assert api.code_action({"action": "drop", "session_id": sid})["ok"] is False
    gone = api.code_action({"action": "drop", "session_id": sid, "family": "level"})
    assert gone["ok"] and gone["message"].startswith("30 expressions")
    assert api.code_action({"action": "go", "session_id": sid})["ok"] and session()["phase"] == "run"
    assert api.code_action({"action": "go", "session_id": sid})["ok"] is False
    drive(engine, clock, lambda: session()["status"] == "done")        # nothing is left: the model sums up
    assert session()["summary"] == "nothing in it"
    assert conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE code_session = ?", (sid,)).fetchone()[0] == 0


def test_a_plan_shares_the_day_and_a_daily_cap_defers_instead_of_refusing(world, clock):  # noqa: F811
    conn = world[0]
    more_data(conn)
    config = deep_merge(WIDE, {"codemode": {"wide": {"min_fields": 5, "max_expressions": 30, "max_per_field": 6, "queue_ahead": 30,
                                                      "feed_chunk": 30, "share_of_slots": 0.5}},
                               "diversity": {"max_sims_per_field_per_day": 2}})
    step = '''
pick_dataset("ds2", "scores")
for f in fields(dataset="ds2", limit=6):
    for w in [5, 20, 60]:
        plan(f"ts_delta(ts_backfill({f['field_id']}, 120), {w})", belief=3, family="change")
print(launch())
'''
    engine = engine_for(world, clock, Coder([step, 'finish("done")']), config)
    with db.Transaction(conn):
        sid = request_session(conn, "Changes of the model scores", NOW, wide=True)
    drive(engine, clock, lambda: conn.execute("SELECT phase FROM code_sessions").fetchone()[0] == "run")
    drive(engine, clock, lambda: conn.execute("SELECT 1 FROM code_plan WHERE defer_day IS NOT NULL").fetchone())
    # two per field went into the queue; the third of every field hit the day's cap: it waits, it is not lost
    rows = conn.execute("SELECT status, defer_day, refused FROM code_plan WHERE session_id = ?", (sid,)).fetchall()
    assert sum(r["status"] == "queued" for r in rows) == 12 and sum(r["status"] == "planned" for r in rows) == 6
    assert all(r["refused"] == "diversity: field today" and r["defer_day"] == engine.today() for r in rows if r["status"] == "planned")
    assert "tomorrow" in engine.codemode.wide.notes[sid] or "in the queue" in engine.codemode.wide.notes[sid]

    # other work waits in the queue: once the plan has had its share of the day, it holds
    wide = engine.codemode.wide
    assert wide._hold(0) is None
    with db.Transaction(conn):
        conn.execute("UPDATE agent_candidates SET sim_day = ?, status = 'done' WHERE code_session = ?", (engine.today(), sid))
        for n in range(3):
            conn.execute("INSERT INTO agent_candidates(sig, stage, status, expression, settings_json, region, delay, universe, "
                         "created_at, priority, free) VALUES (?, 'probe', 'queued', ?, '{}', 'USA', 1, 'TOP3000', ?, 10, 0)",
                         (f"other{n}", f"rank(dull{n})", NOW))
    assert wide._hold(30).startswith("other work has its turn")              # 12 of the day's 12 are the plan's
    with db.Transaction(conn):
        conn.execute("DELETE FROM agent_candidates WHERE sig LIKE 'other%'")
    assert wide._hold(30) is None                                            # nothing else waits: the plan takes every slot


def test_evidence_moves_a_family_forward_or_back():
    found = {"signals": 6, "simulated": 40,
             "families": [{"family": "level", "simulated": 20, "signals": 6}, {"family": "change", "simulated": 20, "signals": 0},
                          {"family": "new", "simulated": 0, "signals": 0}],
             "datasets": [{"dataset_id": "ds2", "simulated": 40, "signals": 6}]}
    earned = widesearch.Wide.evidence(found)
    assert earned("level", "ds2") > 1.3 > earned("new", "ds2") > 0.9 > earned("change", "ds2") > 0.19
    assert earned("never", "seen") == 1.0
    nothing = widesearch.Wide.evidence({"signals": 0, "simulated": 0, "families": [], "datasets": []})
    assert nothing("level", "ds2") == 1.0


BIG = '''
families = [("level", "rank(ts_backfill({f}, 120))", 3), ("change", "ts_delta(ts_backfill({f}, 120), 20)", 4),
            ("z", "ts_zscore(ts_backfill({f}, 120), 60)", 2), ("slow rank", "ts_rank(ts_backfill({f}, 120), 120)", 5)]
picked = [d["dataset_id"] for d in datasets(limit=30) if d["dataset_id"].startswith("big")][:10]
for d in picked:
    pick_dataset(d, "scores")
said = Counter()
for name, template, belief in families:
    for d in picked:
        for f in fields(dataset=d, limit=500):
            said[plan(template.replace("{f}", f["field_id"]), belief=belief, family=name)] += 1
print(sorted(said.items()))
status = plan_status()
print(status["expressions"], status["fields"], len(status["picked"]), launch())
'''


def test_a_thousand_expressions_fit_in_one_step_and_order_in_a_moment(world, clock):  # noqa: F811
    conn = world[0]
    with db.Transaction(conn):
        for d in range(10):
            db.upsert(conn, "datasets", _stamp({"dataset_id": f"big{d}", "instrument_type": "EQUITY", "region": "USA", "delay": 1,
                                                "universe": "TOP3000", "field_count": 30, "category_id": "model", "name": f"Big {d}",
                                                "raw_json": "{}"}, NOW), ("dataset_id", "instrument_type", "region", "delay", "universe"))
            for n in range(30):
                db.upsert(conn, "datafields", _stamp({"field_id": f"b{d}_{n:02d}", "instrument_type": "EQUITY", "region": "USA",
                                                      "delay": 1, "universe": "TOP3000", "dataset_id": f"big{d}", "type": "MATRIX",
                                                      "coverage": 0.9, "category_id": "model"}, NOW),
                          ("field_id", "instrument_type", "region", "delay", "universe"))
    config = deep_merge(WIDE, {"codemode": {"wide": {"max_datasets": 10, "min_fields": 200, "max_expressions": 1000, "max_per_field": 6,
                                                      "queue_ahead": 30, "feed_chunk": 10}}})     # the numbers I asked for
    engine = engine_for(world, clock, Coder([BIG]), config)
    with db.Transaction(conn):
        sid = request_session(conn, "A wide look at the big model scores", NOW, wide=True)
    drive(engine, clock, lambda: conn.execute("SELECT phase FROM code_sessions").fetchone()[0] == "run")
    step = conn.execute("SELECT output, error, ops, ms FROM code_steps WHERE session_id = ?", (sid,)).fetchone()
    assert step["error"] is None, step["error"]
    lines = step["output"].splitlines()
    assert lines[0] == "[('planned', 1000), ('refused: the plan is full (1000 expressions)', 200)]", lines[0]
    assert lines[1].startswith("1000 300 10 the plan of 1000 expressions on 300 fields of 10 datasets goes to the queue")
    assert step["ops"] < 200_000 and step["ms"] < 15_000, (step["ops"], step["ms"])        # the budget is 400,000 and 20 s

    wide = engine.codemode.wide
    session = conn.execute("SELECT * FROM code_sessions WHERE session_id = ?", (sid,)).fetchone()
    started = time.perf_counter()
    with db.Transaction(conn):
        assert wide.rank(session, widesearch.stats(conn, sid)) == conn.execute(
            "SELECT COUNT(*) FROM code_plan WHERE session_id = ? AND status = 'planned'", (sid,)).fetchone()[0]
    assert time.perf_counter() - started < 2.0
    order = conn.execute("SELECT belief, family, dataset_id, fields FROM code_plan WHERE session_id = ? AND status = 'planned' "
                         "ORDER BY rank", (sid,)).fetchall()
    head = order[:250]
    assert len({r["fields"] for r in head}) == 250                              # every field once before one comes again
    assert len({r["dataset_id"] for r in head[:10]}) >= 6 and len({r["dataset_id"] for r in head[:30]}) == 10   # datasets take turns
    assert head[0]["belief"] == 5.0 and len({r["family"] for r in head[:10]}) >= 2                 # and so do the families
    assert sum(r["belief"] for r in order[:300]) / 300 > sum(r["belief"] for r in order[-300:]) / 300      # belief first
