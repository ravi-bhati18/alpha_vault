"""Templates imported from the post notes, result steering in the nugget lane, the neutralization choice."""

import json
from collections import Counter
from pathlib import Path

import yaml

from test_agent import CONFIG, NOW, make_engine, world  # noqa: F401  (fixture)
from vault.agent import template_import as ti
from vault.agent.nuggets import library_markdown, load_library
from vault.agent.settings import deep_merge
from vault.jobs.sync import _stamp
from vault.storage import db

OPS = ("rank", "ts_rank", "group_rank", "ts_delta", "ts_zscore", "zscore", "ts_mean", "ts_backfill", "vec_avg", "hump",
       "group_neutralize", "ts_decay_exp_window", "signed_power", "ts_arg_max", "scale", "quantile", "abs", "ts_std_dev")


def add_operators(conn, names=OPS):
    with db.Transaction(conn):
        for name in names:
            db.upsert(conn, "operators", _stamp({"name": name, "raw_json": "{}"}, NOW), ("name",))


def test_post_expressions_become_templates(world):  # noqa: F811
    conn = world[0]
    add_operators(conn)
    known = {r[0] for r in conn.execute("SELECT name FROM operators")}
    book = ti.SignatureBook(conn)

    def expr(text):
        item, why = ti.convert(text, known, book)
        return item["expr"] if item else why

    # the author's placeholders and cleaning are rewritten to the library's form
    assert expr("rank(ts_zscore(ts_backfill(datafield,lookback1),lookback2))") == "rank(ts_zscore({N},{d}))"
    assert expr("group_rank(ts_rank({base_field},{long_days}),subindustry)") == "group_rank(ts_rank({N},{d}),{g})"
    assert expr("group_rank(ts_rank(rank(rsk70_mfm2_euetrd_divyild), 126),subindustry)") == "group_rank(ts_rank(rank({N}), 126),{g})"
    assert expr("ts_arg_max(vec_avg({x}),{d}) * ts_rank(-returns,{r})") == "ts_arg_max({N},{d}) * ts_rank(-returns,{d2})"   # returns stays
    assert expr("rank(ts_zscore({x}/ts_backfill({y},63), {d}))") == "rank(ts_zscore({N}/{M}, {d}))"                      # two inputs: a blend
    assert expr("hump(rank({x}), hump={h})") == "hump(rank({N}), hump=0.01)"
    assert expr("-group_neutralize(rank(signed_power({x}, {p})), sector)") == "-group_neutralize(rank(signed_power({N}, 2)), {g})"
    assert expr("a = ts_rank({x}, 60); rank(a) * rank(volume)") == "a = ts_rank({N}, 60); rank(a) * rank(volume)"
    # and what is not a template is left out, with the reason
    assert expr("ts_rank({x},{d})") == "one operator only"
    assert expr("rank({a}) + rank({b}) + rank(ts_mean({c}, 20))") == "more than two data inputs"
    assert expr("rank(ts_ir({datafield},{days})") == "not one complete expression"
    assert expr("{Transformation}(ts_rank({x}, 20))").startswith(("the operator itself", "operator not available", "does not parse"))
    assert expr("rank(ts_delta(close, 5)) * rank(volume)") == "no data input"
    assert expr("rank(kth_element({x}, 5))").startswith("operator not available")
    assert ti.split_top("rank(ts_mean({x}, {d})) scale(ts_delta({x}, {d}))") == ["rank(ts_mean({x}, {d}))", "scale(ts_delta({x}, {d}))"]
    assert ti.split_top("rank(x) + rank(y)") == ["rank(x) + rank(y)"]


def test_import_writes_a_library_the_lane_loads(world, tmp_path):  # noqa: F811
    conn = world[0]
    add_operators(conn)
    catalog = tmp_path / "catalog.md"
    catalog.write_text("# c\n\n### AB12345 | INDIA | GOLD\n1. `group_rank(ts_rank({x},{d}),industry)`\n2. `ts_rank({x},{d})`\n"
                       "3. `rank(ts_zscore({x}/{y}, {d}))`\n4. `group_rank(ts_rank(DATAFIELD,{n}),sector)`\n"
                       "### CD67890\n5. `rank(ts_mean({x}, {d})) scale(ts_delta({x}, {d}))`\n", encoding="utf-8")
    curated = tmp_path / "templates.yaml"
    curated.write_text(yaml.safe_dump({"nuggets": [{"id": "level", "fields": 1, "expr": "{a}"}],
                                       "templates": [{"id": "own", "family": "f", "expr": "rank(ts_delta({N}, {d}))", "d": [5]}]}),
                       encoding="utf-8")
    result = ti.import_catalog(conn, catalog, tmp_path / "templates_posts.yaml", curated)
    assert (result["read"], result["expressions"], result["templates"], result["blends"]) == (5, 6, 3, 1)
    assert result["left_out"] == {"one operator only": 1, "same as a template already there": 1}      # #4 repeats #1
    lib = load_library({r[0] for r in conn.execute("SELECT name FROM operators")}, curated)
    ids = [t["id"] for t in lib["templates"]]
    assert ids == ["own", "p1", "p5a", "p5b"] and [t["id"] for t in lib["blends"]] == ["p3"]
    assert lib["templates"][1]["imported"] and "AB12345" in lib["templates"][1]["source"] and lib["templates"][1]["d"] == [20, 60, 120, 250]


def test_results_steer_which_template_is_drawn(world, clock):  # noqa: F811
    conn = world[0]
    engine = make_engine(world, clock, config=deep_merge(CONFIG, {"lanes": {"nugget": True}}))
    engine.setup()
    lane = engine.lanes.nuggets
    use = {"template_done": Counter(good=20, dull=20), "template_hit": Counter(good=8), "template_fail": Counter(broken=3, shaky=3),
           "nugget_done": Counter(), "nugget_hit": Counter(), "nugget_fail": Counter()}
    use["template_done"]["shaky"] = 2
    quality = lane.quality("template", use)
    assert quality("good") > quality("new") > quality("dull") > 0          # hits lift it, an untried one is average, misses lower it
    assert quality("broken") == 0 and quality("shaky") > 0                 # only failures: off; it also worked: kept
    draws = Counter(lane.pick(["good", "dull", "new", "broken"], Counter(good=20, dull=20), power=0.5, quality=quality) for _ in range(600))
    assert draws["broken"] == 0 and draws["good"] > 3 * draws["dull"] and draws["new"] > draws["dull"]
    engine.cfg = deep_merge(engine.cfg, {"lanes": {"nugget_steer": 0}})    # steering off: results are ignored
    assert lane.quality("template", use)("good") == lane.quality("template", use)("dull") == 1.0
    assert "| Id |" in library_markdown(conn) and "nugget forms" in library_markdown(conn)


def test_a_neutralization_i_did_not_select_is_never_simulated(world, clock):  # noqa: F811
    conn, client, server, _ = world
    with db.Transaction(conn):
        for value in ("COUNTRY", "CROWDING", "MARKET", "SUBINDUSTRY"):
            db.upsert(conn, "settings_options", _stamp({"option": "neutralization", "instrument_type": "EQUITY", "region": "USA",
                                                        "value": value, "kind": "choice", "raw_json": "{}"}, NOW),
                      ("option", "instrument_type", "region", "value"))
    free = make_engine(world, clock)                                        # nothing selected: COUNTRY is queued as planned
    free.setup()
    target = free.targets[0]
    with db.Transaction(conn):
        assert free.enqueue("rank(good1)", {**target.settings, "neutralization": "COUNTRY"}, stage="style", idea_id=None,
                            target=target, field_id="good1", dataset_id="ds1")
        assert free.enqueue("rank(dull1)", {**target.settings, "neutralization": "CROWDING"}, stage="style", idea_id=None,
                            target=target, field_id="dull1", dataset_id="ds1")
    neut = lambda where="1": [r[0] for r in conn.execute(  # noqa: E731
        f"SELECT json_extract(settings_json, '$.neutralization') FROM agent_candidates WHERE {where} ORDER BY cand_id")]
    assert neut("status = 'queued'") == ["COUNTRY", "CROWDING"]

    # I tick CROWDING and MARKET, then the agent starts: what was queued with another one is cancelled at start
    engine = make_engine(world, clock, config=deep_merge(CONFIG, {"simulation": {"neutralizations": ["crowding", "MARKET"]}}))
    engine.setup()
    assert neut("status = 'queued'") == ["CROWDING"] and neut("status = 'cancelled'") == ["COUNTRY"]
    target = engine.targets[0]
    assert target.neutralizations == {"CROWDING", "MARKET"} and target.settings["neutralization"] in target.neutralizations
    with db.Transaction(conn):                                               # planned with COUNTRY: it gets a ticked one
        assert engine.enqueue("rank(turn1)", {**target.settings, "neutralization": "COUNTRY"}, stage="style", idea_id=None,
                              target=target, field_id="turn1", dataset_id="ds1")
        # something slips into the queue anyway (an older process, a hand edit): the last gate stops it
        conn.execute("UPDATE agent_candidates SET settings_json = json_set(settings_json, '$.neutralization', 'COUNTRY') "
                     "WHERE expression = 'rank(dull1)'")
    engine.run(max_sims=20, stop_when_idle=True)
    sent = [p["settings"]["neutralization"] for p in server.payloads for p in (p if isinstance(p, list) else [p])]
    assert sent and set(sent) <= {"CROWDING", "MARKET"}
    assert conn.execute("SELECT status, error FROM agent_candidates WHERE expression = 'rank(dull1)'").fetchone()[:] == \
        ("cancelled", "neutralization not selected")
    beat = json.loads(conn.execute("SELECT value FROM agent_state WHERE key = 'heartbeat'").fetchone()[0])
    assert isinstance(beat["code"], str) and beat["code"].isdigit()      # the code stamp, not another part's status
    assert isinstance(beat["codemode"], dict)


def test_dashboard_notices_an_agent_on_older_code(tmp_path):
    from dataclasses import replace

    from conftest import test_settings
    from vault.config import code_stamp
    from vault.dashboard.server import Api

    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "agent.yaml").write_text("research: {}\n", encoding="utf-8")
    (tmp_path / "src" / "vault").mkdir(parents=True)
    (tmp_path / "src" / "vault" / "x.py").write_text("x = 1\n", encoding="utf-8")
    db.connect(tmp_path / "data" / "brain.db").close()
    base = test_settings()
    api = Api(replace(base, root=tmp_path, auth=replace(base.auth, session_file=str(tmp_path / "none.json"))))
    conn = api.conn()
    beat = lambda code: conn.execute(  # noqa: E731
        "INSERT OR REPLACE INTO agent_state(key, value, updated_at) VALUES ('heartbeat', ?, ?)",
        (json.dumps({"ts": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(), "status": "running",
                     **({"code": code} if code else {})}), NOW))
    beat(code_stamp(tmp_path))
    assert api.overview()["stale"] == {"agent": False, "dashboard": False, "restarting": False}
    beat(None)                                                              # an agent started before this check existed
    assert api.overview()["stale"]["agent"]
    beat("123")                                                             # ... or before the code last changed
    assert api.overview()["stale"]["agent"]
    assert "Log in first" in api.agent_action("restart")["message"]          # no session: nothing is stopped
    assert conn.execute("SELECT value FROM agent_state WHERE key = 'desired'").fetchone() is None
    conn.close()
    assert Path(code_stamp(tmp_path)).name.isdigit()
