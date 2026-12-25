"""Platform knowledge: argument checks, free fields, themes, descriptions, properties, batch retries."""

import json

import pytest

from test_agent import CONFIG, NOW, make_engine, world  # noqa: F401  (fixture)
from vault.agent.describe import Describer, operator_lines
from vault.agent.platform_rules import SignatureBook, calls, parse_signature
from vault.agent.settings import deep_merge
from vault.agent.simulator import SimJob, SimResult, SimulationPool
from vault.client.guard import WriteBlockedError, check_body, check_request
from vault.jobs.platform import html_text, page_text, pyramid_rows
from vault.agent.retrieval import doc_chunks
from vault.jobs.sync import _stamp
from vault.storage import db

DEFS = {"winsorize": "winsorize(x, std=4)", "ts_zscore": "ts_zscore(x, d)", "group_mean": "group_mean(x, weight, group)",
        "group_rank": "group_rank(x, group)", "ts_backfill": "ts_backfill(x,lookback = d, k=1)",
        "quantile": "quantile(x, driver = gaussian, sigma = 1.0)", "max": "max(x, y, ..)", "rank": "rank(x, rate=2)",
        "ts_mean": "ts_mean(x, d)", "vec_avg": "vec_avg(x)", "ts_delta": "ts_delta(x, d)",
        "jump_decay": "jump_decay(x, d, sensitivity=0.5, force=0.1)", "ts_decay_exp_window": "ts_decay_exp_window(x, d, factor = f)",
        "bucket": 'bucket(rank(x), range="0, 1, 0.1" or buckets = "2,5,6,7,10")'}


class _Conn:
    def execute(self, sql):
        return list(DEFS.items())


def test_signatures_catch_the_real_rejections():
    assert parse_signature("winsorize", DEFS["winsorize"]).required == ("x",)
    assert parse_signature("max", DEFS["max"]).variadic
    book = SignatureBook(_Conn())
    groups = {"industry", "subindustry"}
    # messages seen on 2026-11-17: "Invalid number of inputs : 3, should be exactly 1 input(s)"
    assert "by position" in book.error("rank(ts_delta(ts_backfill(winsorize(f, 0.01, 0.99), 126), 126))", groups)
    # "Invalid number of inputs : 2, should be exactly 1": a real default can only be given by name
    assert "std=" in book.error("winsorize(group_rank(f, industry), 0.025)", groups)
    # "Incompatible unit for input of multiply ... found Unit[Group:1]"
    assert "group field" in book.error("group_rank(f / cap, country*industry)", groups | {"country"})
    # "Required attribute "lookback" must have a value"
    assert "needs 2" in book.error("rank(ts_zscore(ts_mean(ts_backfill(vec_avg(f), 120), 5)))", groups)
    # "Incompatible unit for input of group_mean at index 1"
    assert "is a group" in book.error("ts_rank(f - group_mean(f, industry, 1), 63)", groups)
    for ok in ("group_rank(ts_backfill(f, 252) / close, industry)", "rank(quantile(f, driver=\"cauchy\"))",
               "max(a, b, c)", "-rank(ts_backfill(f, lookback=63))", "group_mean(f, 1, industry)"):
        assert book.error(ok, groups) is None, ok


def test_a_name_the_operator_does_not_have_is_caught_and_a_required_one_is_learned_from_the_platform(world, clock):  # noqa: F811
    book = SignatureBook(_Conn())
    # seen 23 Dec 2026: 'Unknown attribute "decay" encountered' (the input is called factor)
    problem = book.error("ts_decay_exp_window(ts_backfill(f, 5), 10, decay=0.85)")
    assert "no input named 'decay'" in problem and "factor" in problem
    assert book.error("ts_decay_exp_window(ts_backfill(f, 5), 10, factor=0.85)") is None
    assert book.error('bucket(rank(f), buckets="2,5,6,7,10")') is None       # an alternative the definition lists after "or"
    # seen 23 Dec 2026, 89 times: jump_decay(x, d) -> 'Required attribute "sensitivity" must have a value'
    assert book.error("rank(jump_decay(ts_backfill(f, 120), 21))") is None   # the definition shows a default: not known yet
    message = 'Required attribute "sensitivity" must have a value. <linkToCommonErrorMessages>Learn more</linkToCommonErrorMessages>'
    assert book.learn_required(message, "rank(jump_decay(ts_backfill(f, 120), 21))") == [("jump_decay", "sensitivity")]
    assert "needs 'sensitivity' given by name" in book.error("rank(jump_decay(ts_backfill(f, 60), 5))")
    assert book.error("rank(jump_decay(ts_backfill(f, 60), 5, sensitivity=0.5))") is None
    assert book.learn_required(message, "rank(jump_decay(ts_backfill(f, 120), 21))") == []      # known already
    assert book.learn_required("simulation status FAIL", "rank(jump_decay(f, 21))") == []

    # in the agent: the refusal is remembered in the vault, and the next engine knows it from the start
    conn = world[0]
    conn.execute("INSERT OR REPLACE INTO operators(name, category, definition, raw_json, first_seen_at, last_synced_at) "
                 "VALUES ('jump_decay', 'Time Series', 'jump_decay(x, d, sensitivity=0.5, force=0.1)', '{}', ?, ?)", (NOW, NOW))
    engine = make_engine(world, clock)
    engine.setup()
    row = _queue(engine, "rank(jump_decay(ts_backfill(good1, 120), 21))")
    conn.execute("UPDATE agent_candidates SET status = 'running' WHERE cand_id = ?", (row["cand_id"],))
    engine._retry = lambda *_a: False
    engine.on_result(SimResult(cand_id=row["cand_id"], alpha=None, error=message))
    assert conn.execute("SELECT status FROM agent_candidates WHERE cand_id = ?", (row["cand_id"],)).fetchone()[0] == "failed"
    assert any("jump_decay needs 'sensitivity'" in r[0] for r in conn.execute("SELECT message FROM agent_events"))
    assert SignatureBook(conn).learned == {("jump_decay", "sensitivity")}
    target = engine.targets[0]
    assert not engine.enqueue("rank(jump_decay(ts_backfill(good1, 60), 10))", dict(target.settings), stage="style", idea_id=None,
                              target=target, field_id="good1", dataset_id="ds1", priority=50)


def test_calls_reads_nested_arguments():
    found = {c.op: c for c in calls("group_rank(ts_mean(vec_avg(x), 21), industry)")}
    assert found["group_rank"].positional == ["ts_mean ( vec_avg ( x ) , 21 )", "industry"]
    assert found["ts_mean"].positional[1] == "21"


def test_html_and_pages():
    html = "<style>.a{color:red}</style><p>Idea &amp; data</p><ul><li>one</li><li>two</li></ul>"
    assert html_text(html) == "Idea & data\n\n- one\n\n- two" or "Idea & data" in html_text(html)
    assert ".a{" not in html_text(html)
    assert page_text({"content": [{"type": "TEXT", "value": "<b>Hi</b>"}, {"type": "IMAGE", "value": None}]}) == "Hi"
    rows = pyramid_rows({"pyramids": [{"category": {"id": "pv", "name": "Price Volume"}, "region": "USA", "delay": 1,
                                       "multiplier": 1.6}]},
                        {"pyramids": [{"category": {"id": "pv"}, "region": "USA", "delay": 1, "alphaCount": 4}]}, "2026-11-18")
    assert rows == [{"snapshot_date": "2026-11-18", "region": "USA", "delay": 1, "category_id": "pv",
                     "category_name": "Price Volume", "multiplier": 1.6, "alpha_count": 4}]
    chunks = doc_chunks("✨\n\nSummary\n\n" + "\n\n".join("word " * 50 for _ in range(6)))
    assert chunks and all(len(c) <= 1120 for c in chunks)


def test_patch_body_is_limited_to_tags_and_description():
    base = "https://api.example.test"
    check_body("PATCH", json.dumps({"tags": ["alpha_vault"], "regular": {"description": "Idea: x"}}))
    for bad in ({"status": "SUBMITTED"}, {"name": "x"}, {"regular": {"code": "rank(x)"}}, {"tags": "alpha_vault"}, {}):
        with pytest.raises(WriteBlockedError):
            check_body("PATCH", json.dumps(bad))
    with pytest.raises(WriteBlockedError):
        check_request("PATCH", f"{base}/alphas/AB12", base)                      # read-only client: never
    check_request("PATCH", f"{base}/alphas/AB12", base, allow_simulation=True)    # the agent: tags + description
    with pytest.raises(WriteBlockedError):
        check_request("POST", f"{base}/alphas/AB12/submit", base, allow_simulation=True)
    with pytest.raises(WriteBlockedError):
        check_request("PATCH", f"{base}/alphas/AB12/submit", base, allow_simulation=True)


def test_multi_simulation_failure_marks_batch(world):  # noqa: F811
    conn, client, *_ = world
    pool = SimulationPool(client, conn)
    job = SimJob("/simulations/x", [1, 2, 3], [], 0.0, 0.0)
    out = pool._collect(job, {"status": "ERROR", "message": "Your simulation probably took too much resource."})
    assert all(r.batch for r in out) and out[0].error.startswith("Your simulation")
    single = SimJob("/simulations/y", [4], [], 0.0, 0.0)
    assert not pool._collect(single, {"status": "ERROR", "message": "boom"})[0].batch


def _queue(engine, expr, field="good1"):
    target = engine.targets[0]
    assert engine.enqueue(expr, dict(target.settings), stage="style", idea_id=None, target=target, field_id=field,
                          dataset_id="ds1", priority=50)
    return engine.conn.execute("SELECT * FROM agent_candidates ORDER BY cand_id DESC LIMIT 1").fetchone()


def test_failed_batch_is_retried_in_halves(world, clock):  # noqa: F811
    engine = make_engine(world, clock, config=deep_merge(CONFIG, {"simulation": {"batch_size": 8}}))
    engine.setup()
    row = _queue(engine, "rank(ts_backfill(good1, 21))")
    engine.conn.execute("UPDATE agent_candidates SET status = 'running', sim_day = ? WHERE cand_id = ?",
                        (engine.today(), row["cand_id"]))
    before = engine.sims_today()
    engine.on_result(SimResult(row["cand_id"], error="simulation status FAIL", batch=True))
    r = engine.conn.execute("SELECT * FROM agent_candidates WHERE cand_id = ?", (row["cand_id"],)).fetchone()
    assert (r["status"], r["retries"], r["batch_cap"], r["sim_day"]) == ("queued", 1, 4, None)
    # The platform counts successful simulations only, so the failed attempt is given back to the day ...
    assert (before, engine.sims_today()) == (1, 0)
    # ... unless the old, stricter count is asked for (failed attempts and every retry included).
    engine.cfg = deep_merge(engine.cfg, {"quota": {"count_failed": True}})
    assert engine.sims_today() == 1
    engine.cfg = deep_merge(engine.cfg, {"quota": {"count_failed": False}})
    engine.conn.execute("UPDATE agent_candidates SET retries = 3 WHERE cand_id = ?", (row["cand_id"],))
    engine.on_result(SimResult(row["cand_id"], error="simulation status FAIL", batch=True))
    assert engine.conn.execute("SELECT status FROM agent_candidates WHERE cand_id = ?", (row["cand_id"],)).fetchone()[0] == "failed"
    # an alpha's own error is not retried
    row2 = _queue(engine, "rank(ts_backfill(neg1, 21))", "neg1")
    engine.on_result(SimResult(row2["cand_id"], error="Unknown variable foo"))
    assert engine.conn.execute("SELECT status FROM agent_candidates WHERE cand_id = ?", (row2["cand_id"],)).fetchone()[0] == "failed"


def test_batch_cap_limits_batch_size(world, clock):  # noqa: F811
    engine = make_engine(world, clock, config=deep_merge(CONFIG, {"search": {"explore_share": 0.0}}))
    engine.setup()
    a = _queue(engine, "rank(ts_backfill(good1, 21))")
    _queue(engine, "rank(ts_backfill(neg1, 21))", "neg1")
    _queue(engine, "rank(ts_backfill(dull1, 21))", "dull1")
    engine.conn.execute("UPDATE agent_candidates SET batch_cap = 1, priority = 1e9 WHERE cand_id = ?", (a["cand_id"],))
    batch = engine.next_batch(4)
    assert [r["cand_id"] for r in batch] == [a["cand_id"]]


def test_free_fields_are_not_counted(world, clock):  # noqa: F811
    conn = world[0]
    cfg = deep_merge(CONFIG, {"quota": {"free_unused_fields": True, "free_list_since": "2000-01-01",
                                        "free_list_locked_until": "2999-12-31", "simulations_per_day": 1}})
    conn.execute("UPDATE datafields SET alpha_count = CASE WHEN field_id = 'good1' THEN 0 ELSE 5 END")
    engine = make_engine(world, clock, config=cfg)
    engine.setup()
    free = _queue(engine, "group_rank(ts_backfill(good1, 21), industry)")
    paid = _queue(engine, "rank(ts_backfill(neg1, 21) + good1)", "neg1")
    assert (free["free"], paid["free"]) == (1, 0)
    conn.execute("UPDATE agent_candidates SET sim_day = ?, status = 'done'", (engine.today(),))
    assert engine.sims_today() == 1 and engine.free_today() == 1 and engine.quota_left() == 0
    assert engine.free_left() == 4999
    nxt = _queue(engine, "rank(ts_zscore(good1, 63))")
    assert [r["cand_id"] for r in engine.next_batch(4, free_only=True)] == [nxt["cand_id"]]


def test_description_template_without_llm(world, clock):  # noqa: F811
    engine = make_engine(world, clock)
    engine.setup()
    conn = engine.conn
    conn.execute("UPDATE datafields SET description = 'Analyst revision score' WHERE field_id = 'good1'")
    sid = conn.execute("INSERT INTO research_sessions(region, delay, universe, dataset_id, status, created_at, updated_at) "
                       "VALUES ('USA', 1, 'TOP3000', 'ds1', 'running', ?, ?)", (NOW, NOW)).lastrowid
    hyp = conn.execute("INSERT INTO hypotheses(session_id, title, mechanism, fields_json, expected_sign, created_at) "
                       "VALUES (?, 'Revisions drift', 'Analysts update slowly, so prices underreact to revisions', ?, 1, ?)",
                       (sid, json.dumps([{"field_id": "good1", "kind": "revision", "measures": "net upward revisions"}]),
                        NOW)).lastrowid
    text = Describer(conn).build("group_rank(ts_zscore(ts_backfill(good1, 120), 63), industry)", region="USA", delay=1,
                                 universe="TOP3000", stage="hypothesis", hyp_id=hyp, why="z-score of revisions vs peers")
    lines = text.split("\n")
    assert lines[0].startswith("Idea: Revisions drift. Analysts update slowly")
    assert lines[1].startswith("Rationale for data used: good1") and "net upward revisions" in lines[1]
    assert lines[2].startswith("Rationale for operators used: group_rank(): ranks within each industry")
    assert "ts_backfill(): fills missing values with the last known value (up to 120 days)" in lines[2]
    assert len(text) >= 100
    style_text = Describer(conn).build("-rank(ts_delta(good1, 5))", region="USA", delay=1, universe="TOP3000", stage="style")
    assert style_text.startswith("Idea: Stocks with a recent drop in analyst revision score")
    assert "leading minus" in operator_lines("-rank(x)")[-1]


def test_properties_are_patched_with_tag_and_description(world, clock):  # noqa: F811
    conn, client, server, _ = world
    engine = make_engine(world, clock, config=deep_merge(CONFIG, {"properties": {"enabled": True, "per_loop": 5,
                                                                                  "category_tag": True}}))
    engine.setup()
    row = _queue(engine, "rank(ts_backfill(good1, 21))")
    conn.execute("UPDATE agent_candidates SET status = 'done', alpha_id = 'AL9', props_status = 'pending' "
                 "WHERE cand_id = ?", (row["cand_id"],))
    assert engine.properties_step() == 1
    body = server.patches["AL9"]
    # the second tag is the data category of the alpha's data set (ds1 is in the category "model")
    assert body["tags"] == ["alpha_vault", "model"] and body["regular"]["description"].startswith("Idea: ")
    assert set(body) == {"tags", "regular"}
    assert conn.execute("SELECT props_status FROM agent_candidates WHERE cand_id = ?", (row["cand_id"],)).fetchone()[0] == "done"
    assert engine.category_tags(None, "good1") == ["model"]          # no data set stored: read from the field
    engine.cfg = deep_merge(engine.cfg, {"properties": {"category_tag_format": "cat_{category}"}})
    assert engine.category_tags("ds1") == ["cat_model"]
    engine.cfg = deep_merge(engine.cfg, {"properties": {"category_tag": False}})
    assert engine.category_tags("ds1") == []
    plain = make_engine(world, clock)                                 # the key is not set: no category tag, as before
    assert plain.category_tags("ds1") == []


def test_alphas_tagged_earlier_get_the_category_tag_only_if_they_passed(world, clock):  # noqa: F811
    conn, client, server, _ = world
    engine = make_engine(world, clock, config=deep_merge(CONFIG, {"properties": {"enabled": True, "per_loop": 2,
                                                                                  "category_tag": True}}))
    engine.setup()
    first = _queue(engine, "rank(ts_backfill(good1, 21))")
    for n, (fails, verdict) in enumerate([("", "passing"), ("LOW_SHARPE", "weak"), ("", None)]):
        conn.execute(
            "INSERT INTO agent_candidates(sig, stage, status, priority, expression, settings_json, region, delay, universe, "
            "field_id, dataset_id, created_at, alpha_id, props_status, tags_set, sharpe, fails, verdict) "
            "VALUES (?, 'style', 'done', 50, ?, ?, 'USA', 1, 'TOP3000', 'good1', 'ds1', ?, ?, 'done', 'alpha_vault', 1.6, ?, ?)",
            (f"old{n}", first["expression"], first["settings_json"], NOW, f"OLD{n}", fails, verdict))
    server.alphas["OLD0"] = {"id": "OLD0", "tags": ["mine", "alpha_vault"]}      # a tag I put on it by hand
    server.alphas["OLD2"] = {"id": "OLD2", "tags": ["alpha_vault"]}
    assert engine.category_tag_backfill() == 2                        # the one that failed a check is left alone
    states = dict(conn.execute("SELECT alpha_id, props_status FROM agent_candidates WHERE alpha_id LIKE 'OLD%'"))
    assert states == {"OLD0": "retag", "OLD1": "done", "OLD2": "retag"}
    for _ in range(4):
        engine.properties_step()
    assert {k: v["tags"] for k, v in server.patches.items() if k.startswith("OLD")} == {
        "OLD0": ["mine", "alpha_vault", "model"], "OLD2": ["alpha_vault", "model"]}
    assert all(set(v) == {"tags"} for k, v in server.patches.items() if k.startswith("OLD"))    # no new description
    clock.sleep(120)
    assert engine.category_tag_backfill() == 0                        # one walk, not one a minute


def test_an_agent_started_as_the_superalpha_lab_only_switches_regular_alphas_on_when_asked(world, clock):  # noqa: F811
    """Seen in the public edition (23 Dec 2026): Start on the SuperAlpha tab started the agent with regular alphas
    off; the header said Running, Start agent was disabled, and no regular alpha was simulated for two days."""
    conn = world[0]
    engine = make_engine(world, clock)
    seen = []
    step = engine._step

    def spy(desired, finalize):
        seen.append(engine.regular)
        if len(seen) == 3:                                             # what Start agent on the dashboard writes
            with db.Transaction(conn):
                engine.set_state("regular_desired", "run")
        if len(seen) >= 6:
            with db.Transaction(conn):
                engine.set_state("desired", "stop")
        return step(engine.get_state("desired", "run"), finalize)

    engine._step = spy
    engine.run(max_sims=4, regular=False)
    assert seen[:3] == [False, False, False] and seen[3] is True and engine.regular
    assert conn.execute("SELECT COUNT(*) FROM agent_events WHERE message LIKE 'regular alphas switched on%'").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM agent_candidates").fetchone()[0] > 0     # regular work was queued after that


def test_theme_settings_and_ranking(world, clock):  # noqa: F811
    conn = world[0]
    conn.execute("UPDATE datasets SET themes_json = ? WHERE dataset_id = 'ds1'",
                 (json.dumps([{"id": "T1", "name": "USA Risk Handled Theme", "multiplier": 2.0}]),))
    cfg = deep_merge(CONFIG, {"themes": {"share": 1.0, "rules": [{"match": "Risk Handled", "neutralizations": ["MARKET"]}]}})
    engine = make_engine(world, clock, config=cfg)
    engine.setup()
    settings, theme = engine.platform.apply_theme({"neutralization": "SUBINDUSTRY"}, "ds1", "USA", 1, "TOP3000",
                                                  ["MARKET", "SUBINDUSTRY"])
    assert settings["neutralization"] == "MARKET" and theme == "USA Risk Handled Theme"
    assert engine.platform.dataset_theme_multiplier("ds1", "USA", 1, "TOP3000") == 2.0
    assert any("Active theme" in line for line in engine.platform.digest("ds1", "USA", 1, "TOP3000", "model"))
    expired = deep_merge(cfg, {"themes": {"rules": [{"match": "Risk Handled", "neutralizations": ["MARKET"],
                                                     "until": "2000-01-01"}]}})
    engine2 = make_engine(world, clock, config=expired)
    assert engine2.platform.apply_theme({"neutralization": "SUBINDUSTRY"}, "ds1", "USA", 1, "TOP3000", ["MARKET"])[1] is None


def test_page_text_keeps_headings_and_tables():
    body = {"content": [{"type": "HEADING", "value": {"level": "1", "content": "Selection expression"}},
                        {"type": "TEXT", "value": "<p>Ranks your alphas.</p>"},
                        {"type": "TABLE", "value": {"data": [["Alpha Property", "Example", None],
                                                             ["turnover", "turnover &lt; 0.30", None]]}}]}
    text = page_text(body)
    assert "Selection expression" in text and "Ranks your alphas." in text
    assert "Alpha Property | Example" in text and "turnover | turnover < 0.30" in text


def test_resource_error_in_a_batch_is_retried_alone_and_detail_is_kept(world, clock):  # noqa: F811
    conn, client, server, _ = world
    engine = make_engine(world, clock)
    engine.setup()
    with db.Transaction(conn):
        target = engine.targets[0]
        engine.enqueue("rank(dull1)", dict(target.settings), stage="probe", idea_id=None, target=target)
    row = conn.execute("SELECT * FROM agent_candidates ORDER BY cand_id DESC LIMIT 1").fetchone()
    heavy = SimResult(row["cand_id"], error="Your simulation probably took too much resource.", detail='{"status": "ERROR"}')
    engine.on_result(heavy)
    again = conn.execute("SELECT * FROM agent_candidates WHERE cand_id = ?", (row["cand_id"],)).fetchone()
    assert again["status"] == "queued" and again["batch_cap"] == 1 and again["retries"] == 1
    engine.on_result(heavy)                                   # heavy even alone: now it is final
    final = conn.execute("SELECT * FROM agent_candidates WHERE cand_id = ?", (row["cand_id"],)).fetchone()
    assert final["status"] == "failed" and final["error_detail"] == '{"status": "ERROR"}'
