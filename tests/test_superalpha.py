import hashlib
import json
import random

import pytest

from conftest import LOGIN_OK
from fake_sim import FakeSimServer
from vault.agent.engine import Engine
from vault.agent.superalpha import (describe_selection, expr_key, selection_problem)
from vault.client.guard import WriteBlockedError, check_body
from vault.jobs.sync import _stamp, store_alphas
from vault.storage import db

NOW = "2026-11-18T00:00:00+00:00"
SETTINGS = {"region": "USA", "delay": 1, "universe": "TOP3000", "decay": 0, "neutralization": "STATISTICAL",
            "truncation": 0.08, "pasteurization": "ON", "nanHandling": "ON", "unitHandling": "VERIFY",
            "maxTrade": "OFF", "testPeriod": "P2Y", "instrumentType": "EQUITY", "language": "FASTEXPR"}
CONFIG = {
    "quota": {"simulations_per_day": 1000, "free_unused_fields": False},
    "properties": {"enabled": False, "tags": ["alpha_vault"]},
    "simulation": {"max_concurrent": 3, "batch_size": 4, "poll_seconds": 1},
    "scope": {"targets": [{"region": "USA", "delay": 1, "universe": "TOP3000"}]},
    "guard": {"enabled": False}, "lanes": {"style": False, "nugget": False}, "style": {"model_path": "no-such-model.json"},
    "superalpha": {"enabled": True, "start": "run", "targets": ["USA:1"], "use_llm": False, "min_count": 20,
                   "max_count": 200, "poll_seconds": 1, "counts_per_loop": 4, "grammar_batch": 6,
                   "selection_low_water": 6, "queue_low_water": 4, "good_score": 2.0, "refine_score": 2.0,
                   "checks_per_day": 10, "max_check_tries": 3, "corr_free": 0.1},
}


def ids_for(expression, n):
    seed = int(hashlib.sha1(expression.encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    return [f"A{rng.randrange(400):04d}" for _ in range(n)]


def selection_fn(expression, params):
    """A small platform: errors for bad syntax, few / many / in-range counts by what the expression filters."""
    if "<<" in expression:
        return "Unexpected character '<'"
    if expression.strip() == "own":
        return (450, ids_for(expression, 450))
    if "turnover < 0.1" in expression:
        return (5, ids_for(expression, 5))
    return (60, ids_for(expression, 60))


def stats_fn(code, settings):
    selection, combo = code.split(" | ", 1)
    sharpe = 3.0 + (2.5 if "combo_a" in combo else 0) + (1.0 if "prod_correlation" in selection else 0)
    return {"sharpe": sharpe, "fitness": sharpe * 0.9, "turnover": 0.2}


@pytest.fixture
def world(make_client, tmp_path):
    conn = db.connect(tmp_path / "brain.db")
    with db.Transaction(conn):
        alphas = [{"id": f"R{i:03d}", "type": "REGULAR", "status": "ACTIVE", "dateSubmitted": "2026-01-01T00:00:00-05:00",
                   "settings": SETTINGS, "regular": {"code": f"rank(f{i})"},
                   "is": {"sharpe": 1.8, "fitness": 1.1, "checks": []}} for i in range(60)]
        supers = [
            {"id": "SUP1", "type": "SUPER", "status": "ACTIVE", "dateSubmitted": "2026-10-01T00:00:00-05:00",
             "settings": {**SETTINGS, "selectionHandling": "POSITIVE", "selectionLimit": 999},
             "selection": {"code": "operator_count < 8 && prod_correlation < 0.35 && own"},
             "combo": {"code": "combo_a(alpha, nlength = 250, mode = 'algo1')"},
             "is": {"sharpe": 9.0, "fitness": 8.0, "turnover": 0.18, "checks": []}},
            {"id": "SUP2", "type": "SUPER", "status": "UNSUBMITTED",
             "settings": {**SETTINGS, "selectionHandling": "POSITIVE", "selectionLimit": 999},
             "selection": {"code": "turnover < 0.2 && own"}, "combo": {"code": "1"},
             "is": {"sharpe": 4.0, "fitness": 3.0, "turnover": 0.2, "checks": []}},
        ]
        store_alphas(conn, alphas + supers, "test", NOW)
        opts = [("region", "EQUITY", "", "USA"), ("universe", "EQUITY", "USA", "TOP3000"), ("delay", "EQUITY", "USA", "1"),
                ("neutralization", "EQUITY", "USA", "STATISTICAL")]
        for option, it, region, value in opts:
            db.upsert(conn, "settings_options", _stamp({"option": option, "instrument_type": it, "region": region,
                                                        "value": value, "kind": "choice", "raw_json": "{}"}, NOW),
                      ("option", "instrument_type", "region", "value"))
    server = FakeSimServer(stats_fn)
    server.selection_fn = selection_fn
    client, adapter = make_client([LOGIN_OK], handler=server.handler, allow_simulation=True)
    return conn, client, server


def make_engine(world, clock, config=CONFIG):
    conn, client, _ = world
    engine = Engine(conn, client, config=config, ideas=[], clock=clock, sleep=clock.sleep, rng=random.Random(3),
                    echo=lambda _m: None)
    engine.regular = False
    engine.setup()
    engine.superlab.setup()
    return engine


def press(engine, clock, alpha_ids, loops=200):
    """The owner presses Check corr on these alphas; the agent measures them one at a time."""
    with db.Transaction(engine.conn):
        for a in alpha_ids:
            engine.conn.execute("INSERT OR REPLACE INTO alpha_corr(alpha_id, source, status, requested_at) "
                                "VALUES (?, 'manual', 'requested', ?)", (a, NOW))
    for _ in range(loops):
        if engine.corr.job is None and not engine.corr.waiting():
            break
        engine.corr.step()
        clock.sleep(5)


def run_steps(engine, clock, n):
    for _ in range(n):
        engine._step("run", False)
        clock.sleep(2)


def test_lab_counts_filters_simulates_and_refines(world, clock):
    conn, client, server = world
    engine = make_engine(world, clock)
    run_steps(engine, clock, 120)

    statuses = dict(conn.execute("SELECT status, COUNT(*) FROM super_selections GROUP BY 1").fetchall())
    assert statuses.get("passed", 0) > 0
    # the history selections were counted first, with selection limit 999 every time
    assert conn.execute("SELECT COUNT(*) FROM super_selections WHERE source = 'history'").fetchone()[0] == 2
    assert all(c["selectionLimit"] == "999" for c in server.selection_calls)
    # every SuperAlpha simulation is a single SUPER simulation with limit 999
    assert server.payloads and all(isinstance(p, dict) and p["type"] == "SUPER" for p in server.payloads)
    assert all(p["settings"]["selectionLimit"] == 999 for p in server.payloads)
    done = conn.execute("SELECT * FROM super_candidates WHERE status = 'done'").fetchall()
    assert done and all(r["alpha_id"] for r in done)
    # good results were narrowed (mutations) and checked by the platform
    assert conn.execute("SELECT COUNT(*) FROM super_selections WHERE source = 'mutation'").fetchone()[0] > 0
    # nothing is checked automatically; pressing Check corr measures self and prod
    assert conn.execute("SELECT COUNT(*) FROM alpha_corr").fetchone()[0] == 0
    one = done[0]["alpha_id"]
    press(engine, clock, [one])
    ready = conn.execute("SELECT * FROM super_candidates WHERE alpha_id = ? AND corr_status = 'done'", (one,)).fetchone()
    # the fake platform reports self 0.3 / prod 0.4; final = score * (1 - 1.0 * max(0, 0.3 - corr_free 0.1))
    assert ready["self_corr"] == 0.3 and ready["prod_corr"] == 0.4
    assert ready["final_score"] == pytest.approx(ready["score"] * 0.8, abs=1e-3)
    # the stored alpha is a SUPER with its selection and combo
    row = conn.execute("SELECT type, selection_code, combo_code FROM alphas WHERE alpha_id = ?", (ready["alpha_id"],)).fetchone()
    assert row["type"] == "SUPER" and row["selection_code"] and row["combo_code"]
    # SuperAlpha simulations count in the daily budget
    assert engine.sims_today() >= len(done)


def test_selection_out_of_range_and_errors_are_not_simulated(world, clock):
    conn, client, server = world
    engine = make_engine(world, clock)
    lab = engine.superlab
    with db.Transaction(conn):
        a = lab.add_selection("USA", 1, "own", source="manual")
        b = lab.add_selection("USA", 1, "turnover < 0.1 && own", source="manual")
        c = lab.add_selection("USA", 1, "self_correlation << 0.3", source="manual")
        d = lab.add_selection("USA", 1, "ts_rank(turnover, 5) > 0", source="manual")
    for _ in range(3):
        lab.count_step()
    status = {r["sel_id"]: (r["status"], r["count"], r["error"]) for r in conn.execute("SELECT * FROM super_selections")}
    assert status[a][0] == "too_many" and status[a][1] == 450
    assert status[b][0] == "too_few"
    assert status[c][0] == "error" and "Unexpected" in status[c][2]
    assert status[d][0] == "error" and "ts_rank" in status[d][2]       # caught locally, never sent


def test_near_duplicate_selection_is_skipped(world, clock):
    conn, client, server = world
    engine = make_engine(world, clock)
    lab = engine.superlab
    server.selection_fn = lambda expression, params: (50, [f"A{i}" for i in range(50)])
    with db.Transaction(conn):
        first = lab.add_selection("USA", 1, "operator_count < 6 && own", source="template")
        second = lab.add_selection("USA", 1, "operator_count < 7 && own", source="template")
    for _ in range(2):
        lab.count_step()
    rows = {r["sel_id"]: r for r in conn.execute("SELECT * FROM super_selections")}
    assert rows[first]["status"] == "passed"
    assert rows[second]["status"] == "duplicate" and rows[second]["overlap"] == 1.0


def test_region_limit_and_concurrency(world, clock):
    conn, client, server = world
    engine = make_engine(world, clock)
    lab = engine.superlab
    with db.Transaction(conn):
        sel = lab.add_selection("GLB", 1, "operator_count < 8 && own", source="manual")
        sel2 = lab.add_selection("USA", 1, "operator_count < 9 && own", source="manual")
    sel_row = conn.execute("SELECT * FROM super_selections WHERE sel_id = ?", (sel,)).fetchone()
    sel_row2 = conn.execute("SELECT * FROM super_selections WHERE sel_id = ?", (sel2,)).fetchone()
    profile = lab.settings_profiles("USA", 1)[0]
    combos = [r[0] for r in conn.execute("SELECT combo_id FROM super_combos LIMIT 4")]
    with db.Transaction(conn):
        for cid in combos:
            lab.enqueue(sel_row, cid, {**profile, "region": "GLB", "universe": "MINVOL1M"}, "explore", 5)
            lab.enqueue(sel_row2, cid, profile, "explore", 1)
    lab.fill_slots()
    running = dict(conn.execute("SELECT region, COUNT(*) FROM super_candidates WHERE status = 'running' GROUP BY 1").fetchall())
    assert running.get("GLB") == 1                 # only one GLB SuperAlpha at a time
    assert sum(running.values()) == 3              # three at once in total


def test_properties_patch_selection_and_combo_descriptions(world, clock):
    conn, client, server = world
    config = {**CONFIG, "superalpha": {**CONFIG["superalpha"], "properties": True, "tags": ["alpha_vault"]}}
    engine = make_engine(world, clock, config)
    run_steps(engine, clock, 60)
    assert server.patches
    body = next(iter(server.patches.values()))
    assert set(body) == {"tags", "selection", "combo"}
    assert body["tags"] == ["alpha_vault"]
    assert len(body["selection"]["description"]) >= 100 and len(body["combo"]["description"]) >= 100


def test_guard_allows_only_descriptions_for_super_alphas():
    check_body("PATCH", json.dumps({"tags": ["x"], "selection": {"description": "a"}, "combo": {"description": "b"}}))
    with pytest.raises(WriteBlockedError):
        check_body("PATCH", json.dumps({"selection": {"description": "a", "code": "own"}}))
    with pytest.raises(WriteBlockedError):
        check_body("PATCH", json.dumps({"combo": {"code": "1"}}))
    with pytest.raises(WriteBlockedError):
        check_body("PATCH", json.dumps({"status": "ACTIVE"}))


def test_selection_helpers():
    assert selection_problem("operator_count < 8 && own") is None
    assert selection_problem("(prod_correlation < 0.4) * (1 - prod_correlation)") is None
    assert selection_problem('in(datacategories, "model") && not(own)') is None
    assert "unknown properties" in selection_problem("sharpe > 2")
    assert "not allowed" in selection_problem("rank(turnover) > 0.5")
    assert selection_problem('x = if_else(category == "PRICE_MOMENTUM", 2, 1); x * turnover') is None
    text = describe_selection("(operator_count < 8 && prod_correlation < 0.35 && own) * (1 - prod_correlation)", "USA", 1)
    assert "only my own alphas" in text and "operator count below 8" in text and "lower production correlation" in text
    assert expr_key(" a  &&\n b ") == "a&&b"


def test_lab_stays_off_until_started(world, clock):
    conn, client, server = world
    config = {**CONFIG, "superalpha": {**CONFIG["superalpha"], "start": "stop"}}
    engine = make_engine(world, clock, config)
    run_steps(engine, clock, 10)
    assert not server.selection_calls and not server.payloads
    engine.set_state("super_desired", "run")
    run_steps(engine, clock, 10)
    assert server.selection_calls


def test_out_of_range_selection_is_narrowed_or_widened(world, clock):
    from vault.agent.superalpha import scale_thresholds
    assert scale_thresholds("operator_count < 8 && prod_correlation < 0.4 && long_count > 600", 0.5) == \
        "operator_count < 4 && prod_correlation < 0.2 && long_count > 1200"
    assert scale_thresholds("operator_count<4", 0.9) == "operator_count< 3"
    assert scale_thresholds(chr(111)+"s_start_date <= \"2022-01-23\"", 0.5).endswith("\"2022-01-23\"")
    conn, client, server = world
    engine = make_engine(world, clock, {**CONFIG, "superalpha": {**CONFIG["superalpha"], "pool": "mixed"}})
    lab = engine.superlab
    server.selection_fn = lambda e, p: (60, ids_for(e, 60)) if "own" in e else (450, ids_for(e, 450))
    with db.Transaction(conn):
        sel = lab.add_selection("USA", 1, "prod_correlation < 0.4 && turnover < 0.3", source="template")
    for _ in range(4):
        lab.count_step()
    kids = conn.execute("SELECT expression, status, count FROM super_selections WHERE parent_id = ?", (sel,)).fetchall()
    assert {k["expression"] for k in kids} >= {"(prod_correlation < 0.4 && turnover < 0.3) && own"}
    assert any(k["status"] == "passed" for k in kids)


def test_focus_narrows_a_signal_until_correlation_target(world, clock):
    """A seed shares half its components with a submitted SuperAlpha (SUP1): the focus finds the filter that
    drops them (neutralization / turnover), simulates it and stops when self-correlation reaches the target."""
    conn, client, server = world
    recs = ([{"id": f"S{i}", "author": "OTHER", "settings": {"neutralization": "STATISTICAL", "decay": 0},
              "regular": {"operatorCount": 5}, "is": {"turnover": 0.1, "longCount": 900, "sharpe": 1.8}}
             for i in range(50)]
            + [{"id": f"U{i}", "author": "OTHER", "settings": {"neutralization": "CROWDING", "decay": 4},
                "regular": {"operatorCount": 9}, "is": {"turnover": 0.3, "longCount": 900, "sharpe": 1.6}}
               for i in range(50)])
    sup1 = "operator_count < 8 && prod_correlation < 0.35 && own"

    def selection_fn(expression, params):
        if expression == sup1:
            return (50, [r["id"] for r in recs[:50]])
        if 'not(neutralization == "STATISTICAL")' in expression or 'neutralization == "CROWDING"' in expression \
                or "turnover > " in expression or "operator_count > " in expression:
            return (50, recs[50:])
        return (100, recs)

    def corr_fn(alpha):
        code = (alpha.get("selection") or {}).get("code", "")
        narrowed = any(k in code for k in ('not(neutralization == "STATISTICAL")', 'neutralization == "CROWDING"',
                                            "turnover > ", "operator_count > "))
        value = 0.2 if narrowed else 0.6
        return (value, [["SUP1", value]], 0.5)

    server.selection_fn = selection_fn
    server.corr_fn = corr_fn
    config = {**CONFIG, "superalpha": {**CONFIG["superalpha"], "targets": ["USA:1"], "start": "run",
                                       "focus": {"target_corr": 0.25, "max_rounds": 3, "min_keep": 0.5}}}
    engine = make_engine(world, clock, config)
    lab = engine.superlab
    engine.set_state("super_history:USA:1", "done")          # keep the test small: no history seeding
    with db.Transaction(conn):
        lab.add_selection("USA", 1, "turnover < 0.5 && own", source="manual")
    for _ in range(40):
        lab.count_step(); lab.plan_step(); lab.fill_slots()
        for r in lab.pool.poll():
            lab.on_result(r)
        clock.sleep(2)
        if conn.execute("SELECT 1 FROM super_candidates WHERE status = 'done'").fetchone():
            break
    seed = conn.execute("SELECT cand_id FROM super_candidates WHERE status = 'done' ORDER BY cand_id LIMIT 1").fetchone()[0]
    engine.set_state("super_focus_requests", json.dumps([{"cand_id": seed, "target": 0.25}]))
    for _ in range(40):                       # the owner presses Check corr whenever variants wait for it
        run_steps(engine, clock, 4)
        waiting = [r[0] for r in conn.execute("SELECT alpha_id FROM super_candidates WHERE corr_status = 'pending' "
                                              "AND alpha_id IS NOT NULL")]
        if waiting:
            press(engine, clock, waiting)

    focus = conn.execute("SELECT * FROM super_focus").fetchone()
    assert focus["status"] == "done" and "target reached" in focus["note"], dict(focus)
    best = conn.execute("SELECT * FROM super_candidates WHERE cand_id = ?", (focus["parent_cand"],)).fetchone()
    assert best["self_corr"] == 0.2 and best["focus_id"] == focus["focus_id"]
    assert best["change_note"].startswith("Focus round 1")
    seed_row = conn.execute("SELECT * FROM super_candidates WHERE cand_id = ?", (seed,)).fetchone()
    assert seed_row["self_corr"] == 0.6 and json.loads(seed_row["corr_top_json"]) == [["SUP1", 0.6]]
    # the selection variants were derived from the component properties, not guessed
    variants = [r["expression"] for r in conn.execute("SELECT expression FROM super_selections WHERE focus_id = ?",
                                                      (focus["focus_id"],))]
    assert variants and all(v.startswith("(turnover < 0.5 && own) * (") for v in variants)


def test_focus_similarity_when_no_component_is_shared():
    from vault.agent.superfocus import clauses, similarity
    profile = [{"neut": "STATISTICAL", "turnover": 0.1, "ops": 5, "long": 900, "decay": 0}] * 20
    alike = {"id": "a", "neut": "STATISTICAL", "turnover": 0.11, "ops": 5, "long": 950, "decay": 0, "own": False}
    other = {"id": "b", "neut": "SLOW", "turnover": 0.3, "ops": 12, "long": 400, "decay": 6, "own": False}
    assert similarity(alike, profile) > 0.9 and similarity(other, profile) < 0.1
    comps = [dict(alike, id=f"a{i}") for i in range(40)] + [dict(other, id=f"b{i}") for i in range(40)]
    weights = {c["id"]: 0.5 * similarity(c, profile) for c in comps}
    found = clauses(comps, weights, 20)
    assert found and found[0][3] < 0.05          # the best filter keeps only the dissimilar half


def test_only_one_correlation_check_at_a_time(world, clock):
    """Several SuperAlphas wait for a correlation: BRAIN is asked about one, until it answers."""
    conn, client, server = world
    engine = make_engine(world, clock)
    run_steps(engine, clock, 60)
    asked = []
    original = client.session.get_adapter("https://").handler

    def handler(request):
        if "/correlations/" in request.url:
            asked.append(request.url.split("/alphas/")[1].split("/")[0])
            if len(asked) < 4:
                return (200, None, {"Retry-After": "5"})           # still computing
        return original(request)

    client.session.get_adapter("https://").handler = handler
    ids = [r[0] for r in conn.execute("SELECT alpha_id FROM super_candidates WHERE alpha_id IS NOT NULL LIMIT 3")]
    with db.Transaction(conn):
        for a in ids:
            conn.execute("INSERT OR REPLACE INTO alpha_corr(alpha_id, source, status, requested_at) VALUES (?, 'manual', "
                         "'requested', ?)", (a, NOW))
    engine.corr.job = None
    conn.execute("UPDATE super_candidates SET check_status = NULL, corr_status = NULL")
    for _ in range(12):
        engine.corr.step()
        clock.sleep(30)
    assert asked[:5] == [ids[0]] * 5           # self (polled until done) then prod of the first, before the next
    assert asked[5] == ids[1]
    assert conn.execute("SELECT status FROM alpha_corr WHERE alpha_id = ?", (ids[0],)).fetchone()[0] == "done"


def test_pool_setting_applies_to_every_selection(world, clock):
    conn, client, server = world
    engine = make_engine(world, clock)            # pool: own (the default)
    lab = engine.superlab
    with db.Transaction(conn):
        a = lab.add_selection("USA", 1, "turnover < 0.2", source="llm")
        b = lab.add_selection("USA", 1, "not(own) && turnover < 0.3", source="llm")
        c = lab.add_selection("USA", 1, "turnover < 0.4 && own", source="template")
        d = lab.add_selection("USA", 1, "not(own) && turnover < 0.5", source="manual")
    rows = {r["sel_id"]: r for r in conn.execute("SELECT * FROM super_selections")}
    assert rows[a]["expression"] == "(turnover < 0.2) * own" and rows[a]["status"] == "new"
    assert rows[b]["status"] == "error" and "pool" in rows[b]["error"]
    assert rows[c]["expression"] == "turnover < 0.4 && own"
    assert rows[d]["status"] == "new"                     # your own test selection is counted as typed
    # switching to others drops waiting selections from the own pool (not your manual one)
    engine.cfg["superalpha"] = {**engine.cfg["superalpha"], "pool": "others"}
    assert lab.enforce_pool() >= 2
    rows = {r["sel_id"]: r for r in conn.execute("SELECT * FROM super_selections")}
    assert rows[a]["status"] == "error" and rows[c]["status"] == "error" and rows[d]["status"] == "new"


def test_combo_check_and_off_switch(world, clock):
    from vault.agent.superalpha import combo_problem
    from vault.agent.simulator import failure_text
    assert combo_problem("combo_a(alpha, nlength = 250, mode = 'algo1')") is None
    assert "named" in combo_problem("combo_a(alpha, 250, 'algo1')")
    assert "reserved" in combo_problem("stats = generate_stats(alpha); returns = stats.returns; ts_ir(returns, 250)")
    assert combo_problem("stats = generate_stats(alpha); r = stats.returns; ts_ir(r, 250)") is None
    assert "self_corr" in combo_problem("p = combo_a(alpha); c = reduce_avg(self_corr(alpha, 120)); p * (1 - c)")
    # BRAIN's failure body: message with its location, or nothing at all (then the body itself is kept)
    msg, detail = failure_text({"status": "ERROR", "message": "Unexpected character", "location": {"property": "combo", "line": 2}})
    assert msg == "Unexpected character [combo line 2]" and "ERROR" in detail
    msg, detail = failure_text({"status": "FAIL", "progress": 1.0, "id": "S1"})
    assert msg == "simulation status FAIL" and '"progress": 1.0' in detail

    conn, client, server = world
    engine = make_engine(world, clock)
    lab = engine.superlab
    with db.Transaction(conn):
        sel = lab.add_selection("USA", 1, "operator_count < 8 && own", source="manual")
        conn.execute("INSERT INTO super_combos(expression, expr_key, source, created_at) VALUES ('bad(alpha)', 'bad(alpha)', 'llm', ?)", (NOW,))
    bad = conn.execute("SELECT combo_id FROM super_combos WHERE expr_key = 'bad(alpha)'").fetchone()[0]
    good = conn.execute("SELECT combo_id FROM super_combos WHERE expr_key != 'bad(alpha)' LIMIT 1").fetchone()[0]
    row = conn.execute("SELECT * FROM super_selections WHERE sel_id = ?", (sel,)).fetchone()
    profile = lab.settings_profiles("USA", 1)[0]
    with db.Transaction(conn):
        for decay in (1, 2, 3):
            lab.enqueue(row, bad, {**profile, "decay": decay}, "explore", 1)
        lab._combo_error(bad, "Your simulation probably took too much resource.", sel)     # blames nobody
        lab._combo_error(bad, "Found incorrect dimension [combo line 1]", sel)
        assert conn.execute("SELECT enabled FROM super_combos WHERE combo_id = ?", (bad,)).fetchone()[0] == 1
        lab._combo_error(bad, "Found incorrect dimension [combo line 1]", sel)
    assert conn.execute("SELECT enabled, errors FROM super_combos WHERE combo_id = ?", (bad,)).fetchone()[:] == (0, 2)
    assert conn.execute("SELECT COUNT(*) FROM super_candidates WHERE combo_id = ? AND status = 'cancelled'", (bad,)).fetchone()[0] == 3
    # an error in the selection switches the selection off, not the combo
    with db.Transaction(conn):
        lab._combo_error(good, "Unknown property [selection line 1]", sel)
    assert conn.execute("SELECT status FROM super_selections WHERE sel_id = ?", (sel,)).fetchone()[0] == "error"
    assert conn.execute("SELECT enabled, errors FROM super_combos WHERE combo_id = ?", (good,)).fetchone()[:] == (1, 0)


# -- variety: one selection or one formula must not take the day --------------------------------------

def test_combo_family_and_selection_props():
    from vault.agent.superalpha import combo_family, selection_props
    a = "stats = generate_stats(alpha); p=(1+ts_mean(stats.returns,20))/(1+ts_mean(stats.returns,252)); p"
    b = "stats = generate_stats(alpha);\np=(1+ts_mean(stats.returns,40))/(1+ts_mean(stats.returns, 504)); p"
    assert combo_family(a) == combo_family(b) != combo_family("stats = generate_stats(alpha); ts_ir(stats.returns, 250)")
    assert combo_family("combo_a(alpha, nlength = 250, mode = 'algo1')") == combo_family("combo_a(alpha, nlength = 500, mode = 'algo3')")
    assert selection_props("(self_correlation< 0.1 && prod_correlation < 0.28) * not(own)") == {"self_correlation", "prod_correlation"}


def test_same_result_sets_the_combo_aside_and_a_selection_has_a_budget(world, clock):
    conn, client, server = world
    engine = make_engine(world, clock, {**CONFIG, "superalpha": {**CONFIG["superalpha"], "max_sims_per_selection": 4}})
    run_steps(engine, clock, 160)
    lab = engine.superlab

    per_selection = [r[0] for r in conn.execute("SELECT COUNT(*) FROM super_candidates WHERE status != 'cancelled' GROUP BY sel_id")]
    assert per_selection and max(per_selection) <= 4                       # however good it looks
    assert len(per_selection) >= 4                                         # so the day goes to several selections
    # combo_a with another window gave the same numbers on the same selection: counted as a repeat, not as a find
    same = conn.execute("SELECT c.*, k.twin_of FROM super_candidates c JOIN super_combos k USING (combo_id) "
                        "WHERE c.verdict = 'same_result'").fetchall()
    assert same and all("same result as candidate" in r["error"] for r in same)
    assert conn.execute("SELECT COUNT(*) FROM super_combos WHERE twin_of IS NOT NULL").fetchone()[0] > 0
    twins = {r[0] for r in conn.execute("SELECT combo_id FROM super_combos WHERE twin_of IS NOT NULL")}
    assert not conn.execute(f"SELECT 1 FROM super_candidates WHERE status = 'queued' AND combo_id IN ({', '.join(map(str, twins))})").fetchone()
    assert not set(lab.pick_combos("USA", 50)) & twins
    variety = lab.summary()["variety"]
    assert variety["selections"] >= 4 and variety["same_result"] == len(same) and variety["results"] < variety["simulated"]


def test_combos_are_drawn_one_per_family(world, clock):
    from vault.agent.superalpha import combo_family
    engine = make_engine(world, clock)
    lab, conn = engine.superlab, world[0]
    with db.Transaction(conn):       # four more ways of weighting, and three more windows of one of them
        for expression in ("stats = generate_stats(alpha);\n1 / (0.0001 + ts_std_dev(stats.returns, 250))",
                           "stats = generate_stats(alpha);\n1 / (0.05 + ts_mean(stats.turnover, 250))",
                           "stats = generate_stats(alpha);\nts_entropy(stats.returns, 250)",
                           "stats = generate_stats(alpha);\nmax(ts_ir(stats.returns, 60), 0) + 0.001",
                           "combo_a(alpha, nlength = 120, mode = 'algo1')", "combo_a(alpha, nlength = 500, mode = 'algo1')",
                           "combo_a(alpha, nlength = 250, mode = 'algo3')"):
            conn.execute("INSERT INTO super_combos(expression, expr_key, source, rationale, created_at) VALUES (?, ?, 'llm', '', ?)",
                         (expression, expr_key(expression), engine.now_iso()))
    lab.audit_families()
    picked = lab.pick_combos("USA", 8)
    families = [combo_family(conn.execute("SELECT expression FROM super_combos WHERE combo_id = ?", (c,)).fetchone()[0]) for c in picked]
    assert len(picked) == 8 and len(set(families)) == 8
    # the five combo_a(alpha, nlength, mode) lines are one family: two are kept, the rest are twins
    kept = [r[0] for r in conn.execute("SELECT expression FROM super_combos WHERE twin_of IS NULL AND enabled = 1")
            if combo_family(r[0]) == combo_family("combo_a(alpha, nlength = 250, mode = 'algo1')")]
    assert len(kept) == 2


def test_selection_least_like_the_simulated_ones_goes_first(world, clock):
    conn = world[0]
    engine = make_engine(world, clock)
    lab = engine.superlab
    done = [f"A{i}" for i in range(50)]
    with db.Transaction(conn):
        rows = [("turnover < 0.3 && own", done, 1, 5.0),                         # simulated already
                ("turnover < 0.31 && own", done[:45] + ["B1", "B2"], 0, 9.0),     # nearly the same book, high priority
                ("decay >= 4 && own", [f"C{i}" for i in range(40)], 0, 0.0),      # a different book
                ("long_count > 600 && own", done[:25] + [f"D{i}" for i in range(25)], 0, 0.0)]
        for expression, ids, sims, priority in rows:
            conn.execute("INSERT INTO super_selections(region, delay, handling, expression, expr_key, source, status, count, "
                         "ids_json, sims, priority, created_at) VALUES ('USA', 1, 'POSITIVE', ?, ?, 'template', 'passed', ?, ?, ?, ?, ?)",
                         (expression, expr_key(expression), len(ids), json.dumps(ids), sims, priority, NOW))
    order = [r["expression"] for r in lab.next_selections("USA", 1, 3)]
    assert order == ["decay >= 4 && own", "long_count > 600 && own", "turnover < 0.31 && own"]


def test_only_selected_neutralizations_and_each_gets_its_turn(world, clock):
    conn = world[0]
    with db.Transaction(conn):
        for value in ("SLOW", "FAST", "MARKET"):
            db.upsert(conn, "settings_options", _stamp({"option": "neutralization", "instrument_type": "EQUITY", "region": "USA",
                                                        "value": value, "kind": "choice", "raw_json": "{}"}, NOW),
                      ("option", "instrument_type", "region", "value"))
    cfg = {**CONFIG, "simulation": {**CONFIG["simulation"], "neutralizations": ["MARKET", "NOT_HERE"]},
           "superalpha": {**CONFIG["superalpha"], "neutralizations": ["SLOW", "FAST", "CROWDING"]}}
    engine = make_engine(world, clock, cfg)
    run_steps(engine, clock, 100)
    used = dict(conn.execute("SELECT json_extract(settings_json, '$.neutralization'), COUNT(*) FROM super_candidates "
                             "WHERE status != 'cancelled' GROUP BY 1").fetchall())
    assert set(used) == {"SLOW", "FAST"}                                   # CROWDING is not offered in this region
    # each gets its turn: about half each (follow-ups of a good result keep its settings, so not exactly half)
    assert abs(used["SLOW"] - used["FAST"]) <= max(2, 0.1 * min(used.values())), used

    # the regular agent: a candidate planned with another neutralization gets a selected one
    assert engine.allowed_neutralizations("USA") == ["MARKET"]
    assert engine.with_allowed_neutralization({**SETTINGS, "neutralization": "SUBINDUSTRY"}, "USA")["neutralization"] == "MARKET"
    assert engine.with_allowed_neutralization({**SETTINGS, "neutralization": "MARKET"}, "USA")["neutralization"] == "MARKET"
    engine.cfg = {**engine.cfg, "simulation": {**engine.cfg["simulation"], "neutralizations": []}}                   # nothing ticked: no restriction
    assert engine.with_allowed_neutralization({**SETTINGS, "neutralization": "SUBINDUSTRY"}, "USA")["neutralization"] == "SUBINDUSTRY"

    # unticking one on the dashboard cancels what is queued with it
    with db.Transaction(conn):
        conn.execute("UPDATE super_candidates SET status = 'queued' WHERE cand_id IN (SELECT cand_id FROM super_candidates "
                     "WHERE json_extract(settings_json, '$.neutralization') = 'FAST' LIMIT 2)")
    engine.cfg = {**engine.cfg, "superalpha": {**engine.cfg["superalpha"], "neutralizations": ["SLOW"]}}
    assert engine.superlab.enforce_neutralizations() >= 2
    assert not conn.execute("SELECT 1 FROM super_candidates WHERE status = 'queued' "
                            "AND json_extract(settings_json, '$.neutralization') != 'SLOW'").fetchone()


def test_dashboard_saves_the_neutralization_choice(world, tmp_path):
    from dataclasses import replace

    from conftest import test_settings
    from vault.agent.settings import get_path, load_agent_config
    from vault.dashboard.server import Api

    conn = world[0]
    with db.Transaction(conn):
        for value in ("SLOW", "MARKET"):
            db.upsert(conn, "settings_options", _stamp({"option": "neutralization", "instrument_type": "EQUITY", "region": "USA",
                                                        "value": value, "kind": "choice", "raw_json": "{}"}, NOW),
                      ("option", "instrument_type", "region", "value"))
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "agent.yaml").write_text("research: {}\n", encoding="utf-8")
    base = test_settings()
    api = Api(replace(base, root=tmp_path, auth=replace(base.auth, session_file=str(tmp_path / "none.json"))))
    api.conn = lambda: db.connect(tmp_path / "brain.db")

    offered = api.focus_view(conn)["neutralizations"]
    assert {n["id"] for n in offered} == {"STATISTICAL", "SLOW", "MARKET"} and offered[0]["id"] == "STATISTICAL"   # most used first
    assert api.save_focus({"targets": "auto", "categories": [], "neutralizations": ["slow", "MARKET"]})["ok"]
    assert get_path(load_agent_config(conn, tmp_path), "simulation.neutralizations") == ["MARKET", "SLOW"]
    with pytest.raises(ValueError, match="Unknown neutralization"):
        api.save_focus({"targets": "auto", "categories": [], "neutralizations": ["SIDEWAYS"]})
    assert api.save_super_scope({"targets": "auto", "pool": "own", "neutralizations": ["SLOW"]})["ok"]
    assert get_path(load_agent_config(conn, tmp_path), "superalpha.neutralizations") == ["SLOW"]
    assert not api.save_super_scope({"targets": "auto", "neutralizations": ["SIDEWAYS"]})["ok"]
    assert api.save_super_scope({"targets": "auto", "neutralizations": []})["ok"]                 # nothing ticked: no restriction
    assert get_path(load_agent_config(conn, tmp_path), "superalpha.neutralizations") == []


def test_slips_of_a_model_are_put_right_and_what_brain_refused_is_stopped_before_a_simulation():
    """Every case is an error BRAIN returned for a combo an LLM wrote in the public edition (9-11 Dec 2026:
    32 of 54 such combos were switched off after their simulations failed)."""
    from vault.agent.superalpha import combo_problem, repair_combo
    fixed = repair_combo("w = ts_mean(stats.returns, 60); combo_a(alpha, nlength = 250, mode = 'algo1') * w")
    assert fixed.startswith("stats = generate_stats(alpha);") and combo_problem(fixed) is None       # stats never defined
    assert repair_combo("combo_a(alpha=alpha, nlength=250, mode='algo1')") == "combo_a(alpha, nlength=250, mode='algo1')"
    fixed = repair_combo("stats = generate_stats(alpha); w = 1 / (ts_std_dev(stats.returns, 120) + 1e-4); w")
    assert "0.0001" in fixed and "1e-4" not in fixed and combo_problem(fixed) is None                # numbers written out
    good = "stats = generate_stats(alpha); r = stats.returns; ts_ir(r, 250)"
    assert repair_combo(good) == good                                                                # nothing to repair
    assert "reduce" in combo_problem("stats = generate_stats(alpha); w = ts_mean(stats.returns, 60); w / reduce_sum(w)")
    assert "generate_stats" in combo_problem("stats = generate_stats(alpha); s = stats; r = s.returns; ts_mean(r, 60)")
    assert "scientific" in combo_problem("stats = generate_stats(alpha); ts_mean(stats.returns, 60) + 1e-6").lower() \
        or combo_problem("stats = generate_stats(alpha); ts_mean(stats.returns, 60) + 1e-6") is not None

