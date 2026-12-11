"""The robustness check: stress tests, a verdict by rules set beforehand, and an LLM that may only be more careful."""

import json
import re

import pytest

from fake_sim import make_alpha, pnl_recordset
from test_agent import CONFIG, NOW, make_engine, world  # noqa: F401  (world is a fixture)
from vault.agent.llm import LLMQuota, LLMReply
from vault.agent.robustlab import outer, request_check, rule_verdict, sharpe_of, split_last, test as line, time_facts, wrapped
from vault.agent.settings import deep_merge
from vault.dashboard.server import Api
from vault.jobs.sync import _stamp, store_alphas
from vault.storage import db

SOLID = "ts_zscore(ts_backfill(solid, 120), 60)"
FRAGILE = "ts_zscore(ts_backfill(fragile, 120), 60)"
LAB = {"explorer": {"enabled": False}, "team": {"enabled": False}, "scheduler": {"enabled": False},
       "robustness": {"auto": {"enabled": False}, "every_seconds": 0}}
STEADY = [1.2, -0.8] * 900                  # five years, the same every day: every split of it has the same Sharpe
class FakeLLM:
    """One provider that answers what the test says. Kept here (not imported from test_team): that module is
    skipped in a copy without the region playbook, and these tests must run there too."""
    name = "fake"

    def __init__(self, answer):
        self.answer, self.prompts = answer, []

    def ask_json(self, system, prompt, schema, role="plan"):
        self.prompts.append(prompt)
        out = self.answer(prompt)
        if isinstance(out, Exception):
            raise out
        return LLMReply(out, "fake-1", 5, 10, 10)


GOOD = {"verdict": "submit", "thesis": "Analysts revise slowly, so the level keeps drifting.", "reason": "Every group holds.",
        "concerns": ["watch the turnover"], "confidence": 0.8}


# -- the pure parts ------------------------------------------------------------------------------------

def test_the_alpha_is_the_last_statement_and_wrappers_go_around_it():
    assert split_last("rank(a)") == ("", "rank(a)")
    assert split_last("x = ts_mean(a, 5); y = rank(b; c); x - y;") == ("x = ts_mean(a, 5); y = rank(b; c); ", "x - y")
    assert wrapped("x = ts_mean(a, 5); x - b", "ts_delay({x}, 2)") == "x = ts_mean(a, 5); ts_delay(x - b, 2)"
    assert outer("rank(ts_mean(a, 5))") == "rank" and outer("a = b; rank(a)") == "rank"
    assert outer("rank(a) - rank(b)") is None and outer("a - b") is None


def test_what_the_daily_pnl_says_about_time():
    days = pnl_recordset("x", like=STEADY)["records"]
    steady = {d: STEADY[i] for i, (d, _) in enumerate(days)}
    facts = time_facts(steady, 2)
    assert facts["n_years"] == 5 and facts["losing_years"] == [] and facts["best_year_share"] < 0.25
    assert facts["first_half"] == facts["second_half"] and facts["self_os"] == pytest.approx(facts["self_is"], abs=0.05)
    # one year carries everything, and the last two years lose
    wonder = {d: (3.0 if d[:4] == "2026" else -0.2) + (0.5 if i % 2 else -0.5) for i, (d, _) in enumerate(days)}
    facts = time_facts(wonder, 2)
    assert facts["best_year"] == "2026" and facts["best_year_share"] > 1 and facts["sharpe_without_best"] < 0
    assert facts["losing_in_a_row"] == 3 and facts["self_os"] < 0 < facts["self_is"]
    assert time_facts({d: 0.1 for d, _ in days[:100]}, 2) == {} and sharpe_of([1.0] * 30) is None


def test_the_rules_decide_before_anyone_reads_the_result():
    def card(*failed, passes=8):
        return [line(f"p{i}", "metrics", f"p{i}", "pass") for i in range(passes)] + [line(k, g, k, "fail") for k, g in failed]
    assert rule_verdict(card())[0] == "submit"
    assert rule_verdict(card(("rank", "distribution")))[0] == "hold"                       # one failure is information
    assert rule_verdict(card(("rank", "distribution"), ("sign", "distribution")))[0] == "hold"   # two in the same group
    verdict, why = rule_verdict(card(("rank", "distribution"), ("lag1", "lag")))             # a pattern is a verdict
    assert verdict == "drop" and "Weights" in why and "Delay and lag" in why
    assert rule_verdict(card(passes=3))[0] == "hold"                                        # too little evidence
    assert rule_verdict(card(("a", "time"), ("b", "lag")), drop_groups=3)[0] == "hold"


# -- the lab in the agent ------------------------------------------------------------------------------

def lab_stats(expr, settings):
    """solid: holds everywhere. fragile: dies when ranked and with one day of lag."""
    lag = re.match(r"ts_delay\(.*, (\d+)\)$", expr)
    if "fragile" in expr:
        sharpe = 0.6 if expr.startswith("rank(") else 0.3 if lag else 2.0
        return {"sharpe": sharpe, "fitness": 1.3, "turnover": 0.12, "margin": 0.0012}
    if "solid" not in expr:
        return {"sharpe": 0.1, "fitness": 0.02}
    sharpe = 2.0
    if expr.startswith("rank("):
        sharpe = 1.6
    elif expr.startswith("sign("):
        sharpe = 1.1
    elif lag:
        sharpe = {1: 1.8, 2: 1.6, 5: 1.3, 10: 1.0}[int(lag.group(1))]
    elif settings["region"] == "EUR":
        sharpe = 1.1
    elif settings["delay"] == 0:
        sharpe = 2.2
    elif settings["universe"] != "TOP3000":
        sharpe = {"TOP1000": 1.5, "TOP500": 1.2}[settings["universe"]]
    elif (settings["decay"], settings["neutralization"], settings["truncation"]) != (4, "SUBINDUSTRY", 0.08) or ", 60)" not in expr:
        sharpe = 1.8
    return {"sharpe": sharpe, "fitness": 1.3, "turnover": 0.12, "margin": 0.0012}


def lab(world, clock, answer=GOOD, extra=None):
    """The USA world with what the tests need: more universes, delay 0, a second region, two more operators."""
    conn, _, server, _ = world
    server.stats_fn = lab_stats
    with db.Transaction(conn):
        for name in ("sign", "ts_delay"):
            db.upsert(conn, "operators", _stamp({"name": name, "raw_json": "{}"}, NOW), ("name",))
        opts = [("universe", "USA", "TOP1000"), ("universe", "USA", "TOP500"), ("delay", "USA", "0"), ("neutralization", "USA", "INDUSTRY"),
                ("neutralization", "USA", "SECTOR"), ("region", "", "EUR"), ("universe", "EUR", "TOP2500"), ("delay", "EUR", "1"),
                ("neutralization", "EUR", "SUBINDUSTRY")]
        for option, region, value in opts:
            db.upsert(conn, "settings_options", _stamp({"option": option, "instrument_type": "EQUITY", "region": region, "value": value,
                                                        "kind": "choice", "raw_json": "{}"}, NOW), ("option", "instrument_type", "region", "value"))
        places = [("USA", 1, "TOP3000"), ("USA", 1, "TOP1000"), ("USA", 1, "TOP500"), ("USA", 0, "TOP3000"), ("EUR", 1, "TOP2500")]
        for region, delay, universe in places:
            for field_id in ("solid", "fragile"):
                db.upsert(conn, "datafields", _stamp({"field_id": field_id, "instrument_type": "EQUITY", "region": region, "delay": delay,
                                                      "universe": universe, "dataset_id": "ds1", "type": "MATRIX", "coverage": 0.9,
                                                      "category_id": "model"}, NOW),
                          ("field_id", "instrument_type", "region", "delay", "universe"))
    engine = make_engine(world, clock, config=deep_merge(deep_merge(CONFIG, LAB), extra or {}), ideas=[])
    engine.setup()
    engine.team.llm = FakeLLM(answer if callable(answer) else (lambda prompt: answer))
    return engine


def finalist(engine, server, alpha_id, expression, stage="explore", verdict="ready", sharpe=2.0, pnl=STEADY):
    """An alpha the agent simulated earlier and that passed: on the platform, in the vault and among the candidates."""
    conn, settings = engine.conn, {**engine.targets[0].settings, "decay": 4, "neutralization": "SUBINDUSTRY"}
    alpha = make_alpha(alpha_id, {"regular": expression, "settings": settings},
                       {"sharpe": sharpe, "fitness": 1.3, "turnover": 0.12, "margin": 0.0012})
    server.alphas[alpha_id] = alpha
    server.pnl[alpha_id] = pnl_recordset(alpha_id, like=pnl)
    with db.Transaction(conn):
        store_alphas(conn, [alpha], "test", NOW)
        conn.execute(
            "INSERT INTO agent_candidates(sig, stage, status, verdict, alpha_id, expression, settings_json, region, delay, universe, "
            "field_id, dataset_id, sharpe, fitness, turnover, margin, score, fails, created_at, finished_at, lane, round) "
            "VALUES (?, ?, 'done', ?, ?, ?, ?, 'USA', 1, 'TOP3000', ?, 'ds1', ?, 1.3, 0.12, 0.0012, 1.2, '', ?, ?, ?, 0)",
            (f"sig-{alpha_id}", stage, verdict, alpha_id, expression, json.dumps(settings), "solid" if "solid" in expression else "fragile",
             sharpe, NOW, NOW, stage))
    return conn.execute("SELECT * FROM agent_candidates WHERE alpha_id = ?", (alpha_id,)).fetchone()


def run(engine, clock, loops=200):
    """Loop until no check is open; the LLM's thread is waited for."""
    for _ in range(loops):
        engine._step("run", False)
        task = engine.robustlab.task
        if task is not None:
            try:
                task["future"].result(timeout=10)
            except Exception:
                pass
        clock.sleep(3)
        if not engine.conn.execute("SELECT 1 FROM robust_checks WHERE status IN ('requested', 'testing', 'judging')").fetchone() \
                and engine.robustlab.task is None:
            break
    return [dict(r) for r in engine.conn.execute("SELECT * FROM robust_checks ORDER BY check_id")]


def card(row):
    return {t["key"]: t for t in json.loads(row["tests_json"])}


def ask(engine, alpha_id, source="manual"):
    with db.Transaction(engine.conn):
        return request_check(engine.conn, alpha_id, source, NOW)


def test_a_solid_alpha_is_tested_ahead_of_everything_and_the_llm_agrees(world, clock):
    conn, _, server, _ = world
    engine = lab(world, clock)
    finalist(engine, server, "SOLID1", SOLID)
    days = [d for d, _ in server.pnl["SOLID1"]["records"]]
    server.turnover["SOLID1"] = {"schema": {"properties": [{"name": "date"}, {"name": "turnover"}]}, "records": [[d, 0.12] for d in days]}
    with db.Transaction(conn):       # other work that was queued long before, with a high priority of its own
        for n in range(6):
            assert engine.enqueue(f"ts_zscore(ts_backfill(dull1, 120), {40 + n})", engine.targets[0].settings, stage="expand",
                                  idea_id="other", target=engine.targets[0], priority=500)
    assert ask(engine, "SOLID1") and not ask(engine, "SOLID1")           # one check of an alpha at a time
    rows = run(engine, clock)
    assert len(rows) == 1 and rows[0]["status"] == "done"
    row, tests = rows[0], card(rows[0])
    # every test simulation was sent before the first of the other work
    sent = [p["regular"] for body in server.payloads for p in (body if isinstance(body, list) else [body])]
    first_other = min(i for i, e in enumerate(sent) if "dull1" in e)
    checks = [i for i, e in enumerate(sent) if "solid" in e]
    assert len(checks) >= 14 and max(checks) < first_other
    assert conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE lane = 'check' AND status = 'done'").fetchone()[0] == len(checks)
    # the scorecard
    assert tests["rank"]["status"] == "pass" and tests["rank"]["value"] == 0.8 and tests["sign"]["status"] == "pass"
    assert tests["lag1"]["status"] == "pass" and tests["lag10"]["status"] == "info" and "2.00 -> 1.80 -> 1.60" in tests["lag_curve"]["detail"]
    assert tests["delay"]["status"] == "pass" and tests["region"]["status"] == "pass" and "EUR" in tests["region"]["name"]
    assert tests["universe:TOP1000"]["status"] == "pass" and tests["universe:TOP500"]["status"] == "pass"     # 0.75 x sqrt(1000/3000) x 2 = 0.87
    assert tests["plateau"]["status"] == "pass" and tests["param:neutralization INDUSTRY"]["status"] == "pass"
    assert tests["param:truncation 0.04"]["status"] == "pass" and tests["param:windows x0.7"]["status"] == "pass"
    assert tests["checks"]["status"] == "pass" and tests["losing_years"]["status"] == "pass" and tests["best_year"]["status"] == "pass"
    assert tests["halves"]["status"] == "pass" and tests["self_os"]["status"] == "pass" and tests["self_os_turnover"]["status"] == "pass"
    assert tests["turnover"]["status"] == "pass" and tests["correlation"]["status"] == "skip"       # never checked by itself
    assert not any(t["status"] == "fail" for t in tests.values())
    # the verdicts
    assert (row["rule_verdict"], row["llm_verdict"], row["verdict"]) == ("submit", "submit", "submit")
    said = json.loads(row["llm_json"])
    assert said["thesis"].startswith("Analysts") and said["saw_formula"] and said["concerns"] == ["watch the turnover"]
    prompt = engine.team.llm.prompts[0]
    assert SOLID in prompt and "Rule verdict: SUBMIT" in prompt and "pass | Rank test" in prompt     # the agent's own formula may be shown
    assert conn.execute("SELECT COUNT(*) FROM llm_calls WHERE purpose = 'robust:verdict' AND ok = 1").fetchone()[0] == 1
    assert "robustness verdict for SOLID1: SUBMIT" in conn.execute(
        "SELECT message FROM agent_events WHERE message LIKE 'robustness verdict%'").fetchone()[0]
    # nothing was submitted, and nothing but simulations and reads went to the platform
    paths = set(world[3].paths())
    assert all(p.startswith("GET ") or p in ("POST /simulations", "POST /authentication") for p in paths)
    assert "GET /alphas/SOLID1/recordsets/pnl" in paths and "GET /alphas/SOLID1/recordsets/turnover" in paths
    assert not any("correlations" in p or p.endswith("/check") for p in paths)       # correlation only when I press the button


def test_a_pattern_of_failures_is_a_drop_and_the_llm_cannot_talk_it_up(world, clock):
    conn, _, server, _ = world
    engine = lab(world, clock)            # the LLM says submit
    finalist(engine, server, "FRAG1", FRAGILE)
    ask(engine, "FRAG1")
    row = run(engine, clock)[0]
    tests = card(row)
    assert tests["rank"]["status"] == "fail" and tests["lag1"]["status"] == "fail" and "cliff" in tests["lag1"]["detail"]
    assert (row["rule_verdict"], row["llm_verdict"], row["verdict"]) == ("drop", "submit", "drop")
    assert "pattern of failures" in row["summary"]


@pytest.mark.parametrize("said, thesis, final", [("hold", "x", "hold"), ("drop", "x", "drop"), ("submit", "", "hold"), ("nonsense", "x", "submit")])
def test_the_llm_may_be_more_careful_than_the_rules(world, clock, said, thesis, final):
    conn, _, server, _ = world
    engine = lab(world, clock, answer={"verdict": said, "thesis": thesis, "reason": "because"})
    finalist(engine, server, "SOLID1", SOLID)
    ask(engine, "SOLID1")
    row = run(engine, clock)[0]
    assert row["rule_verdict"] == "submit" and row["verdict"] == final      # no thesis for a formula it saw = not submit


def test_my_own_formula_goes_only_to_a_provider_that_may_see_it(world, clock):
    conn, _, server, _ = world
    engine = lab(world, clock, answer={"verdict": "submit", "reason": "the numbers hold"})
    engine.team.chain("coach")                       # builds the chain; a free third-party service from here on
    engine.team.llm.share_track_record = False
    finalist(engine, server, "MINE1", SOLID, stage="style")              # written in my style: mine
    ask(engine, "MINE1")
    row = run(engine, clock)[0]
    assert SOLID not in engine.team.llm.prompts[0] and "solid" not in engine.team.llm.prompts[0]
    assert row["verdict"] == "submit" and json.loads(row["llm_json"])["saw_formula"] is False    # judged on the numbers alone
    engine.team.llm.share_track_record = True
    Api_action(engine, {"again": row["check_id"]})
    row = run(engine, clock)[0]
    assert SOLID in engine.team.llm.prompts[-1] and row["verdict"] == "hold"                      # it saw the formula and gave no thesis


def Api_action(engine, body):
    """What the dashboard does, on the engine's own database."""
    class S:
        db_path = engine.conn.execute("PRAGMA database_list").fetchone()[2]
        root = None
    api = Api.__new__(Api)
    api.settings = S()
    api.heartbeat = lambda conn: {"alive": True}
    return api.robust_action(body)


def test_without_a_provider_the_rule_verdict_stands_and_the_loop_never_waits(world, clock):
    conn, _, server, _ = world
    state = {"down": True}
    engine = lab(world, clock, answer=lambda prompt: LLMQuota("limit reached", 120) if state["down"] else GOOD,
                 extra={"robustness": {"llm": {"wait_minutes": 5}}})
    finalist(engine, server, "SOLID1", SOLID)
    ask(engine, "SOLID1")
    row = run(engine, clock)[0]
    assert row["status"] == "done" and row["verdict"] == "submit" and row["llm_verdict"] is None
    assert "the rule verdict stands" in row["note"]
    assert conn.execute("SELECT COUNT(*) FROM llm_calls WHERE purpose = 'robust:verdict' AND ok = 0").fetchone()[0] >= 1
    state["down"] = False                      # the provider is back: I ask again from the tab
    clock.sleep(1200)
    assert Api_action(engine, {"again": row["check_id"]})["ok"]
    row = run(engine, clock)[0]
    assert row["llm_verdict"] == "submit" and row["note"] is None


def test_finalists_enter_by_themselves_the_best_first_and_within_the_daily_number(world, clock):
    conn, _, server, _ = world
    engine = lab(world, clock, extra={"robustness": {"auto": {"enabled": True, "min_sharpe": 1.7, "per_day": 2, "every_seconds": 0},
                                                     "max_sims": 0}})
    finalist(engine, server, "A1", SOLID, sharpe=2.0)
    finalist(engine, server, "A2", FRAGILE, sharpe=1.9, verdict="checking")
    finalist(engine, server, "A3", SOLID.replace("60)", "61)"), sharpe=1.5)                    # under my Sharpe
    finalist(engine, server, "A4", SOLID.replace("60)", "62)"), sharpe=2.4, verdict="promising")    # not a finalist
    finalist(engine, server, "A5", SOLID.replace("60)", "63)"), sharpe=2.1, verdict="unverified")   # over today's number
    rows = run(engine, clock)
    assert [(r["alpha_id"], r["source"]) for r in rows] == [("A1", "auto"), ("A5", "auto")]     # ready first, then by Sharpe
    # with no simulations allowed the time tests and the metrics still run; too few tests to say submit
    assert all(r["status"] == "done" and r["rule_verdict"] in ("hold", "submit") for r in rows)
    assert server.posted == 0 and all(p.get("skip") for p in json.loads(rows[0]["plan_json"]))
    clock.sleep(120)
    assert engine.robustlab.auto_intake() == 0                                                   # the day's number is used


def test_an_alpha_i_made_by_hand_is_read_once_and_checked(world, clock):
    conn, _, server, _ = world
    engine = lab(world, clock)
    settings = {**engine.targets[0].settings, "decay": 4, "neutralization": "SUBINDUSTRY"}
    server.alphas["HAND0001"] = make_alpha("HAND0001", {"regular": SOLID, "settings": settings}, {"sharpe": 2.0, "fitness": 1.3, "turnover": 0.12})
    server.pnl["HAND0001"] = pnl_recordset("HAND0001", like=STEADY)
    out = Api_action(engine, {"check": "please check HAND0001 and Nope9999 thanks"})
    assert out["ok"] and "2 alpha(s) will be checked" in out["message"]         # ordinary words are not taken for ids
    rows = {r["alpha_id"]: r for r in run(engine, clock)}
    assert rows["Nope9999"]["status"] == "failed" and "not found" in rows["Nope9999"]["note"]
    hand = rows["HAND0001"]
    assert hand["status"] == "done" and hand["cand_id"] is None and hand["rule_verdict"] == "submit"
    assert conn.execute("SELECT regular_code FROM alphas WHERE alpha_id = 'HAND0001'").fetchone()[0] == SOLID
    assert SOLID not in engine.team.llm.prompts[0] or engine.team.llm.share_track_record        # a hand-made alpha is mine
    assert Api_action(engine, {"check": "the and for"})["ok"] is False


def test_simulations_the_agent_already_has_are_not_run_again(world, clock):
    conn, _, server, _ = world
    engine = lab(world, clock)
    finalist(engine, server, "SOLID1", SOLID)
    ask(engine, "SOLID1")
    first = run(engine, clock)[0]
    posted = server.posted
    assert Api_action(engine, {"retest": first["check_id"]})["ok"]
    rows = run(engine, clock)
    assert len(rows) == 2 and rows[1]["status"] == "done" and server.posted == posted           # every test was reused
    assert all(p.get("reused") or p.get("skip") for p in json.loads(rows[1]["plan_json"]))
    assert card(rows[1])["rank"]["value"] == card(first)["rank"]["value"]


def test_my_neutralization_choice_does_not_stop_a_check_but_bounds_its_variants(world, clock):
    conn, _, server, _ = world
    engine = lab(world, clock, extra={"simulation": {"neutralizations": ["MARKET"]}})
    finalist(engine, server, "SOLID1", SOLID)          # simulated with SUBINDUSTRY before I narrowed my choice
    ask(engine, "SOLID1")
    engine.cancel_other_neutralizations()
    row = run(engine, clock)[0]
    tests = card(row)
    assert tests["rank"]["status"] == "pass" and tests["lag1"]["status"] == "pass"            # its own settings were kept
    assert tests["param:neutralization INDUSTRY"]["status"] == "skip" and "not among" in tests["param:neutralization INDUSTRY"]["detail"]
    assert not conn.execute("SELECT 1 FROM agent_candidates WHERE lane = 'check' AND error = 'neutralization not selected'").fetchone()


def test_a_cancelled_check_drops_its_waiting_simulations_and_the_tab_shows_everything(world, clock, tmp_path):
    conn, _, server, _ = world
    engine = lab(world, clock)
    finalist(engine, server, "SOLID1", SOLID)
    finalist(engine, server, "FRAG1", FRAGILE)
    ask(engine, "SOLID1")
    run(engine, clock)
    ask(engine, "FRAG1")
    engine.robustlab.step()                                   # queued, nothing sent yet
    open_row = conn.execute("SELECT * FROM robust_checks WHERE alpha_id = 'FRAG1'").fetchone()
    assert open_row["status"] == "testing"
    api = Api.__new__(Api)
    api.settings = type("S", (), {"db_path": conn.execute("PRAGMA database_list").fetchone()[2], "root": tmp_path})()
    api.heartbeat = lambda c: {"alive": True, "quota": 1000, "sims_today": 20, "robust": {"state": "idle"}}
    view = api.robust_view()
    assert view["ready"] and view["counts"]["open"] == 1 and view["counts"]["submit"] == 1 and view["counts"]["sims_waiting"] > 5
    assert api._robust_counts(conn) == {"open": 1, "submit": 1, "hold": 0, "drop": 0}        # the tab's badge and the overview tile
    done = next(r for r in view["rows"] if r["alpha_id"] == "SOLID1")
    assert done["verdict"] == "submit" and done["count"]["fail"] == 0 and done["sims"]["done"] == done["sims"]["total"]
    assert [g["key"] for g in done["groups"]][:2] == ["checks", "time"] and done["llm"]["thesis"]
    assert done["url"].endswith("/alpha/SOLID1") and done["settings"]["neutralization"] == "SUBINDUSTRY"
    waiting = next(r for r in view["rows"] if r["alpha_id"] == "FRAG1")
    assert view["rows"][0] is waiting and waiting["sims"]["done"] == 0 and {p["state"] for p in waiting["plan"]} <= {"queued", "left out"}
    assert api.robust_action({"cancel": open_row["check_id"]})["ok"]
    assert conn.execute("SELECT status, note FROM robust_checks WHERE alpha_id = 'FRAG1'").fetchone()[:] == ("failed", "cancelled by me")
    assert not conn.execute("SELECT 1 FROM agent_candidates WHERE lane = 'check' AND status = 'queued'").fetchone()
    assert api.robust_action({"cancel": open_row["check_id"]})["ok"] is False
    # the pipeline list carries the verdict next to each finalist
    ready = api.candidates("ready", 50)["rows"]
    assert {r["alpha_id"]: (r["robust"] or {}).get("verdict") for r in ready}["SOLID1"] == "submit"


def test_the_page_has_the_tab_and_talks_only_to_its_own_endpoint():
    import vault.dashboard.server as dashboard
    from pathlib import Path
    page = (Path(dashboard.__file__).parent / "index.html").read_text(encoding="utf-8")
    assert 'RC="Robustness check"' in page and '[RC]:"/api/robust"' in page and 'post("/api/robust",{check:' in page
    assert "/submit" not in page                              # no button of the page can submit an alpha


def test_on_a_day_without_finalists_a_few_of_the_best_are_checked_anyway(world, clock):
    conn, _, server, _ = world
    auto = {"enabled": True, "min_sharpe": 0, "per_day": 5, "every_seconds": 0}
    engine = lab(world, clock, extra={"robustness": {"auto": auto, "max_sims": 0}})
    finalist(engine, server, "N1", SOLID, sharpe=1.4, verdict="promising")
    finalist(engine, server, "N2", SOLID.replace("60)", "61)"), sharpe=1.6, verdict="passing")
    finalist(engine, server, "N3", SOLID.replace("60)", "62)"), sharpe=0.7, verdict="promising")      # under the floor
    finalist(engine, server, "N4", SOLID.replace("60)", "63)"), sharpe=1.9, verdict="weak")           # not a near-finalist
    mine = make_alpha("OWN1", {"regular": SOLID.replace("60)", "64)"), "settings": {**engine.targets[0].settings}},
                      {"sharpe": 1.9, "fitness": 1.3, "turnover": 0.12})
    mine["is"]["checks"] = [c for c in mine["is"]["checks"] if c["result"] == "PASS"]
    failing = make_alpha("OWN2", {"regular": SOLID.replace("60)", "65)"), "settings": {**engine.targets[0].settings}},
                         {"sharpe": 1.9, "fitness": 0.4})                                              # a failed check
    server.alphas.update(OWN1=mine, OWN2=failing)
    with db.Transaction(conn):
        store_alphas(conn, [mine, failing], "test", NOW)
    assert engine.robustlab.auto_intake() == 0                                  # auto.fill_per_day: 0 = finalists only

    engine = lab(world, clock, extra={"robustness": {"auto": {**auto, "fill_per_day": 3}, "max_sims": 0}})
    for name, verdict in (("N1", "promising"), ("N2", "passing")):
        assert conn.execute("SELECT verdict FROM agent_candidates WHERE alpha_id = ?", (name,)).fetchone()[0] == verdict
    assert engine.robustlab.auto_intake() == 3
    # the agent's near-finalists by Sharpe, then my own alpha without a failed check
    assert [r[0] for r in conn.execute("SELECT alpha_id FROM robust_checks ORDER BY check_id")] == ["N2", "N1", "OWN1"]
    assert engine.robustlab.auto_intake() == 0                                  # three a day, and never the same alpha twice

    # a finalist comes first and uses the fill's room
    with db.Transaction(conn):
        conn.execute("DELETE FROM robust_checks")
    finalist(engine, server, "F1", SOLID.replace("60)", "66)"), sharpe=2.2)
    assert engine.robustlab.auto_intake() == 3
    assert conn.execute("SELECT alpha_id FROM robust_checks ORDER BY check_id LIMIT 1").fetchone()[0] == "F1"
    assert conn.execute("SELECT COUNT(*) FROM robust_checks WHERE alpha_id = 'OWN1'").fetchone()[0] == 0
