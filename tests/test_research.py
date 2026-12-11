import json
import random
import re

import pytest

from test_agent import CONFIG, NOW, press_check_corr, world  # noqa: F401  (fixture)
from vault.agent.engine import Engine
from vault.agent.llm import LLMNotLoggedIn, LLMReply, extract_json
from vault.agent.research import PLAN_SCHEMA, REVIEW_SCHEMA, TRIAGE_SCHEMA, exclusion_reason, shortlist_fields
from vault.agent.settings import deep_merge
from vault.jobs.sync import _stamp
from vault.storage import db

RESEARCH = deep_merge(CONFIG, {
    "mode": "research",
    "research": {"max_llm_calls_per_day": 20, "hypotheses_per_session": 6, "expressions_per_hypothesis": 8,
                 "follow_ups_per_hypothesis": 3, "max_rounds": 2, "fields_shown": 50, "max_share_per_dataset": 1.0,
                 "max_share_per_category": 1.0, "offline_fallback": False},
    "finalize": {"min_score": 1.0},
})

PLAN = {
    "dataset_view": {"mechanism": "Earnings quality is priced slowly.", "horizon": "months", "prior": 4,
                     "worth_researching": True},
    "hypotheses": [
        {"title": "Quality level vs peers", "mechanism": "Investors under-react to persistent quality.",
         "fields": [{"field_id": "good1", "kind": "model score", "measures": "earnings quality"}],
         "expected_sign": "positive", "expected_turnover": "low", "refute_if": "no spread within industries",
         "expressions": [
             {"expr": "group_neutralize(ts_backfill(good1, 120), industry)", "why": "peer relative", "neutralization": "", "decay": -1},
             {"expr": "group_neutralize(ts_backfill(good1, 120), industry) * 1", "why": "same idea", "neutralization": "", "decay": -1},
             {"expr": "ts_backfill(good1, 120)", "why": "raw level", "neutralization": "", "decay": -1},
             {"expr": "rank(gvkey_code)", "why": "bad: identifier", "neutralization": "", "decay": -1},
             {"expr": "ts_rank(vecf, 22)", "why": "bad: vector not reduced", "neutralization": "", "decay": -1},
             {"expr": "ts_rank(nonexistent_field, 5)", "why": "bad: unknown field", "neutralization": "", "decay": -1},
             {"expr": "rank(close)", "why": "bad: not this dataset", "neutralization": "", "decay": -1},
         ]},
        {"title": "Inverse signal", "mechanism": "High values mean crowding.",
         "fields": [{"field_id": "neg1", "kind": "sentiment score", "measures": "crowding"}],
         "expected_sign": "negative", "expected_turnover": "medium", "refute_if": "sign unstable",
         "expressions": [
             {"expr": "ts_zscore(ts_backfill(neg1, 120), 252)", "why": "raw", "neutralization": "", "decay": -1},
             {"expr": "-(ts_zscore(ts_backfill(neg1, 120), 252))", "why": "inverse as hypothesised", "neutralization": "", "decay": -1},
         ]},
        {"title": "Fast signal needs smoothing", "mechanism": "Information decays within days.",
         "fields": [{"field_id": "turn1", "kind": "news/event count", "measures": "event intensity"}],
         "expected_sign": "positive", "expected_turnover": "high", "refute_if": "dies after costs",
         "expressions": [{"expr": "ts_backfill(turn1, 120)", "why": "raw", "neutralization": "", "decay": -1}]},
    ],
}


class FakeLLM:
    def __init__(self, fail=None):
        self.calls = []
        self.fail = fail

    def ask_json(self, system, prompt, schema, model):
        kind = "plan" if schema is PLAN_SCHEMA else "review" if schema is REVIEW_SCHEMA else "triage"
        self.calls.append((kind, model, prompt))
        if self.fail:
            raise self.fail
        if kind == "triage":
            assert schema is TRIAGE_SCHEMA
            ids = re.findall(r"^- (\S+) \|", prompt, re.M)
            return LLMReply({"datasets": [{"dataset_id": i, "prior": 4, "mechanism": "m", "horizon": "weeks"} for i in ids]}, model, 5)
        if kind == "plan":
            return LLMReply(json.loads(json.dumps(PLAN)), model, 5, 9000, 2000)
        ids = {title: int(hyp_id) for hyp_id, title in re.findall(r"HYPOTHESIS hyp_id=(\d+): (.+)", prompt)}
        first_round = "Round 1 of" in prompt
        return LLMReply({
            "hypotheses": [
                {"hyp_id": ids["Quality level vs peers"], "status": "confirmed", "note": "consistent", "follow_ups": []},
                {"hyp_id": ids["Inverse signal"], "status": "suspect", "note": "single variant", "follow_ups": []},
                {"hyp_id": ids["Fast signal needs smoothing"], "status": "mixed" if first_round else "confirmed",
                 "note": "turnover too high" if first_round else "fixed by decay",
                 "follow_ups": [{"expr": "ts_backfill(turn1, 120)", "why": "more decay", "neutralization": "", "decay": 12}]
                 if first_round else []},
            ],
            "lessons": [{"text": "Event-count data needs decay of about two weeks before it is tradable.",
                         "tags": ["news/event count", "decay"], "confidence": 0.7}],
            "dataset_status": "continue", "summary": "Quality works versus peers; fast signal needs smoothing.",
        }, model, 5)


@pytest.fixture
def research_world(world):  # noqa: F811
    conn = world[0]
    with db.Transaction(conn):
        conn.execute("UPDATE datafields SET description = 'Model score describing ' || field_id")
        conn.execute("UPDATE datasets SET name = 'Quality model', description = 'Scores of earnings quality.'")
        extra = [("gvkey_code", "ds1", "MATRIX", "gv_key"), ("vecf", "ds1", "VECTOR", "Vector of analyst notes scores"),
                 ("close", "pv1", "MATRIX", "Daily close price")]
        for field_id, dataset_id, field_type, description in extra:
            db.upsert(conn, "datafields", _stamp({"field_id": field_id, "instrument_type": "EQUITY", "region": "USA",
                                                  "delay": 1, "universe": "TOP3000", "dataset_id": dataset_id,
                                                  "type": field_type, "coverage": 0.9, "description": description}, NOW),
                      ("field_id", "instrument_type", "region", "delay", "universe"))
        for name in ("vec_avg",):
            pass
    return world


def make(research_world, clock, llm, config=RESEARCH):
    conn, client, _, _ = research_world
    return Engine(conn, client, config=config, ideas=[], clock=clock, sleep=clock.sleep, rng=random.Random(3),
                  echo=lambda _m: None, llm=llm)


def test_field_filter():
    assert exclusion_reason("oth567_deltaprimary_gvkey_282", "gv_key") == "identifier code"
    assert exclusion_reason("unreliable_user_count", "Count of records flagged as bad users (data quality indicator)") == "data-quality flag"
    assert exclusion_reason("avg_embedding_coord_106", "Average embedding coordinate 106") == "embedding coordinate"
    assert exclusion_reason("x1", "") == "no description"
    assert exclusion_reason("eps_est_mean", "Mean analyst EPS estimate for the next fiscal year") is None


def test_shortlist_excludes_non_signals(research_world, clock):
    engine = make(research_world, clock, FakeLLM())
    engine.setup()
    ids = [f["field_id"] for f in shortlist_fields(engine.conn, engine.targets[0], "ds1", 50)]
    assert "gvkey_code" not in ids and "good1" in ids and "vecf" in ids
    mine = {f["field_id"]: f["mine"] for f in shortlist_fields(engine.conn, engine.targets[0], "ds1", 50)}
    assert mine["mine_used"] is True and mine["good1"] is False


def test_research_session_end_to_end(research_world, clock):
    conn = research_world[0]
    llm = FakeLLM()
    engine = make(research_world, clock, llm)
    engine.run(max_sims=300, stop_when_idle=True)
    press_check_corr(engine, clock)

    assert [c[0] for c in llm.calls] == ["plan", "review", "review"]
    plan_prompt = llm.calls[0][2]
    assert "good1 | MATRIX" in plan_prompt and "gvkey_code" not in plan_prompt        # filtered before the LLM sees it
    assert "*mine_used" in plan_prompt and "your alpha (USA" in plan_prompt             # my own evidence is shown

    rows = {r["expression"] + "|" + str(json.loads(r["settings_json"])["decay"]): dict(r)
            for r in conn.execute("SELECT * FROM agent_candidates")}
    assert len(rows) == 7                                                               # 4 bad expressions never simulated
    assert all(r["hyp_id"] is not None and r["stage"] == "hypothesis" for r in rows.values())

    winner = rows["group_neutralize(ts_backfill(good1, 120), industry)|4"]
    clone = rows["group_neutralize(ts_backfill(good1, 120), industry) * 1|4"]
    assert {winner["verdict"], clone["verdict"]} == {"ready", "sibling"}                # one finalist per hypothesis
    assert rows["ts_zscore(ts_backfill(neg1, 120), 252)|4"]["verdict"] == "promising"   # negative result: no auto flip
    assert rows["-(ts_zscore(ts_backfill(neg1, 120), 252))|4"]["verdict"] == "vetoed"   # reviewer called it suspect
    assert rows["ts_backfill(turn1, 120)|4"]["verdict"] == "promising"
    assert rows["ts_backfill(turn1, 120)|12"]["verdict"] == "ready"                     # reviewer's targeted follow-up

    session = dict(conn.execute("SELECT * FROM research_sessions").fetchone())
    assert session["status"] == "done" and session["round"] == 2 and "track record" in session["why"]
    statuses = dict(conn.execute("SELECT title, status FROM hypotheses").fetchall())
    assert statuses == {"Quality level vs peers": "confirmed", "Inverse signal": "suspect",
                        "Fast signal needs smoothing": "confirmed"}
    assert tuple(conn.execute("SELECT COUNT(*), MAX(category) FROM lessons").fetchone()) == (1, "model")   # same lesson twice is stored once
    assert conn.execute("SELECT COUNT(*) FROM llm_calls WHERE ok = 1").fetchone()[0] == 3
    assert conn.execute("SELECT kind FROM field_cards WHERE field_id = 'good1'").fetchone()[0] == "model score"
    assert "Round 2 of" in llm.calls[2][2]


def test_lessons_and_history_reach_the_next_plan(research_world, clock):
    conn = research_world[0]
    make(research_world, clock, FakeLLM()).run(max_sims=300, stop_when_idle=True)
    llm = FakeLLM()
    engine = make(research_world, clock, llm, deep_merge(RESEARCH, {"research": {"sessions_per_dataset_per_day": 2}}))
    engine.run(max_sims=20, stop_when_idle=True)
    prompt = next(p for kind, _, p in llm.calls if kind == "plan")
    assert "LESSONS FROM EARLIER RESEARCH" in prompt and "needs decay of about two weeks" in prompt
    assert "ALREADY TESTED ON THIS DATASET" in prompt and "Quality level vs peers -> confirmed" in prompt


def test_llm_not_logged_in_pauses_research_without_simulating(research_world, clock):
    conn = research_world[0]
    engine = make(research_world, clock, FakeLLM(fail=LLMNotLoggedIn("Claude CLI is not logged in. Run `vault llm login` once.")))
    loops = {"n": 0}

    def sleep(seconds):
        loops["n"] += 1
        clock.sleep(seconds)
        if loops["n"] >= 6:
            engine.set_state("desired", "stop")

    engine.sleep = sleep
    engine.run()
    assert engine.submitted == 0 and conn.execute("SELECT COUNT(*) FROM agent_candidates").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM agent_events WHERE message LIKE '%vault llm login%'").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM llm_calls WHERE ok = 0").fetchone()[0] >= 1


def test_daily_llm_budget_is_respected(research_world, clock):
    conn = research_world[0]
    llm = FakeLLM()
    engine = make(research_world, clock, llm, deep_merge(RESEARCH, {"research": {"max_llm_calls_per_day": 1}}))
    loops = {"n": 0}

    def sleep(seconds):
        loops["n"] += 1
        clock.sleep(seconds)
        if loops["n"] >= 40:
            engine.set_state("desired", "stop")

    engine.sleep = sleep
    engine.run()
    assert [c[0] for c in llm.calls] == ["plan"]                       # no review call: budget used
    assert conn.execute("SELECT status FROM research_sessions").fetchone()[0] == "running"
    assert conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE verdict IN ('passing', 'ready')").fetchone()[0] == 0


def test_template_candidates_are_cancelled_in_research_mode(research_world, clock):
    conn = research_world[0]
    conn.execute("INSERT INTO agent_candidates(sig, stage, status, expression, settings_json, region, delay, universe, created_at) "
                 "VALUES ('old', 'probe', 'queued', 'rank(dull1)', '{}', 'USA', 1, 'TOP3000', ?)", (NOW,))
    engine = make(research_world, clock, FakeLLM())
    engine.run(max_sims=300, stop_when_idle=True)
    press_check_corr(engine, clock)
    assert conn.execute("SELECT status FROM agent_candidates WHERE sig = 'old'").fetchone()[0] == "cancelled"


def test_extract_json():
    assert extract_json('Here you go:\n```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('{"a": {"b": 2}} trailing') == {"a": {"b": 2}}
    with pytest.raises(Exception):
        extract_json("no json here")


# -- refused expressions: the real reason, a second chance, and what was already simulated -------------------------

BAD_PLAN = {
    "dataset_view": PLAN["dataset_view"],
    "hypotheses": [
        {**{k: v for k, v in PLAN["hypotheses"][0].items() if k != "expressions"}, "expressions": [
            {"expr": "negate(ts_backfill(good1, 120))", "why": "inverse", "neutralization": "", "decay": -1},
            {"expr": "ts_rank(nonexistent_field, 5)", "why": "bad: unknown field", "neutralization": "", "decay": -1},
            {"expr": "rank(close)", "why": "bad: not this dataset", "neutralization": "", "decay": -1}]},
        {**{k: v for k, v in PLAN["hypotheses"][1].items() if k != "expressions"}, "expressions": [
            {"expr": "ts_rank(vecf, 22)", "why": "bad: vector not reduced", "neutralization": "", "decay": -1}]},
    ],
}


class RepairLLM(FakeLLM):
    """Plans badly, repairs when told why, and closes every hypothesis at the review."""

    def __init__(self, plan=BAD_PLAN, repair_fails=None):
        super().__init__()
        self.plan, self.repair_fails = plan, repair_fails

    def ask_json(self, system, prompt, schema, model):
        from vault.agent.research import REPAIR_SCHEMA
        if schema is REPAIR_SCHEMA:
            self.calls.append(("repair", model, prompt))
            if self.repair_fails:
                raise self.repair_fails
            return LLMReply({"expressions": [
                {"hypothesis": 2, "expr": "ts_zscore(ts_backfill(neg1, 120), 252)", "why": "the field of the hypothesis", "neutralization": "", "decay": -1},
                {"hypothesis": 1, "expr": "ts_rank(ts_backfill(good1, 120), 22)", "why": "another construction", "neutralization": "", "decay": -1},
                {"hypothesis": 9, "expr": "rank(ts_backfill(good1, 120))", "why": "no such hypothesis", "neutralization": "", "decay": -1},
                {"hypothesis": 1, "expr": "rank(close)", "why": "still not this dataset", "neutralization": "", "decay": -1}]}, model, 5)
        if schema is PLAN_SCHEMA:
            self.calls.append(("plan", model, prompt))
            return LLMReply(json.loads(json.dumps(self.plan)), model, 5)
        if schema is REVIEW_SCHEMA:
            self.calls.append(("review", model, prompt))
            ids = re.findall(r"HYPOTHESIS hyp_id=(\d+):", prompt)
            return LLMReply({"hypotheses": [{"hyp_id": int(i), "status": "refuted", "note": "nothing", "follow_ups": []} for i in ids],
                             "lessons": [], "dataset_status": "exhausted", "summary": "nothing here"}, model, 5)
        return super().ask_json(system, prompt, schema, model)


def with_reverse(research_world):
    conn = research_world[0]
    with db.Transaction(conn):
        db.upsert(conn, "operators", _stamp({"name": "reverse", "raw_json": "{}"}, NOW), ("name",))
    return conn


def test_refused_expressions_go_back_to_the_model_once_with_the_reason(research_world, clock):
    conn = with_reverse(research_world)
    llm = RepairLLM()
    engine = make(research_world, clock, llm, deep_merge(RESEARCH, {"research": {"repair_rounds": 1}}))
    engine.run(max_sims=300, stop_when_idle=True)
    kinds = [c[0] for c in llm.calls]
    assert kinds[:2] == ["plan", "repair"] and kinds.count("repair") == 1
    prompt = llm.calls[1][2]
    assert "1 | ts_rank(nonexistent_field, 5) |" in prompt and "2 | ts_rank(vecf, 22) |" in prompt   # number, expression, why
    assert "Quality level vs peers" in prompt and "OPERATORS AVAILABLE" in prompt
    by_hyp = {}
    for title, expression in conn.execute("SELECT h.title, c.expression FROM agent_candidates c JOIN hypotheses h USING (hyp_id)"):
        by_hyp.setdefault(title, set()).add(expression)
    # negate() is BRAIN's reverse(): rewritten, not refused. The repairs joined their own hypotheses.
    assert by_hyp == {"Quality level vs peers": {"reverse(ts_backfill(good1, 120))", "ts_rank(ts_backfill(good1, 120), 22)"},
                      "Inverse signal": {"ts_zscore(ts_backfill(neg1, 120), 252)"}}
    assert conn.execute("SELECT COUNT(*) FROM hypotheses WHERE note = 'no valid expression'").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM agent_events WHERE message LIKE '%wrote replacements - 2 more%1 refused again%'").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM llm_calls WHERE purpose = 'repair' AND ok = 1").fetchone()[0] == 1


def test_without_the_setting_nothing_is_asked_twice(research_world, clock):
    conn = with_reverse(research_world)
    llm = RepairLLM()
    make(research_world, clock, llm).run(max_sims=300, stop_when_idle=True)
    assert "repair" not in [c[0] for c in llm.calls]                                   # research.repair_rounds: 0
    assert dict(conn.execute("SELECT h.title, COUNT(c.cand_id) FROM hypotheses h LEFT JOIN agent_candidates c USING (hyp_id) "
                             "GROUP BY 1")) == {"Quality level vs peers": 1, "Inverse signal": 0}


def test_a_repair_that_fails_leaves_no_session_open(research_world, clock):
    from vault.agent.llm import LLMError
    conn = with_reverse(research_world)
    only_bad = {"dataset_view": PLAN["dataset_view"], "hypotheses": [BAD_PLAN["hypotheses"][1]]}
    llm = RepairLLM(plan=only_bad, repair_fails=LLMError("no provider answered"))
    engine = make(research_world, clock, llm, deep_merge(RESEARCH, {"research": {"repair_rounds": 1}}))
    loops = {"n": 0}

    def sleep(seconds):
        loops["n"] += 1
        clock.sleep(seconds)
        if loops["n"] >= 12:
            engine.set_state("desired", "stop")

    engine.sleep = sleep
    engine.run()
    assert [c[0] for c in llm.calls][:2] == ["plan", "repair"]
    assert conn.execute("SELECT status, summary FROM research_sessions ORDER BY session_id LIMIT 1").fetchone()[:] == ("done", "nothing testable")
    assert conn.execute("SELECT status, note FROM hypotheses ORDER BY hyp_id LIMIT 1").fetchone()[:] == ("refuted", "no valid expression")


def test_the_plan_prompt_names_what_was_simulated_and_a_refusal_says_why(research_world, clock):
    conn = research_world[0]
    make(research_world, clock, FakeLLM()).run(max_sims=300, stop_when_idle=True)
    again = deep_merge(RESEARCH, {"research": {"sessions_per_dataset_per_day": 2}})
    llm = FakeLLM()
    make(research_world, clock, llm, again).run(max_sims=20, stop_when_idle=True)
    assert "EXPRESSIONS ALREADY SIMULATED" not in next(p for kind, _, p in llm.calls if kind == "plan")   # simulated_shown: 0

    llm = FakeLLM()
    engine = make(research_world, clock, llm, deep_merge(again, {"research": {"simulated_shown": 3, "sessions_per_dataset_per_day": 9}}))
    engine.run(max_sims=20, stop_when_idle=True)
    prompt = next(p for kind, _, p in llm.calls if kind == "plan")
    block = prompt.split("EXPRESSIONS ALREADY SIMULATED")[1].split("\n\n")[0]
    assert block.count("\n- ") == 3 and "-> sharpe " in block and "good1" in block + prompt

    # what the engine said is what is reported (it used to read "already simulated" whatever the reason)
    researcher, target = engine.researcher, engine.targets[0]
    hyp_id = conn.execute("SELECT MIN(hyp_id) FROM hypotheses").fetchone()[0]
    with db.Transaction(conn):
        assert researcher._queue({"expr": "ts_backfill(turn1, 120)", "decay": -1}, target, "ds1", hyp_id, 1) == "already simulated"
        long = "rank(" * 20 + "ts_backfill(dull1, 120)" + ")" * 20
        assert "too many operators" in researcher._queue({"expr": long, "decay": -1}, target, "ds1", hyp_id, 1)


def test_my_direction_goes_into_the_plan_the_review_and_the_session(research_world, clock):
    from vault.agent import directions

    conn = research_world[0]
    with db.Transaction(conn):
        did = directions.add(conn, "Low turnover alphas that hold for weeks", "2026-11-16T12:00:00+00:00")
        paused = directions.add(conn, "Something I paused for now", "2026-11-16T12:00:00+00:00")
        directions.set_status(conn, paused, "paused", "2026-11-16T12:00:00+00:00")
    llm = FakeLLM()
    engine = make(research_world, clock, llm)
    engine.run(max_sims=300, stop_when_idle=True)
    plan = next(prompt for kind, _, prompt in llm.calls if kind == "plan")
    assert "THE USER'S RESEARCH DIRECTION" in plan and "Low turnover alphas that hold for weeks" in plan
    assert "Something I paused" not in plan
    assert "Low turnover alphas that hold for weeks" in next(prompt for kind, _, prompt in llm.calls if kind == "review")
    assert conn.execute("SELECT direction_id FROM research_sessions").fetchone()[0] == did
    mine = {d["direction_id"]: d for d in directions.view(conn)}
    assert mine[did]["sessions"] == 1 and mine[did]["simulated"] > 0 and mine[paused]["sessions"] == 0
