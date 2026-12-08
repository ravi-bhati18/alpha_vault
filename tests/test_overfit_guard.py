"""Overfitting guard, offline fallback and research focus."""

import json
import random
from datetime import date, timedelta

import pytest

from test_agent import NOW, press_check_corr, world  # noqa: F401  (fixture)
from test_research import RESEARCH, FakeLLM, research_world  # noqa: F401  (fixture)
from vault.agent import guard
from vault.agent import playbook as pb
from vault.agent.engine import Engine
from vault.agent.llm import LLMNotLoggedIn, LLMReply
from vault.agent.research import PLAN_SCHEMA
from vault.agent.settings import deep_merge
from vault.jobs.sync import _stamp
from vault.storage import db

GUARDED = deep_merge(RESEARCH, {"guard": {
    "enabled": True, "min_test_sharpe": 0.5, "min_test_train_ratio": 0.4, "min_deflated_sharpe_prob": 0.9,
    "min_supporting_variants": 2, "support_min_score": 0.5, "neighbours": 2, "neighbour_keep": 0.7,
    "min_positive_year_share": 0.6, "max_top_year_share": 0.5, "min_expected_retention": 0.3, "max_operators": 10}})


# -- pure functions ----------------------------------------------------------------------------

def test_luck_test_gets_stricter_with_more_tries():
    assert guard.expected_max_sharpe(1, 10) == 0.0
    assert 0.4 < guard.expected_max_sharpe(10, 10) < guard.expected_max_sharpe(200, 10) < 1.0
    assert guard.expected_max_sharpe(50, 2) > guard.expected_max_sharpe(50, 10)        # short history: luck goes further
    assert guard.deflated_sharpe_prob(1.6, 20, 10) > 0.95
    assert guard.deflated_sharpe_prob(1.6, 5000, 10) < 0.95                             # same sharpe after 5,000 tries
    assert guard.deflated_sharpe_prob(0.5, 50, 10) < 0.5


def test_period_consistency():
    assert guard.period_problem(None, 1.0, 0.5, 0.4) is None                            # no split: cannot judge
    assert "no edge before the test period" in guard.period_problem(0.0, 1.9, 0.5, 0.4)
    assert "below" in guard.period_problem(1.3, 0.2, 0.5, 0.4)
    assert "only 30%" in guard.period_problem(2.0, 0.6, 0.5, 0.4)
    assert guard.period_problem(1.3, 1.2, 0.5, 0.4) is None
    assert guard.period_problem(0.9, 1.8, 0.5, 0.4) is None                             # stronger lately is fine


def test_neighbours_change_windows_but_not_quoted_arguments_or_small_constants():
    expr = "group_rank(ts_delta(ts_backfill(x, 120), 21), bucket(rank(cap), range='0,1,0.25')) * 2"
    assert guard.scale_windows(expr, 0.7) == "group_rank(ts_delta(ts_backfill(x, 84), 15), bucket(rank(cap), range='0,1,0.25')) * 2"
    assert guard.scale_windows("ts_rank(x, 3)", 1.4) == "ts_rank(x, 3)"
    made = guard.neighbours("ts_zscore(x, 252)", {"decay": 4}, 3)
    assert [label for _, _, label in made] == ["windows x0.7", "windows x1.4", "decay 4 -> 8"]
    assert made[0][0] == "ts_zscore(x, 176)" and made[2][1]["decay"] == 8
    assert [label for _, _, label in guard.neighbours("rank(x)", {"decay": 0}, 3)] == ["decay 0 -> 4"]


def test_plateau():
    assert guard.plateau_problem(2.0, [1.9, 1.7, 1.8], 0.7) is None
    assert "flips the sign" in guard.plateau_problem(2.0, [1.9, -0.1], 0.7)
    assert "keep only" in guard.plateau_problem(2.0, [0.9, 1.0, 2.0], 0.7)
    assert guard.plateau_problem(2.0, [], 0.7) is None


def _series(per_year: dict[int, float]) -> dict[str, float]:
    out = {}
    for year, total in per_year.items():
        for i in range(250):
            out[(date(year, 1, 1) + timedelta(days=i)).isoformat()] = total / 250
    return out


def test_stability_in_time():
    steady = _series({2016: 5, 2017: 4, 2018: -1, 2019: 6, 2020: 5, 2021: 4})
    assert guard.stability_problem(steady, 0.6, 0.5)[0] is None
    one_year = _series({2016: 0.2, 2017: 0.1, 2018: 0.2, 2019: 0.1, 2020: 0.2, 2021: 9})
    assert "comes from one year (2021)" in guard.stability_problem(one_year, 0.6, 0.5)[0]
    mostly_down = _series({2016: -1, 2017: -1, 2018: -2, 2019: 3, 2020: 3, 2021: -1})
    problem, facts = guard.stability_problem(mostly_down, 0.6, 0.5)
    assert "only 2 of 6 years" in problem and facts["positive_years"] == 2
    assert guard.stability_problem(_series({2020: 1, 2021: 1}), 0.6, 0.5)[0] is None    # too little history to judge


def test_retention_book_learns_from_submitted_alphas(tmp_path):
    conn = db.connect(tmp_path / "brain.db")
    rng = random.Random(1)
    with db.Transaction(conn):
        db.upsert(conn, "datasets", _stamp({"dataset_id": "opt1", "instrument_type": "EQUITY", "region": "USA", "delay": 1,
                                            "universe": "TOP3000", "category_id": "option", "raw_json": "{}"}, NOW),
                  ("dataset_id", "instrument_type", "region", "delay", "universe"))
        for i in range(300):
            strong_test = i % 2 == 0                         # half the book held up in the test period
            ratio = (0.7 if strong_test else 0.1) + rng.uniform(-0.1, 0.1)
            alpha_id = f"A{i}"
            conn.execute("INSERT INTO alphas(alpha_id, type, status, region, delay, is_sharpe, is_fitness, is_turnover, "
                         "os_is_sharpe_ratio, first_seen_at, last_synced_at) VALUES (?, 'REGULAR', 'ACTIVE', 'USA', 1, 2.0, 1.2, 0.15, ?, ?, ?)",
                         (alpha_id, ratio, NOW, NOW))
            for period, sharpe in (("TRAIN", 2.0), ("TEST", 2.2 if strong_test else 0.4)):
                conn.execute("INSERT INTO alpha_stats(alpha_id, period, subset, sharpe) VALUES (?, ?, 'all', ?)",
                             (alpha_id, period, sharpe))
            if i < 60:
                conn.execute("INSERT INTO alpha_datafields(alpha_id, part, field_id, dataset_id, region, occurrences) "
                             "VALUES (?, 'regular', 'iv', 'opt1', 'USA', 1)", (alpha_id,))
    book = guard.RetentionBook.build(conn)
    assert book.usable and book.n == 300 and 0.35 < book.mean < 0.45
    good = book.expect(sharpe=2.0, fitness=1.2, turnover=0.15, train=2.0, test=2.2, region="USA", categories=["option"])
    bad = book.expect(sharpe=2.0, fitness=1.2, turnover=0.15, train=2.0, test=0.4, region="USA", categories=["option"])
    assert good[0] > bad[0] + 0.1                            # the test-period split moves the estimate
    assert any("out-of-sample Sharpe is on average" in line for line in book.lines("option", "USA"))
    assert guard.RetentionBook().expect(sharpe=2.0) is None  # no history: no estimate, no gate


# -- the guard inside a research session --------------------------------------------------------------

def _hyp(title, field, exprs):
    return {"title": title, "mechanism": "m", "fields": [{"field_id": field, "kind": "model score", "measures": "x"}],
            "expected_sign": "positive", "expected_turnover": "low", "refute_if": "r",
            "expressions": [{"expr": e, "why": "w", "neutralization": "", "decay": -1} for e in exprs]}


PLAN = {"dataset_view": {"mechanism": "m", "horizon": "months", "prior": 4, "worth_researching": True},
        "hypotheses": [
            _hyp("robust", "good1", ["rank(ts_backfill(good1, 120))", "group_rank(ts_backfill(good1, 120), industry)"]),
            _hyp("recent only", "dull1", ["rank(ts_backfill(dull1, 120))", "group_rank(ts_backfill(dull1, 120), industry)"]),
            _hyp("peak", "turn1", ["rank(ts_backfill(turn1, 120))", "group_rank(ts_backfill(turn1, 120), industry)"]),
            _hyp("one lucky variant", "neg1", ["rank(ts_backfill(neg1, 120))", "group_rank(ts_backfill(neg1, 120), industry)"]),
        ]}


class ConfirmingLLM:
    """Plans PLAN and confirms every hypothesis: only the guard can stop a finalist."""

    def __init__(self):
        self.review_prompts = []

    def ask_json(self, system, prompt, schema, role):
        if schema is PLAN_SCHEMA:
            return LLMReply(json.loads(json.dumps(PLAN)), "fake", 5)
        if role == "triage":
            return LLMReply({"datasets": []}, "fake", 5)
        import re
        self.review_prompts.append(prompt)
        return LLMReply({"hypotheses": [{"hyp_id": int(i), "status": "confirmed", "note": "", "follow_ups": []}
                                        for i in re.findall(r"HYPOTHESIS hyp_id=(\d+)", prompt)],
                         "lessons": [], "lesson_votes": [], "dataset_status": "continue", "summary": "s"}, "fake", 5)


def guarded_stats(expr, settings):
    strong = {"sharpe": 2.0, "fitness": 1.3, "turnover": 0.2}
    if "good1" in expr:                                         # real effect: holds in both periods and for any window
        return {**strong, "train": 2.0, "test": 1.8}
    if "dull1" in expr:                                         # all of it comes from the last two years
        return {**strong, "train": 0.0, "test": 2.0}
    if "turn1" in expr:                                         # sits on a peak: only the exact window works
        return {**strong, "train": 2.0, "test": 1.9} if ", 120)" in expr else {"sharpe": 0.3, "fitness": 0.1, "train": 0.3, "test": 0.2}
    if "neg1" in expr:                                          # one implementation works, the other does not
        return {**strong, "train": 2.0, "test": 1.9} if expr.startswith("rank(") else {"sharpe": 0.1, "fitness": 0.0, "train": 0.1, "test": 0.1}
    return {"sharpe": 0.1, "fitness": 0.02}


def test_guard_stops_overfit_finalists_and_lets_the_robust_one_through(research_world, clock):  # noqa: F811
    conn, client, server, _ = research_world
    server.stats_fn = guarded_stats
    llm = ConfirmingLLM()
    engine = Engine(conn, client, config=GUARDED, ideas=[], clock=clock, sleep=clock.sleep, rng=random.Random(3),
                    echo=lambda _m: None, llm=llm)
    engine.run(max_sims=300, stop_when_idle=True)
    press_check_corr(engine, clock)

    best = {r["title"]: dict(r) for r in conn.execute(
        """SELECT h.title, c.* FROM hypotheses h JOIN agent_candidates c USING (hyp_id)
           WHERE c.verdict NOT IN ('sibling', 'weak', 'signal', 'promising')""")}
    assert best["robust"]["verdict"] == "ready"
    facts = json.loads(best["robust"]["guard_json"])
    assert facts["supporting"] == 2 and facts["dsr"] > 0.9 and len(facts["neighbours"]) == 2
    assert best["recent only"]["verdict"] == "overfit" and "no edge before the test period" in best["recent only"]["error"]
    assert best["peak"]["verdict"] == "fragile" and "neighbour" in best["peak"]["error"]
    assert best["one lucky variant"]["verdict"] == "overfit" and "only 1 implementation" in best["one lucky variant"]["error"]

    # A rejected finalist is never replaced by its sibling: that would be choosing on the test period.
    assert conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE verdict = 'ready'").fetchone()[0] == 1
    neighbours = conn.execute("SELECT COUNT(*), SUM(hyp_id IS NULL) FROM agent_candidates WHERE stage = 'robust' AND verdict = 'neighbour'").fetchone()
    assert neighbours[0] >= 4 and neighbours[0] == neighbours[1]                        # measurements, never alphas
    # The reviewer saw train sharpe, never the test period.
    assert "train sharpe" in llm.review_prompts[0] and "1.8" not in llm.review_prompts[0]
    assert conn.execute("SELECT train_sharpe, test_sharpe FROM agent_candidates WHERE cand_id = ?",
                        (best["robust"]["cand_id"],)).fetchone()[:] == (2.0, 1.8)


def test_universe_neighbours_and_cutoffs():
    available = {"TOP3000", "TOP1000", "TOP500", "TOP200", "TOPSP500"}
    assert guard.universe_neighbours("TOP3000", available) == [("sub-universe", "TOP1000")]
    assert guard.universe_neighbours("TOP1000", available) == [("sub-universe", "TOP500"), ("super-universe", "TOP3000")]
    assert guard.universe_neighbours("TOPSP500", available) == []                        # not a TOP<n> universe: not ordered
    # BRAIN's documented example: TOP3000 sharpe 2.73 needs 0.75 * sqrt(1000 / 3000) * 2.73 = 1.18 in TOP1000
    assert "below 1.18" in guard.universe_problem(2.73, "TOP3000", [("sub-universe", "TOP1000", 1.0)], 0.75, 0.5)
    assert guard.universe_problem(2.73, "TOP3000", [("sub-universe", "TOP1000", 1.3)], 0.75, 0.5) is None
    assert "works in TOP1000 only" in guard.universe_problem(2.0, "TOP1000", [("super-universe", "TOP3000", -0.2)], 0.75, 0.5)
    assert "below 1.00" in guard.universe_problem(2.0, "TOP1000", [("super-universe", "TOP3000", 0.8)], 0.75, 0.5)
    assert guard.universe_problem(2.0, "TOP1000", [("sub-universe", "TOP500", 1.2), ("super-universe", "TOP3000", 1.5)], 0.75, 0.5) is None


def test_finalist_that_works_in_one_universe_only_is_stopped(research_world, clock):  # noqa: F811
    conn, client, server, _ = research_world
    with db.Transaction(conn):
        db.upsert(conn, "settings_options", _stamp({"option": "universe", "instrument_type": "EQUITY", "region": "USA",
                                                    "value": "TOP1000", "label": "TOP1000", "kind": "choice", "raw_json": "{}"}, NOW),
                  ("option", "instrument_type", "region", "value"))

    def stats(expr, settings):
        out = guarded_stats(expr, settings)
        if settings.get("universe") == "TOP1000" and "turn1" in expr:      # gone in the liquid half of the universe
            return {"sharpe": 0.2, "fitness": 0.05, "train": 0.2, "test": 0.2}
        if "turn1" in expr:                                                # this time it survives every window change
            return {"sharpe": 2.0, "fitness": 1.3, "turnover": 0.2, "train": 2.0, "test": 1.9}
        return out

    server.stats_fn = stats
    engine = Engine(conn, client, config=GUARDED, ideas=[], clock=clock, sleep=clock.sleep, rng=random.Random(3),
                    echo=lambda _m: None, llm=ConfirmingLLM())
    engine.run(max_sims=300, stop_when_idle=True)
    press_check_corr(engine, clock)
    best = {r["title"]: dict(r) for r in conn.execute(
        """SELECT h.title, c.* FROM hypotheses h JOIN agent_candidates c USING (hyp_id)
           WHERE c.verdict NOT IN ('sibling', 'weak', 'signal', 'promising')""")}
    assert best["peak"]["verdict"] == "fragile" and "sub-universe TOP1000" in best["peak"]["error"]
    assert best["robust"]["verdict"] == "ready"
    facts = json.loads(best["robust"]["guard_json"])
    assert facts["universes"] == [{"kind": "sub-universe", "universe": "TOP1000", "sharpe": 2.0}] and len(facts["neighbours"]) == 2


def test_listed_alpha_on_a_non_signal_field_is_removed_at_start(research_world, clock):  # noqa: F811
    conn = research_world[0]
    conn.execute("INSERT INTO agent_candidates(sig, stage, status, verdict, alpha_id, expression, settings_json, region, delay, "
                 "universe, sharpe, fitness, created_at) VALUES ('old', 'expand', 'done', 'ready', 'OLD1', 'rank(gvkey_code)', '{}', "
                 "'USA', 1, 'TOP3000', 2.4, 1.5, ?)", (NOW,))
    engine = Engine(conn, research_world[1], config=GUARDED, ideas=[], clock=clock, sleep=clock.sleep, echo=lambda _m: None,
                    llm=FakeLLM())
    engine.setup()
    row = conn.execute("SELECT verdict, error FROM agent_candidates WHERE sig = 'old'").fetchone()
    assert row[0] == "vetoed" and "identifier code" in row[1]


# -- no LLM: the agent keeps working -----------------------------------------------------------------

def test_offline_fallback_plans_from_the_playbook_and_reviews_by_rules(research_world, clock):  # noqa: F811
    conn = research_world[0]
    llm = FakeLLM(fail=LLMNotLoggedIn("no key"))
    engine = Engine(conn, research_world[1], config=deep_merge(RESEARCH, {"research": {"offline_fallback": True}}), ideas=[],
                    clock=clock, sleep=clock.sleep, rng=random.Random(3), echo=lambda _m: None, llm=llm)
    engine.run(max_sims=300, stop_when_idle=True)
    press_check_corr(engine, clock)

    session = dict(conn.execute("SELECT * FROM research_sessions").fetchone())
    assert session["planner"] == "playbook" and session["status"] == "done"
    assert engine.submitted > 0                                                          # simulations ran without any LLM
    assert conn.execute("SELECT COUNT(*) FROM hypotheses WHERE status = 'open'").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM hypotheses WHERE note LIKE 'rule-based:%'").fetchone()[0] > 0
    assert engine.researcher.calls_today() == 0                                          # failed calls use no budget
    assert conn.execute("SELECT COUNT(*) FROM llm_calls WHERE ok = 0 AND provider = 'llm'").fetchone()[0] >= 1
    assert conn.execute("SELECT COUNT(*) FROM agent_events WHERE message LIKE '%Continuing offline%'").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM dataset_cards WHERE skip = 1").fetchone()[0] == 0   # offline never writes a dataset off


def test_playbook_matches_recipes_to_field_kinds():
    recipes = pb.load_playbook()
    assert len(recipes) >= 10 and all("{x}" in t for r in recipes for t in r["templates"])
    assert pb.guess_kind("eps_rev_3m", "Three month revision of the EPS consensus", "analyst") == "estimate_revision"
    assert pb.guess_kind("si_ratio", "Short interest as a share of float", "shortinterest") == "short_interest"
    assert pb.guess_kind("x9", "Something unusual", "macro") == "macro"
    fields = [{"field_id": "si_ratio", "type": "MATRIX", "description": "Short interest as a share of float", "coverage": 0.9},
              {"field_id": "news_cnt", "type": "VECTOR", "description": "Number of news articles", "coverage": 0.8}]
    plan = pb.offline_plan(fields, "other", recipes, {}, "industry", 6, 3, set())
    by_field = {h["fields"][0]["field_id"]: h for h in plan["hypotheses"]}
    assert by_field["si_ratio"]["expected_sign"] == "negative"                           # informed shorts: inverse relation
    assert by_field["si_ratio"]["expressions"][0]["expr"] == "-group_rank(ts_backfill(si_ratio, 120), industry)"
    assert "vec_avg(news_cnt)" in by_field["news_cnt"]["expressions"][0]["expr"]         # vectors are reduced
    review = pb.offline_review([
        {"hyp_id": 1, "rows": [{"expression": "a", "sharpe": 1.7, "score": 1.05, "fails": ""}, {"expression": "b", "sharpe": 1.2, "score": 0.7, "fails": ""}]},
        {"hyp_id": 2, "rows": [{"expression": "c", "sharpe": 1.7, "score": 1.05, "fails": ""}, {"expression": "d", "sharpe": -0.2, "score": -0.1, "fails": ""}]},
        {"hyp_id": 3, "rows": [{"expression": "e", "sharpe": 1.4, "score": 0.8, "turnover": 0.9, "fails": "HIGH_TURNOVER"},
                               {"expression": "f", "sharpe": 1.2, "score": 0.7, "fails": ""}]}], may_follow=True)
    status = {h["hyp_id"]: h for h in review["hypotheses"]}
    assert (status[1]["status"], status[2]["status"], status[3]["status"]) == ("confirmed", "suspect", "mixed")
    assert status[3]["follow_ups"][0]["expr"] == "ts_decay_linear(e, 10)"                # fix aimed at the failed check


# -- research focus ------------------------------------------------------------------------------------

def test_focus_change_cancels_queued_work_outside_it(research_world, clock):  # noqa: F811
    conn = research_world[0]
    engine = Engine(conn, research_world[1], config=json.loads(json.dumps(RESEARCH)), ideas=[], clock=clock, sleep=clock.sleep,
                    echo=lambda _m: None, llm=FakeLLM())
    engine.setup()
    target = engine.targets[0]
    with db.Transaction(conn):
        session_id = conn.execute("INSERT INTO research_sessions(region, delay, universe, dataset_id, status, created_at, updated_at) "
                                  "VALUES ('USA', 1, 'TOP3000', 'ds1', 'running', ?, ?)", (NOW, NOW)).lastrowid
        hyp_id = conn.execute("INSERT INTO hypotheses(session_id, title, created_at) VALUES (?, 't', ?)", (session_id, NOW)).lastrowid
        assert engine.enqueue("rank(ts_backfill(good1, 120))", dict(target.settings), stage="hypothesis", idea_id=None,
                              target=target, dataset_id="ds1", hyp_id=hyp_id)
    engine.cfg["scope"]["include_categories"] = ["analyst"]       # ds1 is a model dataset: now outside the focus
    assert engine._focus_signature() != engine._focus_sig
    engine.apply_focus()
    assert conn.execute("SELECT status FROM agent_candidates").fetchone()[0] == "cancelled"
    assert conn.execute("SELECT status, summary FROM research_sessions").fetchone()[:] == ("done", "stopped: outside the research focus")
    assert conn.execute("SELECT status FROM hypotheses").fetchone()[0] == "dropped"
    assert engine.researcher._rank_datasets() == []               # nothing in an analyst-only focus here
    assert conn.execute("SELECT COUNT(*) FROM agent_events WHERE message LIKE 'research focus changed%'").fetchone()[0] == 1
