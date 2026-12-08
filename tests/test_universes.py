"""Primary and testing universes: the same alpha in the universes I ticked next to the primary one."""

import json
import random
from dataclasses import replace

import pytest

from conftest import test_settings
from test_agent import NOW, press_check_corr, world  # noqa: F401  (fixture)
from test_overfit_guard import GUARDED, ConfirmingLLM, guarded_stats
from test_research import FakeLLM, research_world  # noqa: F401  (fixture)
from vault.agent import guard
from vault.agent.engine import Engine
from vault.agent.settings import deep_merge, get_path, load_agent_config
from vault.dashboard.server import Api
from vault.jobs.sync import _stamp
from vault.storage import db


def targets(*tests):
    return {"scope": {"targets": [{"region": "USA", "delay": 1, "universe": "TOP3000", "test_universes": list(tests)}]}}


TESTED = deep_merge(GUARDED, targets("TOP1000", "TOPSP500"))
OLD_SETTINGS = {"region": "USA", "delay": 1, "universe": "TOP3000", "decay": 4, "neutralization": "INDUSTRY", "truncation": 0.08}


def add_universes(conn, *names):
    with db.Transaction(conn):
        for name in names:
            db.upsert(conn, "settings_options", _stamp({"option": "universe", "instrument_type": "EQUITY", "region": "USA",
                                                        "value": name, "label": name, "kind": "choice", "raw_json": "{}"}, NOW),
                      ("option", "instrument_type", "region", "value"))


def add_ready_alpha(conn):
    """A good alpha found in the primary universe before any testing universe was chosen."""
    conn.execute(
        "INSERT INTO agent_candidates(sig, stage, status, verdict, alpha_id, expression, settings_json, region, delay, universe, "
        "sharpe, fitness, score, guard_json, created_at) VALUES ('old', 'expand', 'done', 'ready', 'OLD1', "
        "'rank(ts_backfill(good1, 120))', ?, 'USA', 1, 'TOP3000', 2.4, 1.5, 1.6, '{}', ?)", (json.dumps(OLD_SETTINGS), NOW))
    return conn.execute("SELECT cand_id FROM agent_candidates WHERE sig = 'old'").fetchone()[0]


def test_kind_and_rule_for_a_universe_whose_name_gives_no_size():
    assert guard.universe_kind("TOP3000", "TOP1000") == "sub-universe"
    assert guard.universe_kind("TOP1000", "TOP3000") == "super-universe"
    assert guard.universe_kind("MINVOL1M", "TOP1000") == guard.universe_kind("TOP3000", "TOPSP500") == "test universe"

    def rule(sharpe, keep):
        return guard.universe_problem(2.0, "MINVOL1M", [("test universe", "ILLIQUID_MINVOL1M", sharpe)], 0.75, 0.5, keep)

    assert rule(1.1, 0.5) is None
    assert "below 1.00" in rule(0.8, 0.5)
    assert "works in MINVOL1M only" in rule(-0.1, 0.5)
    assert rule(0.8, None) is None                                           # no preference given: reported, never judged
    assert rule(0.1, 0.0) is None and "works in MINVOL1M only" in rule(-0.1, 0.0)
    # a sized pair still uses BRAIN's sub-universe formula, whatever the testing-universe preference is
    assert "below 1.18" in guard.universe_problem(2.73, "TOP3000", [("sub-universe", "TOP1000", 1.0)], 0.75, 0.5, 0.1)


def test_finalist_is_simulated_unchanged_in_my_testing_universes(research_world, clock):  # noqa: F811
    conn, client, server, _ = research_world
    add_universes(conn, "TOP1000", "TOPSP500")

    def stats(expr, settings):
        if "turn1" in expr:                # survives every window change, but has no edge in the S&P 500 names
            if settings.get("universe") == "TOPSP500":
                return {"sharpe": 0.3, "fitness": 0.1, "train": 0.3, "test": 0.3}
            return {"sharpe": 2.0, "fitness": 1.3, "turnover": 0.2, "train": 2.0, "test": 1.9}
        return guarded_stats(expr, settings)

    server.stats_fn = stats
    engine = Engine(conn, client, config=TESTED, ideas=[], clock=clock, sleep=clock.sleep, rng=random.Random(3),
                    echo=lambda _m: None, llm=ConfirmingLLM())
    engine.run(max_sims=400, stop_when_idle=True)
    press_check_corr(engine, clock)

    best = {r["title"]: dict(r) for r in conn.execute(
        """SELECT h.title, c.* FROM hypotheses h JOIN agent_candidates c USING (hyp_id)
           WHERE c.verdict NOT IN ('sibling', 'weak', 'signal', 'promising')""")}
    robust, peak = best["robust"], best["peak"]
    assert robust["verdict"] == "ready"
    assert json.loads(robust["guard_json"])["universes"] == [
        {"kind": "sub-universe", "universe": "TOP1000", "sharpe": 2.0}, {"kind": "test universe", "universe": "TOPSP500", "sharpe": 2.0}]
    assert peak["verdict"] == "fragile" and "test universe TOPSP500" in peak["error"]      # the validator stopped it

    tests = [dict(r) for r in conn.execute(
        "SELECT * FROM agent_candidates WHERE stage = 'universe' AND parent_id = ? ORDER BY universe", (robust["cand_id"],))]
    assert [t["universe"] for t in tests] == ["TOP1000", "TOPSP500"]
    original = json.loads(robust["settings_json"])
    for t in tests:                                    # the same alpha: only the universe differs
        mine = json.loads(t["settings_json"])
        assert t["expression"] == robust["expression"] and mine["universe"] == t["universe"]
        assert {**mine, "universe": "TOP3000"} == original
        assert t["lane"] == "universe" and t["hyp_id"] is None and t["alpha_id"] not in (None, robust["alpha_id"])
    # a pass there is an alpha of its own (it met the guard too) and is not dropped as a copy of its original
    assert {t["verdict"] for t in tests} == {"ready"}
    assert all(len(json.loads(t["guard_json"])["neighbours"]) == 2 for t in tests)
    # a test is never tested again in other universes, and my choice replaces the automatic neighbour universes
    assert conn.execute("SELECT COUNT(*) FROM agent_candidates c JOIN agent_candidates p ON p.cand_id = c.parent_id "
                        "WHERE c.stage = 'universe' AND p.stage = 'universe'").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE stage = 'robust' AND idea_id LIKE '%-universe %'").fetchone()[0] == 0


def test_good_alphas_i_already_have_are_tested_when_i_tick_a_universe(research_world, clock):  # noqa: F811
    conn, client, _, _ = research_world
    add_universes(conn, "TOP1000", "TOPSP500")
    old = add_ready_alpha(conn)
    engine = Engine(conn, client, config=TESTED, ideas=[], clock=clock, sleep=clock.sleep, echo=lambda _m: None, llm=FakeLLM())
    engine.setup()

    def queued():
        return [r[0] for r in conn.execute("SELECT universe FROM agent_candidates WHERE stage = 'universe' AND status = 'queued' "
                                           "AND parent_id = ? ORDER BY 1", (old,))]

    assert queued() == ["TOP1000", "TOPSP500"]
    assert conn.execute("SELECT COUNT(*) FROM agent_events WHERE message LIKE 'testing universes: 2 simulation(s)%'").fetchone()[0] == 1
    assert engine.universe_backfill() == 0                                   # nothing is queued twice
    engine.cfg = deep_merge(GUARDED, targets("TOP1000"))
    engine.apply_focus()
    assert queued() == ["TOP1000"]                                           # unticked: its waiting tests are cancelled ...
    engine.cfg = TESTED
    engine.apply_focus()
    assert queued() == ["TOP1000", "TOPSP500"]                               # ... and come back when it is ticked again
    engine.cfg = GUARDED                                                     # no testing universe at all
    engine.apply_focus()
    assert queued() == []


def test_dashboard_saves_testing_universes_and_shows_the_tests(research_world, tmp_path):  # noqa: F811
    conn = research_world[0]
    add_universes(conn, "TOP1000")
    old = add_ready_alpha(conn)
    conn.execute(
        "INSERT INTO agent_candidates(sig, stage, lane, status, verdict, alpha_id, parent_id, expression, settings_json, region, "
        "delay, universe, sharpe, fitness, fails, finished_at, created_at) VALUES ('t1', 'universe', 'universe', 'done', 'weak', "
        "'TEST1', ?, 'rank(ts_backfill(good1, 120))', '{}', 'USA', 1, 'TOP1000', 0.7, 0.3, 'LOW_SHARPE', ?, ?)", (old, NOW, NOW))
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "agent.yaml").write_text("research: {}\n", encoding="utf-8")
    base = test_settings()
    api = Api(replace(base, root=tmp_path, auth=replace(base.auth, session_file=str(tmp_path / "none.json"))))
    api.conn = lambda: db.connect(tmp_path / "brain.db")

    pick = {"region": "USA", "delay": 1, "universe": "TOP3000"}
    assert api.save_focus({"targets": [{**pick, "test_universes": ["TOP1000", "TOP3000", "TOP1000"]}], "categories": []})["ok"]
    assert get_path(load_agent_config(conn, tmp_path), "scope.targets") == [{**pick, "test_universes": ["TOP1000"]}]   # never the primary
    with pytest.raises(ValueError, match="TOP77 is not a universe"):
        api.save_focus({"targets": [{**pick, "test_universes": ["TOP77"]}], "categories": []})
    assert api.save_focus({"targets": [pick], "categories": []})["ok"]
    assert get_path(load_agent_config(conn, tmp_path), "scope.targets") == [pick]

    ready = api.candidates("ready", 50)["rows"]
    assert [t["universe"] for t in ready[0]["tests"]] == ["TOP1000"] and ready[0]["tests"][0]["alpha_id"] == "TEST1"
    listed = api.candidates("tests", 50)["rows"]
    assert [(r["alpha_id"], r["parent_alpha"], r["universe"]) for r in listed] == [("TEST1", "OLD1", "TOP1000")]


def test_alphas_named_by_id_are_tested_too_hand_made_ones_included(research_world, clock, tmp_path):  # noqa: F811
    conn, client, _, _ = research_world
    add_universes(conn, "TOP1000", "TOPSP500")
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "agent.yaml").write_text("research: {}\n", encoding="utf-8")
    base = test_settings()
    api = Api(replace(base, root=tmp_path, auth=replace(base.auth, session_file=str(tmp_path / "none.json"))))
    api.conn = lambda: db.connect(tmp_path / "brain.db")

    # nothing ticked yet: the dashboard says so instead of queueing
    assert "Also test in" in api.request_universe_tests("REF1")["message"]
    assert api.save_focus({"targets": targets("TOP1000", "TOPSP500")["scope"]["targets"], "categories": []})["ok"]
    assert not api.request_universe_tests("")["ok"]
    assert "Not in the vault: NOPE1234" in api.request_universe_tests("NOPE1234")["message"]
    said = api.request_universe_tests("REF1, NOPE1234 REF1")
    assert said["ok"] and "1 alpha(s)" in said["message"] and "NOPE1234" in said["message"]

    engine = Engine(conn, client, config=TESTED, ideas=[], clock=clock, sleep=clock.sleep, echo=lambda _m: None, llm=FakeLLM())
    engine.setup()
    assert engine.universe_requests() == 2 and engine.universe_requests() == 0          # asked once, done once
    rows = [dict(r) for r in conn.execute("SELECT * FROM agent_candidates WHERE stage = 'universe' ORDER BY universe")]
    assert [(r["universe"], r["idea_id"], r["parent_id"], r["status"]) for r in rows] == [
        ("TOP1000", "test of REF1", None, "queued"), ("TOPSP500", "test of REF1", None, "queued")]
    mine = json.loads(rows[0]["settings_json"])              # REF1's own settings (hand-made: MARKET, decay 4), only the universe differs
    assert rows[0]["expression"] == "rank(mine_used)" and (mine["neutralization"], mine["decay"], mine["universe"]) == ("MARKET", 4, "TOP1000")
    assert mine["maxTrade"] == "OFF" and mine["region"] == "USA" and mine["delay"] == 1
    listed = api.candidates("queued", 50)["rows"]
    assert {r["parent_alpha"] for r in listed if r["stage"] == "universe"} == {"REF1"}
