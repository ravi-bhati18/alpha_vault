"""Region Agnostic alphas (settings region ALL): one simulation, a parent without statistics, one child per region.

What the platform says about them is on its Learn page "Region Agnostic Alpha": at least two children must pass
for a submission, the daily limit counts every child, and a simulation takes the slots of all its children."""

import json

from fake_sim import make_alpha
from test_agent import CONFIG, NOW, make_engine, world  # noqa: F401  (fixture)
from vault.agent.engine import RA_CHILDREN, ra_pick
from vault.agent.settings import deep_merge
from vault.agent.simulator import SimResult
from vault.analysis.analyze import analyze
from vault.jobs.sync import _stamp, store_alphas
from vault.storage import db

EXPR = "rank(ts_backfill(good1, 120))"
CHILD_UNIVERSE = {"USA": "TOP3000", "EUR": "TOP2500", "ASI": "MINVOL1M", "GLB": "MINVOL1M"}


def family(sharpes: dict[str, float], parent_id: str = "PAR1"):
    """The parent as GET /alphas/<id> gives it (no `is` block, ids of its children) and its children."""
    children = [make_alpha(f"CH{region}", {"regular": EXPR, "settings": {"region": region, "delay": 1, "universe": CHILD_UNIVERSE[region]}},
                           {"sharpe": sharpe, "fitness": 1.2 if sharpe >= 1.58 else 0.4}) for region, sharpe in sharpes.items()]
    for child in children:
        child["type"] = "RA_CHILD"
        child["parent"] = parent_id
    parent = {"id": parent_id, "type": "RA_PARENT", "status": "UNSUBMITTED", "dateCreated": "2026-12-01T00:00:00-05:00",
              "settings": {"region": "ALL", "delay": 1, "universe": "LARGE"}, "regular": {"code": EXPR, "operatorCount": 2},
              "children": [c["id"] for c in children]}
    return parent, children


def test_the_candidate_is_as_good_as_its_second_best_region():
    parent, children = family({"USA": 2.4, "EUR": 1.7, "ASI": 0.6, "GLB": 1.1})
    picked, info = ra_pick(parent, children, (None, None))
    assert picked["id"] == "CHEUR" and info["passing"] == 2 and info["parent"] == "PAR1"
    assert [r["region"] for r in info["regions"]] == ["USA", "EUR", "GLB", "ASI"]       # passing first, then by score

    parent, children = family({"USA": 2.4, "EUR": 1.2, "ASI": 0.6})
    picked, info = ra_pick(parent, children, (None, None))
    assert picked["id"] == "CHEUR" and info["passing"] == 1                             # one strong region is not enough

    picked, info = ra_pick(*family({"GLB": 2.0}), (None, None))
    assert picked["id"] == "CHGLB" and info["passing"] == 1                             # a single child: judged on it, cannot pass
    assert ra_pick({"id": "P"}, [], (None, None))[0] is None


def test_the_simulator_reads_the_children_of_a_parent(world, clock):
    conn, client, server, _ = world
    parent, children = family({"USA": 2.0, "EUR": 1.8, "GLB": 0.2})
    server.alphas.update({a["id"]: a for a in [parent, *children]})
    engine = make_engine(world, clock)
    result = engine.pool._result(7, {"status": "COMPLETE", "alpha": "PAR1"})
    assert result.error is None and result.alpha["id"] == "PAR1"
    assert [c["id"] for c in result.alpha["_ra_children"]] == ["CHUSA", "CHEUR", "CHGLB"]
    # an ordinary alpha is read once and carries no children
    server.alphas["REG1"] = make_alpha("REG1", {"regular": EXPR, "settings": {"region": "USA", "delay": 1, "universe": "TOP3000"}}, {})
    assert "_ra_children" not in engine.pool._result(8, {"status": "COMPLETE", "alpha": "REG1"}).alpha


def queue_all(engine, sig="ra-1"):
    settings = {**engine.targets[0].settings, "region": "ALL", "universe": "LARGE"}
    with db.Transaction(engine.conn):
        engine.conn.execute(
            "INSERT INTO agent_candidates(sig, stage, status, expression, settings_json, region, delay, universe, field_id, "
            "dataset_id, fields, created_at, lane, round, free, sim_day) VALUES (?, 'probe', 'running', ?, ?, 'ALL', 1, 'LARGE', "
            "'good1', 'ds1', 'good1', ?, 'explore', 0, 0, ?)", (sig, EXPR, json.dumps(settings), NOW, engine.today()))
    return engine.conn.execute("SELECT cand_id FROM agent_candidates WHERE sig = ?", (sig,)).fetchone()[0]


def test_a_region_agnostic_result_is_scored_on_its_children(world, clock):
    conn = world[0]
    engine = make_engine(world, clock)
    engine.setup()
    before = engine.sims_today()

    parent, children = family({"USA": 2.4, "EUR": 1.7, "ASI": 0.6, "GLB": 1.1})
    engine.on_result(SimResult(queue_all(engine), alpha={**parent, "_ra_children": children}))
    row = dict(conn.execute("SELECT * FROM agent_candidates WHERE sig = 'ra-1'").fetchone())
    assert row["status"] == "done" and row["alpha_id"] == "CHEUR" and abs(row["sharpe"] - 1.7) < 1e-9
    assert row["verdict"] != "weak"                                                    # the parent alone has no statistics
    facts = json.loads(row["region_json"])["ra"]
    assert facts["passing"] == 2 and facts["parent"] == "PAR1" and len(facts["regions"]) == 4
    # the parent and every child are in the vault, with their types
    assert dict(conn.execute("SELECT type, COUNT(*) FROM alphas WHERE alpha_id LIKE 'CH%' OR alpha_id = 'PAR1' GROUP BY 1")) \
        == {"RA_CHILD": 4, "RA_PARENT": 1}
    assert engine.sims_today() - before == RA_CHILDREN                                 # the daily limit counts every child

    # one passing region: the candidate cannot be a finalist whatever that region's Sharpe
    parent, children = family({"USA": 3.0, "EUR": 1.0, "GLB": 0.9}, parent_id="PAR2")
    for child in children:
        child["id"] += "b"
    parent["children"] = [c["id"] for c in children]
    engine.on_result(SimResult(queue_all(engine, "ra-2"), alpha={**parent, "_ra_children": children}))
    row = dict(conn.execute("SELECT * FROM agent_candidates WHERE sig = 'ra-2'").fetchone())
    assert row["verdict"] not in ("passing", "candidate", "ready", "checking") and json.loads(row["region_json"])["ra"]["passing"] == 1

    # no child came back: a failed simulation, not a weak alpha
    engine.on_result(SimResult(queue_all(engine, "ra-3"), alpha={"id": "PAR3", "type": "RA_PARENT", "children": [],
                                                                  "settings": parent["settings"], "_ra_children": []}))
    assert conn.execute("SELECT status FROM agent_candidates WHERE sig = 'ra-3'").fetchone()[0] == "failed"


def test_a_region_agnostic_simulation_takes_the_slots_of_its_children(world, clock):
    engine = make_engine(world, clock, config=deep_merge(CONFIG, {"simulation": {"slot_weights": {"GLB": 2}}}))
    assert engine.scheduler.slot_weight("ALL") == 5 and engine.scheduler.slot_weight("GLB") == 2
    assert engine.scheduler.slot_weight("USA") == 1
    plain = make_engine(world, clock)
    assert plain.scheduler.slot_weight("ALL") == 4
    mine = make_engine(world, clock, config=deep_merge(CONFIG, {"simulation": {"slot_weights": {"ALL": 3}}}))
    assert mine.scheduler.slot_weight("ALL") == 3                                      # my own number wins


def test_region_all_is_never_the_target_nobody_chose(world, clock):
    conn = world[0]
    with db.Transaction(conn):
        conn.execute("DELETE FROM alphas")
        for option, region, value in [("region", "", "ALL"), ("universe", "ALL", "LARGE"), ("delay", "ALL", "1"),
                                      ("neutralization", "ALL", "SUBINDUSTRY")]:
            db.upsert(conn, "settings_options", _stamp({"option": option, "instrument_type": "EQUITY", "region": region,
                                                        "value": value, "kind": "choice", "raw_json": "{}"}, NOW),
                      ("option", "instrument_type", "region", "value"))
    engine = make_engine(world, clock, config=deep_merge(CONFIG, {"scope": {"targets": "auto"}}))
    engine.setup()
    assert [(t.combo.region, t.combo.universe) for t in engine.targets] == [("USA", "TOP3000")]


def test_the_parent_is_not_analysed_as_an_alpha_and_a_child_can_be_checked(world, clock):
    conn = world[0]
    parent, children = family({"USA": 2.0, "EUR": 1.8})
    with db.Transaction(conn):
        store_alphas(conn, [parent, *children], "test", NOW)
    analyze(conn)
    analysed = {r[0] for r in conn.execute("SELECT alpha_id FROM alpha_analysis")}
    assert "PAR1" not in analysed and {"CHUSA", "CHEUR"} <= analysed
    engine = make_engine(world, clock)
    engine.setup()
    assert engine._alpha_as_row("CHUSA")["region"] == "USA" and engine._alpha_as_row("PAR1") is None
