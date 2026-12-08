import json
import re

from test_agent import CONFIG, NOW, make_engine, world  # noqa: F401  (fixture)
from vault.agent.diversity import core, shape
from vault.agent.nuggets import counterpart, fill, load_library
from vault.agent.research import exclusion_reason
from vault.agent.settings import deep_merge
from vault.jobs.sync import _stamp
from vault.storage import db


def test_core_strips_wrappers_that_change_nothing():
    assert core("rank(rank(ts_zscore(x, 20)))") == "rank(ts_zscore(x, 20))"
    assert core("zscore(rank(ts_zscore(x, 20)))") == "rank(ts_zscore(x, 20))"
    assert core("scale(rank(zscore(rank(x))))") == "rank(x)"
    assert core("zscore(ts_rank(x, 5))") == "ts_rank(x, 5)"
    # these do change the positions and stay
    assert core("rank(x) + rank(y)") == "rank(x) + rank(y)"
    assert core("scale(x, scale=3, longscale=2)") == "scale(x, scale=3, longscale=2)"
    assert core("-rank(x)") == "-rank(x)"
    assert core("group_rank(rank(x), industry)") == "group_rank(rank(x), industry)"
    assert shape("group_rank(ts_rank(good1, 250), industry)", {"good1"}) == "group_rank(ts_rank(F, N), industry)"


def test_library_loads_and_counterparts():
    ops = {"group_rank", "ts_rank", "ts_backfill", "rank", "abs", "ts_zscore", "winsorize", "ts_count_nans"}
    lib = load_library(ops)
    assert {n["id"] for n in lib["nuggets"]} >= {"level", "norm_diff"}       # in my library and in the starter one
    assert {t["id"] for t in lib["templates"]} >= {"hist_rank"}
    calls = re.compile(r"([a-z_][a-z0-9_]*)\s*\(")
    assert all(set(calls.findall(t["expr"])) <= ops for t in lib["templates"])       # operator not available here: skipped
    assert counterpart("mean_iv_call_option", {"mean_iv_put_option", "x"}) == "mean_iv_put_option"
    assert counterpart("anl16_clusterestsup", {"anl16_clusterestsdown"}) is None      # no separator: not guessed
    assert counterpart("est_up_30", {"est_down_30"}) == "est_down_30"
    assert fill("group_rank(ts_rank({N}, {d}), {g})", {"N": "x", "d": 250, "g": "industry"}) == \
        "group_rank(ts_rank(x, 250), industry)"
    assert exclusion_reason("mdl313_ticker", "Ticker of the company") == "identifier code"
    assert exclusion_reason("mdl313_value", "Value score of the company") is None


def test_gate_refuses_wrapper_copies_and_stops_after_a_hit(world, clock):  # noqa: F811
    conn, client, server, _ = world
    engine = make_engine(world, clock, config=deep_merge(CONFIG, {"diversity": {"max_sims_per_field": 3}}))
    engine.setup()
    target = engine.targets[0]

    def q(expr, field):
        return engine.enqueue(expr, dict(target.settings), stage="style", idea_id=None, target=target,
                              field_id=field, dataset_id="ds1")

    with db.Transaction(conn):
        assert q("rank(ts_zscore(dull1, 60))", "dull1")
        assert not q("rank(rank(ts_zscore(dull1, 60)))", "dull1")          # the same alpha behind a wrapper
        assert not q("zscore(rank(ts_zscore(dull1, 60)))", "dull1")
        assert q("ts_rank(dull1, 60)", "dull1") and q("ts_rank(dull1, 120)", "dull1")
        assert not q("ts_rank(dull1, 250)", "dull1")                        # field cap (3) reached
        assert q("ts_rank(good1, 250)", "good1")
        conn.execute("UPDATE agent_candidates SET verdict = 'ready', status = 'done' WHERE field_id = 'good1'")
        assert not q("ts_rank(good1, 60)", "good1")                         # the field already has a finalist
    # (the zscore copy is refused even earlier here: this test world has no zscore operator)
    assert engine.diversity.refused == {"wrapper duplicate": 1, "field": 1, "field already has a finalist": 1}


def test_nugget_lane_spreads_over_datasets_forms_and_settings(world, clock):  # noqa: F811
    conn, client, server, _ = world
    with db.Transaction(conn):
        for ds, cat in (("ds2", "analyst"), ("ds3", "news"), ("ds4", "option")):
            db.upsert(conn, "datasets", _stamp({"dataset_id": ds, "instrument_type": "EQUITY", "region": "USA", "delay": 1,
                                                "universe": "TOP3000", "field_count": 4, "category_id": cat, "raw_json": "{}"}, NOW),
                      ("dataset_id", "instrument_type", "region", "delay", "universe"))
            for name in ("iv_call", "iv_put", "est_up", "est_down"):
                db.upsert(conn, "datafields", _stamp({"field_id": f"{ds}_{name}", "instrument_type": "EQUITY", "region": "USA",
                                                      "delay": 1, "universe": "TOP3000", "dataset_id": ds, "type": "MATRIX",
                                                      "coverage": 0.9, "category_id": cat,
                                                      "description": f"{name.replace('_', ' ')} measure of {ds}"}, NOW),
                          ("field_id", "instrument_type", "region", "delay", "universe"))
        for op in ("abs", "ts_std_dev", "ts_mean", "ts_min", "ts_delta", "divide", "ts_corr", "ts_regression", "group_zscore",
                   "zscore", "multiply", "ts_scale", "quantile", "max", "ts_quantile", "group_normalize", "ts_count_nans",
                   "ts_decay_linear", "ts_arg_min", "ts_arg_max", "power", "log", "s_log_1p", "ts_step"):
            db.upsert(conn, "operators", _stamp({"name": op, "raw_json": "{}"}, NOW), ("name",))
    cfg = deep_merge(CONFIG, {"lanes": {"nugget": True, "style": False}, "search": {"max_operators": 20},
                              "diversity": {"max_sims_per_field": 50}})
    engine = make_engine(world, clock, config=cfg)
    engine.setup()
    target = engine.targets[0]
    lane = engine.lanes.nuggets
    with db.Transaction(conn):
        added = lane.fill_target(target, 40, engine.lanes._usable_fields(target))
    rows = conn.execute("SELECT expression, pattern, dataset_id, settings_json, description FROM agent_candidates "
                        "WHERE lane = 'nugget'").fetchall()
    assert added == len(rows) >= 30
    forms = {r["pattern"].split("|")[0] for r in rows}
    templates = {r["pattern"].split("|")[1] for r in rows}
    assert len(forms) >= 6 and len(templates) >= 8                       # many forms and templates, not one favourite
    assert {r["dataset_id"] for r in rows} >= {"ds2", "ds3", "ds4"}      # every dataset gets its turn
    assert len({json.loads(r["settings_json"])["decay"] for r in rows}) >= 3
    # opposite pairs are found by name: a call field is paired with its put field
    paired = [r["expression"] for r in rows if r["pattern"].startswith(("net_flow|", "norm_diff|", "conviction|"))]
    assert paired and all(("iv_call" in e and "iv_put" in e) or ("est_up" in e and "est_down" in e) for e in paired)
    assert all(r["description"] and r["description"].startswith("Idea: Tests whether") for r in rows)
