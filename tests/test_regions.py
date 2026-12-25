"""Region playbooks: the ASI / D1 guide as rules the agent follows (knowledge/regions/ASI.yaml)."""

import json
import random

import pytest

from conftest import LOGIN_OK
from fake_sim import FakeSimServer
from test_agent import CONFIG, NOW
from vault.agent import regions
from vault.agent.engine import Engine
from vault.agent.settings import deep_merge, load_rules
from vault.jobs.sync import _stamp, store_alphas
from vault.storage import db

RULES = load_rules()
PROFILE = regions.load("ASI", 1)
if PROFILE is None:       # a copy without that playbook file (the public edition ships none)
    pytest.skip("knowledge/regions/ASI.yaml is not part of this copy", allow_module_level=True)
OPS = ("rank", "zscore", "group_rank", "group_zscore", "group_neutralize", "ts_rank", "ts_zscore", "ts_delta", "ts_backfill",
       "ts_mean", "ts_covariance", "ts_av_diff", "winsorize", "vec_avg", "signed_power", "reverse", "densify",
       "group_cartesian_product", "scale", "divide", "ts_std_dev")


def check(name, result, limit=None, value=None, **more):
    return {"name": name, "result": result, "limit": limit, "value": value, **more}


def alpha(sharpe, *checks, turnover=0.15):
    return {"is": {"sharpe": sharpe, "turnover": turnover, "checks": list(checks)}}


# -- the rules themselves -------------------------------------------------------------------------------

def test_playbook_file_holds_the_guide():
    assert PROFILE and regions.load("ASI", 0) is None and regions.load("USA", 1) is None      # ASI delay 1 only
    assert PROFILE["settings"] == {"decay": 4, "truncation": 0.08, "maxTrade": "ON"}
    assert PROFILE["neutralization"]["start"] == ["SLOW", "COUNTRY"] and PROFILE["neutralization"]["watch"] == ["STATISTICAL"]
    assert set(PROFILE["datasets"]["first"]) >= {"fundamental23", "fundamental17", "analyst69", "model26", "model138", "shortinterest3"}
    assert PROFILE["datasets"]["avoid"] == ["analyst15", "earnings6"] and PROFILE["relaxed_checks"] == ["LOW_SHARPE", "LOW_FITNESS"]
    for template in PROFILE["templates"]:                      # every template of the guide fits the Power Pool limits
        filled = template["expr"].replace("{a}", "vec_avg(x)").replace("{b}", "y")
        assert regions.pp_counts(filled, RULES)["ok"], template["id"]
        assert regions.currency_safe(filled, {"x", "y"}), template["id"]
        assert regions.country_rank(filled) == filled, template["id"]


def test_rank_within_the_country_and_currency_hygiene():
    assert regions.country_rank("rank(ts_zscore(x, 20)) + zscore(rank(y)) * group_rank(z, industry)") == \
        "group_rank(ts_zscore(x, 20), country) + group_zscore(group_rank(y, country), country) * group_rank(z, industry)"
    assert regions.country_rank("rank(x, rate=0) - ts_rank(x, 20)") == "rank(x, rate=0) - ts_rank(x, 20)"   # only the one-argument form
    safe = lambda e: regions.currency_safe(e, regions.data_fields(e))  # noqa: E731
    assert safe("group_rank(ts_delta(ts_zscore(ebit / assets, 252), 252), country)")      # same-currency ratio
    assert safe("group_rank(ts_delta(sales, 20), country)")                               # compared within one country
    assert safe("scale(ts_rank(sales, 250))") and safe("group_zscore(divide(ebit, sales), industry)")
    assert not safe("scale(ts_delta(sales, 20))")                                         # a raw yen / won / dollar change across Asia
    assert not safe("ts_rank(sales, 20) * scale(cap)") and not safe("group_rank(sales, industry)")


def test_power_pool_counts_follow_the_rules_file():
    counts = regions.pp_counts("group_rank(ts_delta(ts_zscore(ts_backfill(ebit, 252) / assets, 252), 252), country)", RULES)
    assert (counts["operators"], counts["fields"], counts["ok"]) == (3, 2, True)          # ts_backfill is free, country is a group
    long = "group_rank(" * 9 + "x" + ", country)" * 9
    assert regions.pp_counts(long, RULES)["ok"] is False and regions.pp_counts("rank(a) + rank(b) + rank(c) + rank(d)", RULES)["ok"] is False


def test_gates_are_read_from_the_checks_and_power_pool_relaxes_two_of_them():
    expression = "group_rank(ts_delta(ts_zscore(ebit / assets, 252), 252), country)"
    checks = [check("LOW_SHARPE", "FAIL", 1.58, 1.3), check("LOW_FITNESS", "FAIL", 1.0, 0.7), check("LOW_ASI_JPN_SHARPE", "PASS", 1.0, 1.22),
              check("LOW_ROBUST_UNIVERSE_SHARPE.WITH_RATIO", "PASS", 1.17, 1.25, ratio=0.9),
              check("LOW_ROBUST_UNIVERSE_RETURNS", "PASS", 0.049, 0.0545, ratio=0.9), check("LOW_SUB_UNIVERSE_SHARPE", "PASS", 0.5, 0.9)]
    facts = regions.gate_facts(PROFILE, alpha(1.3, *checks), RULES, expression)
    assert facts["power_pool"] and not facts["hybrid"] and facts["blocking"] == [] and facts["japan"] == 1.22
    assert facts["robust_kept"] == pytest.approx(0.962, abs=0.001) and facts["robust_need"] == 0.9      # 1.25 of the 1.30 headline
    assert not regions.gate_facts(PROFILE, alpha(0.9, *checks), RULES, expression)["power_pool"]        # below the Power Pool Sharpe
    hybrid = [check("LOW_SHARPE", "PASS", 1.58, 2.0), check("LOW_FITNESS", "PASS", 1.0, 1.2), *checks[2:]]
    assert regions.gate_facts(PROFILE, alpha(2.0, *hybrid), RULES, expression)["hybrid"]                # passes Regular as well

    failing = [*checks[:2], check("LOW_ASI_JPN_SHARPE", "FAIL", 1.0, 0.4), check("LOW_ROBUST_UNIVERSE_SHARPE.WITH_RATIO", "FAIL", 2.09, 1.79, ratio=0.9),
               check("LOW_SUB_UNIVERSE_SHARPE", "FAIL", 0.9, 0.2)]
    facts = regions.gate_facts(PROFILE, alpha(2.32, *failing, turnover=0.45), RULES, expression)
    assert not facts["power_pool"] and facts["failed_gates"] == ["japan", "robust"] and facts["turnover_high"]
    assert facts["robust_kept"] == pytest.approx(0.771, abs=0.001)             # the comment's example: 1.79 of 2.32 is 77 %
    assert "LOW_SUB_UNIVERSE_SHARPE" in facts["blocking"] and "LOW_SHARPE" not in facts["blocking"]


def test_repairs_are_single_changes_in_the_guides_order():
    settings = {"neutralization": "STATISTICAL", "decay": 4, "truncation": 0.08, "maxTrade": "OFF"}
    facts = {"failed_gates": ["japan", "robust", "investability"], "turnover_high": False, "power_pool": False}
    expression = "rank(ts_zscore(ts_backfill(x, 60), 120))"
    four = {**PROFILE, "repairs_per_alpha": 4}
    fixes = regions.repairs(four, expression, settings, facts, ["SLOW", "COUNTRY", "STATISTICAL", "INDUSTRY"], RULES)
    labels = [label for _, _, label in fixes]
    assert labels[0] == "rank within the country instead of across Asia" and labels[1] == "neutralization STATISTICAL -> SLOW"
    assert labels[2] == "daily position-change control ON" and len(fixes) == 4
    assert len(regions.repairs(PROFILE, expression, settings, facts, ["SLOW", "COUNTRY", "STATISTICAL", "INDUSTRY"], RULES))         == PROFILE["repairs_per_alpha"] == 2
    for expr, new, _ in fixes:                                  # exactly one thing differs from the alpha that failed
        assert (expr != expression) + sum(new[k] != settings[k] for k in settings) == 1
        assert regions.pp_counts(expr, RULES)["ok"]
    # a neutralization I did not tick is never proposed
    only = regions.repairs(PROFILE, expression, settings, {**facts, "failed_gates": ["robust"]}, ["STATISTICAL", "CROWDING"], RULES)
    assert all(new["neutralization"] == "STATISTICAL" for _, new, _ in only)
    assert [label for _, _, label in only][0] == "inner group_zscore by country before the time-series step"
    assert only[0][0] == "rank(ts_zscore(group_zscore(ts_backfill(x, 60), country), 120))"
    # an alpha already at the limit of 8 operators gets no fix that adds one
    full = "group_rank(ts_rank(ts_delta(ts_zscore(ts_mean(ts_av_diff(winsorize(scale(x), std=4), 5), 5), 60), 5), 20), country)"
    assert regions.pp_counts(full, RULES)["operators"] == 8
    for expr, _, _ in regions.repairs(PROFILE, full, settings, facts, ["SLOW"], RULES):
        assert regions.pp_counts(expr, RULES)["operators"] <= 8


def test_neutralization_order_and_dataset_weights():
    assert regions.preferred_neutralization(PROFILE, {"SLOW", "COUNTRY", "CROWDING", "STATISTICAL"}) in ("SLOW", "COUNTRY")
    assert regions.preferred_neutralization(PROFILE, {"CROWDING", "REVERSION_AND_MOMENTUM", "STATISTICAL"}) in ("CROWDING", "REVERSION_AND_MOMENTUM")
    assert regions.preferred_neutralization(PROFILE, {"STATISTICAL", "FAST"}) == "FAST"            # STATISTICAL only when nothing else is left
    assert regions.dataset_weight(PROFILE, "analyst15", "analyst") == 0 and regions.dataset_weight(PROFILE, "fundamental23", "fundamental") == 3.0
    assert regions.dataset_weight(PROFILE, "sent9", "sentiment") == 0.4 and regions.dataset_weight(None, "analyst15", "analyst") == 1.0


# -- the agent in ASI ---------------------------------------------------------------------------------

JPN_OK = [check("LOW_ASI_JPN_SHARPE", "PASS", 1.0, 1.3), check("LOW_ROBUST_UNIVERSE_SHARPE.WITH_RATIO", "PASS", 1.2, 1.3, ratio=0.9)]
JPN_FAIL = [check("LOW_ASI_JPN_SHARPE", "FAIL", 1.0, 0.4), check("LOW_ROBUST_UNIVERSE_SHARPE.WITH_RATIO", "PASS", 1.6, 1.7, ratio=0.9)]


def asi_stats(expr, settings):
    if "ebit / assets" in expr:                       # the guide's first template: an edge below the Regular limits
        return {"sharpe": 1.35, "fitness": 0.7, "turnover": 0.12, "checks": JPN_OK}
    if "mdl_a" in expr:                               # my JPN alpha: works in ASI, but Japan fails while it ranks across Asia
        return {"sharpe": 1.8, "fitness": 1.1, "turnover": 0.2, "checks": JPN_OK if "country" in expr else JPN_FAIL}
    return {"sharpe": 0.2, "fitness": 0.05, "checks": JPN_FAIL}


@pytest.fixture
def asia(make_client, tmp_path):
    conn = db.connect(tmp_path / "brain.db")
    with db.Transaction(conn):
        for name in OPS:
            db.upsert(conn, "operators", _stamp({"name": name, "raw_json": "{}"}, NOW), ("name",))
        opts = [("region", "EQUITY", "", "ASI"), ("universe", "EQUITY", "ASI", "MINVOL1M"), ("delay", "EQUITY", "ASI", "1")]
        opts += [("neutralization", "EQUITY", "ASI", n) for n in ("SLOW", "COUNTRY", "CROWDING", "STATISTICAL", "SUBINDUSTRY", "INDUSTRY")]
        for option, it, region, value in opts:
            db.upsert(conn, "settings_options", _stamp({"option": option, "instrument_type": it, "region": region,
                                                        "value": value, "kind": "choice", "raw_json": "{}"}, NOW),
                      ("option", "instrument_type", "region", "value"))
        data = {"fundamental23": ("fundamental", [("ebit", 1.0), ("assets", 1.0), ("sales", 0.97), ("fnd_raw", 0.9)]),
                "analyst15": ("analyst", [("anl15_x", 0.9)]), "model9": ("model", [("mdl_a", 0.9), ("mdl_thin", 0.6)])}
        for dataset_id, (category, fields) in data.items():
            db.upsert(conn, "datasets", _stamp({"dataset_id": dataset_id, "instrument_type": "EQUITY", "region": "ASI", "delay": 1,
                                                "universe": "MINVOL1M", "field_count": len(fields), "category_id": category,
                                                "value_score": 3, "pyramid_multiplier": 1.1, "raw_json": "{}"}, NOW),
                      ("dataset_id", "instrument_type", "region", "delay", "universe"))
            for field_id, coverage in fields:
                db.upsert(conn, "datafields", _stamp({"field_id": field_id, "instrument_type": "EQUITY", "region": "ASI", "delay": 1,
                                                      "universe": "MINVOL1M", "dataset_id": dataset_id, "type": "MATRIX",
                                                      "coverage": coverage, "category_id": category,
                                                      "description": f"{field_id} value of {dataset_id}"}, NOW),
                          ("field_id", "instrument_type", "region", "delay", "universe"))
        base = {"delay": 1, "decay": 0, "neutralization": "SUBINDUSTRY", "truncation": 0.08, "pasteurization": "ON",
                "nanHandling": "ON", "unitHandling": "VERIFY", "maxTrade": "OFF", "testPeriod": "P2Y"}
        mine = [("JP1", "JPN", "TOP1600", "rank(ts_zscore(mdl_a, 60))"),              # compact and its field exists in ASI
                ("JP2", "JPN", "TOP1600", "rank(ts_zscore(jpn_only_field, 60))"),     # its field does not exist in ASI
                ("JP3", "JPN", "TOP1600", "rank(ts_zscore(mdl_thin, 60))"),           # its field is too sparse across Asia
                ("US1", "USA", "TOP3000", "rank(a) + rank(b) + rank(c) + rank(mdl_a)")]   # not compact: four fields
        store_alphas(conn, [{"id": alpha_id, "type": "REGULAR", "status": "ACTIVE", "dateSubmitted": "2026-01-01T00:00:00-05:00",
                             "settings": {**base, "region": region, "universe": universe}, "regular": {"code": code, "operatorCount": 2},
                             "is": {"sharpe": 2.0, "fitness": 1.3, "checks": []}} for alpha_id, region, universe, code in mine], "test", NOW)
    server = FakeSimServer(asi_stats)
    client, adapter = make_client([LOGIN_OK], handler=server.handler, allow_simulation=True)
    config = deep_merge(CONFIG, {"scope": {"targets": [{"region": "ASI", "delay": 1, "universe": "MINVOL1M"}],
                                           "include_categories": ["model"], "groups": ["subindustry"]},
                                 "playbooks": {"enabled": True, "regions": ["ASI"]}})
    return conn, client, server, config


def make(asia, clock, extra=None):
    conn, client, _, config = asia
    return Engine(conn, client, config=deep_merge(config, extra or {}), ideas=[], clock=clock, sleep=clock.sleep,
                  rng=random.Random(7), echo=lambda _m: None)


def test_asi_target_gets_the_guides_baseline(asia, clock):
    engine = make(asia, clock)
    engine.setup()
    target = engine.targets[0]
    assert (target.settings["decay"], target.settings["truncation"], target.settings["maxTrade"]) == (4, 0.08, "ON")
    assert target.settings["neutralization"] in ("SLOW", "COUNTRY") and target.groups == ["country", "market", "industry", "exchange"]
    assert target.neutralizations == {"SLOW", "COUNTRY", "CROWDING", "INDUSTRY"}          # the guide's lists; STATISTICAL is "watch"
    # what I tick on the dashboard wins, in the guide's order of preference
    mine = make(asia, clock, {"simulation": {"neutralizations": ["CROWDING", "STATISTICAL"]}})
    mine.setup()
    assert mine.targets[0].neutralizations == {"CROWDING", "STATISTICAL"} and mine.targets[0].settings["neutralization"] == "CROWDING"
    off = make(asia, clock, {"playbooks": {"enabled": False}})
    off.setup()
    assert off.targets[0].settings["maxTrade"] == "OFF" and off.playbook("ASI", 1) is None


def test_asi_candidates_are_shaped_by_the_playbook(asia, clock):
    conn = asia[0]
    engine = make(asia, clock)
    engine.setup()
    target = engine.targets[0]
    put = lambda expr, **kw: engine.enqueue(expr, dict(target.settings, **kw.pop("settings", {})), stage="style", idea_id=None,  # noqa: E731
                                            target=target, **{"field_id": "mdl_a", "dataset_id": "model9", **kw})
    with db.Transaction(conn):
        assert put("rank(ts_zscore(mdl_a, 60))", settings={"decay": 0, "maxTrade": "OFF", "truncation": 0.01})
        assert not put("scale(ts_delta(fnd_raw, 20))", field_id="fnd_raw", dataset_id="fundamental23")       # raw currency level
        assert not put("rank(ts_zscore(anl15_x, 60))", field_id="anl15_x", dataset_id="analyst15")           # sparse in ASI
        assert not put("group_rank(" * 9 + "ts_zscore(mdl_a, 5)" + ", country)" * 9)                         # over 8 operators
        assert put("scale(ts_zscore(mdl_a, 250))", settings={"decay": 60})
    rows = conn.execute("SELECT expression, settings_json FROM agent_candidates ORDER BY cand_id").fetchall()
    first, second = (json.loads(r["settings_json"]) for r in rows)
    assert rows[0]["expression"] == "group_rank(ts_zscore(mdl_a, 60), country)"            # ranked within the country
    assert (first["decay"], first["maxTrade"], first["truncation"]) == (4, "ON", 0.08) and second["decay"] == 10    # 4..10
    assert engine.diversity.refused == {"playbook: raw currency level across countries": 1,
                                        "playbook: dataset too sparse in this region": 1, "playbook: over the Power Pool limits": 1}
    # the guide's datasets are in scope although I ticked only the model category; the sparse one is not
    usable = {f["dataset_id"] for f in engine.lanes._usable_fields(target)}
    assert usable == {"fundamental23", "model9"} and "mdl_thin" not in {f["field_id"] for f in engine.lanes._usable_fields(target)}


def test_explorer_first_looks_fit_the_playbook(asia, clock):
    conn = asia[0]
    engine = make(asia, clock, {"explorer": {"enabled": True}, "quota": {"free_unused_fields": False}})
    engine.setup()
    target, x = engine.targets[0], engine.explorer
    # a raw level ranked inside an industry would mix currencies: it is ranked inside the country instead
    assert x.expression("group_rank({x}, {g})", "fnd_raw", "MATRIX", target) == "group_rank(ts_backfill(fnd_raw, 120), country)"
    # a form that is clean already keeps the industry
    assert x.expression("group_rank(ts_zscore({x}, 252), {g})", "fnd_raw", "MATRIX", target)         == "group_rank(ts_zscore(ts_backfill(fnd_raw, 120), 252), industry)"
    assert x.fill(10) == 5
    rows = conn.execute("SELECT expression, field_id FROM agent_candidates WHERE stage = 'explore'").fetchall()
    assert {r["field_id"] for r in rows} == {"ebit", "assets", "sales", "fnd_raw", "mdl_a"}        # sparse ones left out
    assert all(regions.currency_safe(r["expression"], regions.data_fields(r["expression"])) for r in rows)
    assert "playbook: raw currency level across countries" not in engine.diversity.refused
    # a form the playbook refuses does not cost the field its first look: the next form is tried
    conn.execute("DELETE FROM agent_candidates")
    again = make(asia, clock, {"explorer": {"enabled": True}, "quota": {"free_unused_fields": False}})
    again.setup()
    again.explorer.templates = lambda kind, free_only: [("raw", "ts_delta({x}, 21)"), ("own", "ts_zscore({x}, 126)")]
    again.explorer.usage["ts_zscore({x}, 126)"] = 9          # so the refused form comes first
    assert again.explorer.fill(10) == 5
    assert again.diversity.refused["playbook: raw currency level across countries"] == 5
    assert {r[0] for r in conn.execute("SELECT pattern FROM agent_candidates")} == {"ts_zscore({x}, 126)"}


def test_asi_run_guide_templates_ports_and_a_repair(asia, clock):
    conn, client, server, _ = asia
    engine = make(asia, clock)
    engine.setup()
    target = engine.targets[0]
    with db.Transaction(conn):
        assert regions.port(engine, target, PROFILE) == 1                    # only JP1: compact, field present and covered
        assert regions.fill_guide(engine, target, PROFILE, 4) >= 2
    queued = {r["stage"]: r["expression"] for r in conn.execute("SELECT stage, expression FROM agent_candidates")}
    assert queued["port"] == "rank(ts_zscore(mdl_a, 60))"                     # my JPN alpha, unchanged, as the first baseline
    assert conn.execute("SELECT 1 FROM agent_candidates WHERE expression = "
                        "'group_rank(ts_delta(ts_zscore(ebit / assets, 252), 252), country)' AND pattern = 'guide|profit_trend'").fetchone()
    engine.run(max_sims=40, stop_when_idle=True)

    sent = [p for batch in server.payloads for p in (batch if isinstance(batch, list) else [batch])]
    assert sent and all(p["settings"]["maxTrade"] == "ON" and 4 <= p["settings"]["decay"] <= 10 for p in sent)
    assert {p["settings"]["neutralization"] for p in sent} <= {"SLOW", "COUNTRY", "CROWDING", "INDUSTRY"}
    row = lambda where: dict(conn.execute(f"SELECT * FROM agent_candidates WHERE {where}").fetchone())  # noqa: E731
    # the guide's template: Sharpe 1.35 is below the Regular limit, but nothing else blocks: a Power Pool finalist
    guide = row("pattern = 'guide|profit_trend' AND expression LIKE '%ebit / assets%'")
    assert guide["verdict"] in ("passing", "unverified", "checking", "ready") and "LOW_SHARPE" in guide["fails"]
    facts = json.loads(guide["region_json"])
    assert facts["power_pool"] and not facts["hybrid"] and facts["japan"] == 1.3 and facts["operators"] == 3
    # the port failed Japan as it was; the single-change fix (rank within the country) passed and is the finalist of its field
    port = row("stage = 'port'")
    assert port["verdict"] not in ("passing", "ready", "candidate") and json.loads(port["region_json"])["failed_gates"] == ["japan"]
    fixes = conn.execute("SELECT idea_id, expression, verdict, round FROM agent_candidates WHERE stage = 'fix' AND parent_id = ?",
                         (port["cand_id"],)).fetchall()
    assert {f["idea_id"] for f in fixes} >= {"fix: rank within the country instead of across Asia"} and all(f["round"] == 1 for f in fixes)
    winner = [f for f in fixes if f["verdict"] in ("passing", "unverified", "checking", "ready")]
    assert len(winner) == 1 and "country" in winner[0]["expression"]         # one finalist per field; the others are siblings
    assert conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE stage = 'fix' AND round > 2").fetchone()[0] == 0


def test_revisit_gives_fixes_to_earlier_near_misses(asia, clock):
    conn = asia[0]
    engine = make(asia, clock)
    engine.setup()
    target = engine.targets[0]
    with db.Transaction(conn):
        store_alphas(conn, [{"id": "OLD1", "type": "REGULAR", "status": "UNSUBMITTED", "settings": {**target.settings, "maxTrade": "OFF"},
                             "regular": {"code": "rank(ts_zscore(mdl_a, 120))"},
                             "is": {"sharpe": 1.9, "fitness": 1.2, "checks": [check("LOW_SHARPE", "PASS", 1.58, 1.9), *JPN_FAIL]}}], "agent", NOW)
        conn.execute("INSERT INTO agent_candidates(sig, stage, status, verdict, alpha_id, expression, settings_json, region, delay, universe, "
                     "field_id, dataset_id, sharpe, fitness, turnover, fails, created_at, lane) VALUES ('old1', 'style', 'done', 'weak', 'OLD1', "
                     "'rank(ts_zscore(mdl_a, 120))', ?, 'ASI', 1, 'MINVOL1M', 'mdl_a', 'model9', 1.9, 1.2, 0.2, 'LOW_ASI_JPN_SHARPE', ?, 'style')",
                     (json.dumps({**target.settings, "maxTrade": "OFF"}), NOW))
        queued = regions.revisit(engine, target, PROFILE)
    assert queued >= 1
    labels = [r[0] for r in conn.execute("SELECT idea_id FROM agent_candidates WHERE stage = 'fix'")]
    assert "fix: rank within the country instead of across Asia" in labels
    with db.Transaction(conn):
        assert regions.revisit(engine, target, PROFILE) == 0                  # once per alpha


# -- fixes are judged by what they did, and held to a budget (4 Dec 2026) --------------------------------

def entry(tries, fixed, gain=0.0):
    return {"tries": tries, "fixed": fixed, "gains": [gain] * tries}


def test_a_fix_is_judged_by_what_it_did_here():
    assert regions.recipe_key("fix: truncation 0.08 -> 0.05") == regions.recipe_key("truncation 0.06 -> 0.05") == "truncation -> 0.05"
    assert regions.recipe_key("fix: neutralization STATISTICAL -> SLOW") == "neutralization -> SLOW"
    assert regions.recipe_key("outer group country -> market") == "outer group -> market"
    assert regions.gate_gap({"japan": 0.8, "japan_need": 1.0}, "japan") == pytest.approx(0.2)
    assert regions.gate_gap({"robust_kept": 0.84, "robust_need": 0.9}, "robust") == pytest.approx(0.06) and regions.gate_gap({}, "japan") is None

    settings = {"neutralization": "SLOW", "decay": 4, "truncation": 0.08, "maxTrade": "ON"}
    expression = "group_rank(ts_zscore(ts_backfill(x, 60), 120), country)"
    robust = {"failed_gates": ["robust"], "turnover_high": False, "power_pool": False, "robust_kept": 0.85, "robust_need": 0.9}
    guide = [label for _, _, label in regions.repairs({**PROFILE, "repairs_per_alpha": 4}, expression, settings, robust, ["SLOW"], RULES)]
    assert guide[0].startswith("inner group_zscore") and guide[1].startswith("convex") and "truncation 0.08 -> 0.05" in guide
    # measured: the liquidity tilt clears the gate most often, truncation and convex weights never did
    record = {("robust", "liquidity tilt: weight toward traded names"): entry(90, 24, 0.03),
              ("robust", "inner group_zscore by country before the time-series step"): entry(110, 25, 0.04),
              ("robust", "convex weights: signed_power 1.5"): entry(170, 5, 0.0),
              ("robust", "truncation -> 0.05"): entry(106, 0, 0.0), ("robust", "truncation -> 0.03"): entry(48, 0, 0.0)}
    learned = [label for _, _, label in regions.repairs({**PROFILE, "repairs_per_alpha": 4}, expression, settings, robust, ["SLOW"], RULES, record=record)]
    assert learned == ["liquidity tilt: weight toward traded names", "inner group_zscore by country before the time-series step"]
    # an empty record changes nothing but the order of nothing: the guide's own order
    assert [label for _, _, label in regions.repairs({**PROFILE, "repairs_per_alpha": 4}, expression, settings, robust, ["SLOW"], RULES, record={})] == guide

    # Japan: every fix of the guide was tried and cleared nothing, so an alpha far below the gate gets no fixes at all
    japan = {"failed_gates": ["japan", "robust"], "turnover_high": False, "power_pool": False, "japan": 0.4, "japan_need": 1.0,
             "robust_kept": 0.85, "robust_need": 0.9}
    flat = "ts_zscore(ts_backfill(x, 60), 120)"
    tried = {**record, **{("japan", key): entry(60, 1, 0.0) for key in (
        "rank within the country instead of across Asia", "outer group_rank by country", "outer group -> market",
        "outer group -> industry", "neutralization -> COUNTRY", "winsorize relaxed to std=5")},
        ("japan", "liquidity tilt: weight toward traded names"): entry(47, 2, 0.16)}
    assert regions.repairs(PROFILE, flat, settings, japan, ["SLOW", "COUNTRY"], RULES, record=tried) == []
    # ... but one that misses Japan by less than the liquidity tilt usually adds gets that fix, for Japan
    near = regions.repairs(PROFILE, flat, settings, {**japan, "japan": 0.9}, ["SLOW", "COUNTRY"], RULES, record=tried)
    assert [label for _, _, label in near][0] == "liquidity tilt: weight toward traded names" and len(near) <= 2
    # a fix not tried often enough yet is still given its chance
    assert regions.recipe_rate(None, None, regions.repair_budget(PROFILE)) == 0.25
    assert regions.recipe_rate(entry(19, 0), None, regions.repair_budget(PROFILE)) > 0
    assert regions.recipe_rate(entry(20, 0), 0.5, regions.repair_budget(PROFILE)) is None


def near_miss(conn, target, n, expression, facts, stage="style", parent=None, label=None, sharpe=1.9):
    conn.execute("INSERT INTO agent_candidates(sig, stage, status, verdict, alpha_id, expression, settings_json, region, delay, universe, "
                 "field_id, dataset_id, sharpe, fitness, turnover, fails, created_at, finished_at, lane, parent_id, round, idea_id, region_json) "
                 "VALUES (?, ?, 'done', 'promising', ?, ?, ?, 'ASI', 1, 'MINVOL1M', 'mdl_a', 'model9', ?, 1.2, 0.2, 'LOW_ASI_JPN_SHARPE', ?, ?, ?, ?, ?, ?, ?)",
                 (f"nm{n}", stage, f"NM{n}", expression, json.dumps(target.settings), sharpe, NOW, NOW, stage, parent,
                  1 if stage == "fix" else 0, label, json.dumps(facts)))
    return conn.execute("SELECT * FROM agent_candidates WHERE sig = ?", (f"nm{n}",)).fetchone()


def test_fixes_have_a_budget_per_field_and_stop_when_they_do_not_help(asia, clock):
    conn = asia[0]
    engine = make(asia, clock)
    engine.setup()
    target = engine.targets[0]
    facts = {"failed_gates": ["japan"], "turnover_high": False, "power_pool": False, "japan": 0.4, "japan_need": 1.0,
             "robust_kept": 0.95, "robust_need": 0.9}
    budget = regions.repair_budget(PROFILE)
    assert budget["per_field"] == 6 and PROFILE["repairs_per_alpha"] == 2
    queued = []
    with db.Transaction(conn):
        for n in range(8):                                   # eight near misses, all on the field mdl_a
            row = near_miss(conn, target, n, f"ts_zscore(ts_backfill(mdl_a, 60), {100 + n})", facts)
            queued.append(engine.repair(row, PROFILE, facts, 1.9))
    assert sum(queued) == 6 and queued[:3] == [2, 2, 2] and queued[3:] == [0] * 5        # three alphas got fixes, then the field's budget is used
    assert conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE stage = 'fix'").fetchone()[0] == 6
    assert engine.fix_notes["fix budget of the field used up"] == 5
    assert all(68 <= r[0] < 69 for r in conn.execute("SELECT priority FROM agent_candidates WHERE stage = 'fix'"))
    assert any("single-change fixes spent on this field" in r[0] for r in conn.execute("SELECT message FROM agent_events"))
    # a new engine reads the same budget from the database
    again = make(asia, clock)
    again.setup()
    with db.Transaction(conn):
        row = near_miss(conn, target, 20, "ts_zscore(ts_backfill(mdl_a, 60), 150)", facts)
        assert again.repair(row, PROFILE, facts, 1.9) == 0

    # another field: a fixed version is fixed once more only when the first fix moved its gate
    with db.Transaction(conn):
        parent = near_miss(conn, target, 30, "ts_zscore(ts_backfill(ebit / assets, 60), 120)", facts)
        same = near_miss(conn, target, 31, "group_rank(ts_zscore(ts_backfill(ebit / assets, 60), 120), country)", facts, stage="fix",
                         parent=parent["cand_id"], label="fix: outer group_rank by country")
        assert again.repair(same, PROFILE, facts, 1.9) == 0
        assert again.fix_notes["a fix that did not move its gate is not fixed again"] == 1
        better = near_miss(conn, target, 32, "group_rank(ts_zscore(ts_backfill(ebit / assets, 60), 121), country)", {**facts, "japan": 0.7},
                           stage="fix", parent=parent["cand_id"], label="fix: outer group_rank by country")
        assert again.repair(better, PROFILE, {**facts, "japan": 0.7}, 1.9) >= 1

    # the record is read from the fixes themselves: the two fixes above, one of them moved Japan by 0.3, none cleared it
    since = "2000-01-01T00:00:00"
    record = regions.repair_record(conn, "ASI", 1, since)
    assert record[("japan", "outer group_rank by country")]["tries"] == 2 and record[("japan", "outer group_rank by country")]["fixed"] == 0
    assert sorted(round(g, 2) for g in record[("japan", "outer group_rank by country")]["gains"]) == [0.0, 0.3]
    # the day's budget for all fixes together
    tight = make(asia, clock, {"quota": {"simulations_per_day": 50}})           # 8 % of 50 = 4 fixes a day, more are queued already
    tight.setup()
    with db.Transaction(conn):
        row = near_miss(conn, target, 40, "ts_zscore(ts_backfill(sales / assets, 60), 120)", facts)
        assert tight.repair(row, PROFILE, facts, 1.9) == 0 and tight.fix_notes["fix budget of the day used up"] == 1


def test_one_field_cannot_take_the_day_whatever_the_lane(asia, clock):
    conn = asia[0]
    engine = make(asia, clock, {"diversity": {"max_sims_per_field_per_day": 5, "max_sims_per_field_ever": 9}})
    engine.setup()
    target = engine.targets[0]
    kw = dict(idea_id="h", target=target, dataset_id=None)
    with db.Transaction(conn):
        # research hypotheses carry no field of their own: the field is read from the expression
        ok = [engine.enqueue(f"group_rank(ts_zscore(ts_backfill(mdl_a, 60), {100 + n}), country)", target.settings, stage="hypothesis", **kw)
              for n in range(7)]
        assert ok == [True] * 5 + [False] * 2 and engine.last_refusal == "diversity: field today"
        # with a second field in the expression it is still the same field; a price helper does not count as one
        assert not engine.enqueue("group_rank(ts_zscore(ts_backfill(mdl_a, 60), 90) + ts_rank(ebit / assets, 60), country)",
                                  target.settings, stage="nugget", **kw)
        assert engine.enqueue("group_rank(ts_rank(ebit / assets, 60), country) * (0.5 + group_rank(adv20, country))",
                              target.settings, stage="nugget", **kw), engine.last_refusal
        # a test of a finalist is not search and is never capped
        assert engine.enqueue("group_rank(ts_zscore(ts_backfill(mdl_a, 60), 84), country)", target.settings, stage="robust", **kw)
    assert engine.diversity.refused["field today"] == 3 and engine.diversity.summary()["top_field"] == ["mdl_a", 5]
    # the next day the field may be used again, until the cap over all days
    with db.Transaction(conn):
        conn.execute("UPDATE agent_candidates SET status = 'done', sim_day = '2000-01-01' WHERE status = 'queued'")
        engine.diversity._day = None                         # a new day: today's counts are read again
        later = [engine.enqueue(f"group_rank(ts_zscore(ts_backfill(mdl_a, 60), {200 + n}), country)", target.settings, stage="style",
                                field_id="mdl_a", **kw) for n in range(6)]
    assert later == [True] * 4 + [False] * 2 and engine.last_refusal == "diversity: field used up"


def test_dashboard_marks_alphas_that_passed_every_check_and_shows_what_fixes_did(asia, clock, tmp_path):
    from dataclasses import replace
    from conftest import test_settings
    from vault.dashboard.server import Api
    conn = asia[0]
    engine = make(asia, clock)
    engine.setup()
    target = engine.targets[0]
    facts = {"failed_gates": ["japan"], "turnover_high": False, "power_pool": False, "japan": 0.4, "japan_need": 1.0}
    with db.Transaction(conn):
        parent = near_miss(conn, target, 1, "ts_zscore(ts_backfill(mdl_a, 60), 120)", facts)
        near_miss(conn, target, 2, "group_rank(ts_zscore(ts_backfill(mdl_a, 60), 120), country)", {**facts, "failed_gates": [], "japan": 1.2},
                  stage="fix", parent=parent["cand_id"], label="fix: outer group_rank by country")
        conn.execute("UPDATE agent_candidates SET fails = '', sim_day = ? WHERE sig = 'nm2'", (engine.today(),))
    engine.heartbeat("running")
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "agent.yaml").write_text("scope: {targets: [{region: ASI, delay: 1, universe: MINVOL1M}]}", encoding="utf-8")
    base = test_settings()
    api = Api(replace(base, root=tmp_path, auth=replace(base.auth, session_file=str(tmp_path / "none.json"))))
    api.conn = lambda: db.connect(tmp_path / "brain.db")
    blue = api.candidates("allpass", 50)["rows"]
    assert [r["expression"] for r in blue] == ["group_rank(ts_zscore(ts_backfill(mdl_a, 60), 120), country)"] and blue[0]["all_pass"]
    recent = {r["alpha_id"]: r["all_pass"] for r in api.candidates("recent", 50)["rows"]}
    assert recent == {"NM1": False, "NM2": True}                      # the one that still fails Japan is not blue
    # the Alphas tab: how many alphas each main list holds, the data category of each, filters and a CSV file
    category = conn.execute("SELECT category_id FROM datasets WHERE dataset_id = 'model9' LIMIT 1").fetchone()[0]
    listed = api.candidates("allpass", 50)
    assert listed["counts"] == {"allpass": 1, "ready": 0, "screening": 0} and listed["total"] == 1
    assert blue[0]["category"] == category and listed["categories"] == [category] and listed["regions"] == ["ASI"]
    assert [r["alpha_id"] for r in api.candidates("recent", 50, category=category, sort="sharpe")["rows"]] == ["NM1", "NM2"]
    assert api.candidates("recent", 50, category="no such category")["rows"] == []
    assert api.candidates("recent", 50, region="USA")["total"] == 0
    assert [r["alpha_id"] for r in api.candidates("recent", 50, q="GROUP_RANK")["rows"]] == ["NM2"]      # an operator
    assert [r["alpha_id"] for r in api.candidates("recent", 50, q="nm1")["rows"]] == ["NM1"]             # an alpha id
    assert api.candidates("recent", 50, q="mdl_a")["total"] == 2 and api.candidates("recent", 50, q="mdl%a")["total"] == 0
    # the report: the same vault, counted for the last days
    from vault.agent import reporter
    rep = reporter.build(conn, engine.today(), 1)
    assert rep["totals"] == {"simulated": 1, "done": 1, "failed": 0, "passed": 1, "ready": 0}       # NM1 has no sim day
    assert [b["alpha_id"] for b in rep["best"]] == ["NM2"] and rep["best"][0]["category"] == category
    assert rep["categories"] == [{"name": category, "sims": 1, "passed": 1, "best": 1.9, "rate": 1.0}]
    assert rep["regions"][0]["name"] == "ASI D1" and rep["checks"] == []
    assert any("none is marked ready yet" in n for n in rep["notes"])
    text = reporter.markdown(rep)
    assert text.startswith("# Alpha Vault report: today") and "| NM2 | ASI D1 MINVOL1M |" in text and "## By data category" in text
    conn.execute("UPDATE agent_candidates SET sim_day = ?, fails = 'LOW_ASI_JPN_SHARPE,LOW_FITNESS' WHERE sig = 'nm1'", (engine.today(),))
    rep = reporter.build(conn, engine.today(), 7)
    assert rep["totals"]["simulated"] == 2 and rep["checks"][0] in ({"check": "LOW_ASI_JPN_SHARPE", "count": 1}, {"check": "LOW_FITNESS", "count": 1})
    assert reporter.build(conn, "2020-01-01", 1)["notes"][0].startswith("No simulation was started")
    shown = api.report(1)
    assert shown["best"][0]["url"].endswith("/NM2") and shown["markdown"].startswith("# Alpha Vault report")
    conn.execute("UPDATE agent_candidates SET sim_day = NULL, fails = 'LOW_ASI_JPN_SHARPE' WHERE sig = 'nm1'")
    # an agent that was started from the SuperAlpha tab runs the lab only: Start (or Resume) at the top switches the
    # regular alphas on in that running agent, and starts no second one
    engine.regular = False
    engine.heartbeat("running")
    spawned = []
    api._spawn = lambda *a, **k: spawned.append(1)
    for action in ("start", "resume"):
        conn.execute("DELETE FROM agent_state WHERE key = 'regular_desired'")
        said = api.agent_action(action)
        assert said["ok"] and said["message"].startswith("Regular alphas switched on")
        assert conn.execute("SELECT value FROM agent_state WHERE key = 'regular_desired'").fetchone()[0] == "run"
    engine.regular = True
    engine.heartbeat("running")
    assert api.agent_action("resume")["message"] == "resume requested." and not spawned
    lines = api.candidates_csv("recent", q="group_rank").strip().split("\n")
    assert lines[0].startswith("alpha_id,region,delay,universe,category,") and len(lines) == 2
    assert lines[1].startswith(f"NM2,ASI,1,MINVOL1M,{category},model9,mdl_a,1.9,")
    view = api.explore_view()
    assert view["fixes"] == [{"region": "ASI", "gate": "japan", "fix": "outer group_rank by country", "tries": 1, "fixed": 1,
                              "gain": 0.8, "used": True, "judged": False}]
    assert view["field_caps"] == {"per_day": 12, "ever": 40} and view["top_fields"][0]["field_id"] == "mdl_a"
    assert view["top_fields"][0]["passed"] == 1 and view["fields_today"] == 1


def test_data_that_keeps_failing_the_gates_is_drawn_less(asia, clock):
    conn = asia[0]
    engine = make(asia, clock)
    engine.setup()
    target = engine.targets[0]
    passed = {"failed_gates": [], "turnover_high": False, "power_pool": True}
    failed = {"failed_gates": ["japan"], "turnover_high": False, "power_pool": False}
    with db.Transaction(conn):
        for n in range(40):                       # model9: 20 alphas with an edge, none passed Japan; fundamental23: 16 of 20 did
            near_miss(conn, target, 500 + n, f"x{n}", failed if n < 20 or n >= 36 else passed)
        conn.execute("UPDATE agent_candidates SET dataset_id = 'fundamental23' WHERE sig IN (%s)" % ", ".join(f"'nm{500 + n}'" for n in range(20, 40)))
        near_miss(conn, target, 600, "y", failed)
        conn.execute("UPDATE agent_candidates SET dataset_id = 'analyst15b' WHERE sig = 'nm600'")
    record = regions.gate_record(conn, "ASI", 1, "MINVOL1M", 1.0, "2000-01-01")
    assert record == {"model9": [20, 0], "fundamental23": [20, 16], "analyst15b": [1, 0]}
    assert regions.gate_factor(record, "model9", PROFILE) == 0.3                         # the floor: drawn less, never dropped
    assert regions.gate_factor(record, "fundamental23", PROFILE) > 1.8
    assert regions.gate_factor(record, "analyst15b", PROFILE) == 1.0                     # one alpha says nothing yet
    assert regions.gate_factor({}, "model9", PROFILE) == 1.0
    co = target.combo
    assert engine.dataset_weight(PROFILE, co, "model9", "model") == pytest.approx(0.3 * regions.dataset_weight(PROFILE, "model9", "model"))
    assert engine.dataset_weight(PROFILE, co, "analyst15", "analyst") == 0                # the guide's "too sparse" stays zero
    assert engine.dataset_weight(None, co, "model9", "model") == 1.0                      # a region without a playbook: untouched


# -- max trade is my choice; alphas that pass the gates get a tag (4 Dec 2026) ----------------------------

GATE_TAGS = [{"tag": "ASI_PASS", "region": "ASI", "min_sharpe": 1.0, "gates": ["robust", "japan"]},
             {"tag": "ASI_ROBUST", "region": "ASI", "min_sharpe": 1.0, "gates": ["robust"]}]
ROBUST_FAIL = [check("LOW_ASI_JPN_SHARPE", "PASS", 1.0, 1.3), check("LOW_ROBUST_UNIVERSE_SHARPE.WITH_RATIO", "FAIL", 1.6, 0.9, ratio=0.9)]


def sent_payloads(server):
    return [p for batch in server.payloads for p in (batch if isinstance(batch, list) else [batch])]


def test_max_trade_is_my_choice_and_a_fix_may_still_switch_it_on(asia, clock):
    conn = asia[0]
    form = "group_rank(ts_zscore(ts_backfill(mdl_a, 60), {}), country)"
    put = lambda engine, n, stage, value: engine.enqueue(  # noqa: E731
        form.format(n), {**engine.targets[0].settings, "maxTrade": value}, stage=stage, idea_id=None, target=engine.targets[0],
        field_id="mdl_a", dataset_id="model9")
    stored = lambda n: json.loads(conn.execute("SELECT settings_json FROM agent_candidates WHERE expression = ?",  # noqa: E731
                                               (form.format(n),)).fetchone()[0])["maxTrade"]
    on = make(asia, clock)                                   # the default: ON, the guide's baseline
    on.setup()
    with db.Transaction(conn):
        assert on.apply_max_trade_choice() == 0
        assert put(on, 100, "style", "OFF") and stored(100) == "ON"

    off = make(asia, clock, {"playbooks": {"max_trade": False}})
    off.setup()
    target = off.targets[0]
    assert (target.settings["maxTrade"], target.settings["decay"], target.settings["truncation"]) == ("OFF", 4, 0.08)
    with db.Transaction(conn):
        assert off.apply_max_trade_choice() == 1             # the one queued with ON is cancelled; the lanes queue new ones
        assert put(off, 101, "style", "ON") and stored(101) == "OFF"
        assert put(off, 102, "fix", "ON") and stored(102) == "ON"       # the guide's fix for investability and turnover
        assert put(off, 103, "fix", "OFF") and stored(103) == "OFF"
    assert conn.execute("SELECT status, error FROM agent_candidates WHERE expression = ?", (form.format(100),)).fetchone()[:] == \
        ("cancelled", "max trade is now OFF")
    # switched back on the dashboard while the agent runs: queued search with OFF goes, fixes stay as they are
    off.cfg["playbooks"]["max_trade"] = True
    with db.Transaction(conn):
        assert off.apply_max_trade_choice() == 1 and off.apply_max_trade_choice() == 0
    assert target.settings["maxTrade"] == "ON"
    status = dict(conn.execute("SELECT expression, status FROM agent_candidates").fetchall())
    assert [status[form.format(n)] for n in (101, 102, 103)] == ["cancelled", "queued", "queued"]
    assert any("max trade (daily position-change control) is ON" in r[0] for r in conn.execute("SELECT message FROM agent_events"))


def test_with_max_trade_off_the_agent_simulates_with_it_off(asia, clock):
    conn, _, server, _ = asia
    engine = make(asia, clock, {"playbooks": {"max_trade": False}})
    engine.setup()
    with db.Transaction(conn):
        assert regions.port(engine, engine.targets[0], PROFILE) == 1
        assert regions.fill_guide(engine, engine.targets[0], PROFILE, 4) >= 2
    engine.run(max_sims=40, stop_when_idle=True)
    sent = sent_payloads(server)
    assert len(sent) >= 3 and {p["settings"]["maxTrade"] for p in sent} == {"OFF"}
    assert all(4 <= p["settings"]["decay"] <= 10 for p in sent)          # the rest of the playbook is unchanged


def test_gate_tag_rules():
    passed = {"failed_gates": [], "japan": 1.2, "robust_kept": 0.95}
    assert regions.gate_tags(GATE_TAGS, "ASI", 1.4, passed) == ["ASI_PASS"]
    assert regions.gate_tags(GATE_TAGS, "ASI", 1.4, {**passed, "failed_gates": ["japan"], "japan": 0.4}) == ["ASI_ROBUST"]
    assert regions.gate_tags(GATE_TAGS, "ASI", 1.4, {**passed, "japan": None}) == ["ASI_ROBUST"]       # Japan not reported: not a pass
    assert regions.gate_tags(GATE_TAGS, "ASI", 1.4, {**passed, "failed_gates": ["robust"], "robust_kept": 0.5}) == []
    assert regions.gate_tags(GATE_TAGS, "ASI", 1.4, {"failed_gates": [], "japan": None, "robust_kept": None}) == []
    assert regions.gate_tags(GATE_TAGS, "ASI", 1.0, passed) == [] and regions.gate_tags(GATE_TAGS, "ASI", None, passed) == []   # above 1
    assert regions.gate_tags(GATE_TAGS, "USA", 1.4, passed) == [] and regions.gate_tags([], "ASI", 1.4, passed) == []
    assert regions.gate_tags(GATE_TAGS, "ASI", 1.4, None) == []
    # a turnover or investability failure does not take the tag away: the tag says which gates it names
    assert regions.gate_tags(GATE_TAGS, "ASI", 1.4, {**passed, "failed_gates": ["turnover"]}) == ["ASI_PASS"]


def test_alphas_that_pass_the_gates_get_a_tag_with_their_properties(asia, clock):
    conn, _, server, _ = asia
    engine = make(asia, clock, {"properties": {"enabled": True, "per_loop": 50, "gate_tags": GATE_TAGS, "category_tag": False}})
    engine.setup()
    with db.Transaction(conn):
        regions.port(engine, engine.targets[0], PROFILE)
        regions.fill_guide(engine, engine.targets[0], PROFILE, 4)
    engine.run(max_sims=40, stop_when_idle=True)
    while engine.properties_step():
        pass
    rows = [dict(r) for r in conn.execute("SELECT alpha_id, stage, pattern, expression, sharpe, tags_set, props_status "
                                          "FROM agent_candidates WHERE status = 'done' AND alpha_id IS NOT NULL")]
    assert rows and all(r["props_status"] == "done" for r in rows)
    guide = next(r for r in rows if r["pattern"] == "guide|profit_trend" and "ebit / assets" in r["expression"])
    assert guide["tags_set"] == "alpha_vault,ASI_PASS"                     # Sharpe 1.35, Japan and the robust universe passed
    body = server.patches[guide["alpha_id"]]
    assert body["tags"] == ["alpha_vault", "ASI_PASS"] and body["regular"]["description"] and set(body) == {"tags", "regular"}
    port = next(r for r in rows if r["stage"] == "port")
    assert port["tags_set"] == "alpha_vault,ASI_ROBUST"                    # Sharpe 1.8, robust universe passed, Japan failed
    for r in rows:
        if r["sharpe"] <= 1.0 or r["stage"] == "robust":                   # weak ones and neighbours of a finalist: no gate tag
            assert r["tags_set"] == "alpha_vault" and server.patches[r["alpha_id"]]["tags"] == ["alpha_vault"]
    assert any(r["sharpe"] <= 1.0 for r in rows)


def test_alphas_simulated_earlier_get_the_tag_added_and_keep_their_own_tags(asia, clock, tmp_path):
    from dataclasses import replace
    from conftest import test_settings
    from vault.dashboard.server import Api
    conn, _, server, _ = asia
    engine = make(asia, clock, {"properties": {"enabled": True, "per_loop": 2, "gate_tags": GATE_TAGS, "category_tag": False}})
    engine.setup()
    target = engine.targets[0]
    old = [(1, 1.35, JPN_OK), (2, 1.8, JPN_FAIL), (3, 1.8, ROBUST_FAIL), (4, 1.35, JPN_OK), (5, 0.9, JPN_OK)]
    with db.Transaction(conn):
        store_alphas(conn, [{"id": f"NM{n}", "type": "REGULAR", "status": "UNSUBMITTED", "settings": target.settings,
                             "regular": {"code": f"ts_zscore(ts_backfill(mdl_a, 60), {100 + n})"},
                             "is": {"sharpe": sharpe, "fitness": 1.2, "turnover": 0.2,
                                    "checks": [check("LOW_SHARPE", "PASS", 1.58, sharpe), *checks]}} for n, sharpe, checks in old], "agent", NOW)
        for n, sharpe, _ in old:      # simulated before the playbook kept the gates: no region_json, properties already set
            near_miss(conn, target, n, f"ts_zscore(ts_backfill(mdl_a, 60), {100 + n})", None, sharpe=sharpe)
        conn.execute("UPDATE agent_candidates SET region_json = NULL, props_status = 'done', tags_set = NULL")
        conn.execute("UPDATE agent_candidates SET props_status = NULL WHERE sig = 'nm4'")        # never had its properties set: left alone
    server.alphas["NM1"] = {"id": "NM1", "tags": ["mine", "alpha_vault"]}       # a tag I put on it by hand
    server.alphas["NM2"] = {"id": "NM2", "tags": []}
    status = lambda: dict(conn.execute("SELECT alpha_id, props_status FROM agent_candidates").fetchall())  # noqa: E731

    assert engine.gate_tag_backfill() == 2                    # read from the checks the vault holds
    assert status() == {"NM1": "retag", "NM2": "retag", "NM3": "done", "NM4": None, "NM5": "done"}
    assert engine.properties_step() == 1 and len(server.patches) == 1          # two requests a loop: read one alpha's tags, write them
    assert engine.properties_step() == 1 and engine.properties_step() == 0
    assert server.patches == {"NM1": {"tags": ["mine", "alpha_vault", "ASI_PASS"]},       # my tag is kept, no new description
                              "NM2": {"tags": ["alpha_vault", "ASI_ROBUST"]}}
    done = {r["alpha_id"]: (r["props_status"], r["tags_set"], r["region_json"]) for r in conn.execute("SELECT * FROM agent_candidates")}
    assert done["NM1"] == ("done", "mine,alpha_vault,ASI_PASS", None) and done["NM2"] == ("done", "alpha_vault,ASI_ROBUST", None)
    assert any("2 alphas simulated earlier meet a gate tag" in r[0] for r in conn.execute("SELECT message FROM agent_events"))
    clock.sleep(120)
    assert engine.gate_tag_backfill() == 0 and len(server.patches) == 2        # walked once per set of rules
    # an alpha that is gone from the platform is not asked for again
    conn.execute("UPDATE agent_candidates SET props_status = 'retag' WHERE sig = 'nm3'")
    assert engine.properties_step() == 0 and status()["NM3"] == "failed"

    # the dashboard lists them
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "agent.yaml").write_text(
        "properties:\n  gate_tags:\n    - {tag: ASI_PASS, region: ASI, gates: [robust, japan]}\n    - {tag: ASI_ROBUST, region: ASI, gates: [robust]}\n",
        encoding="utf-8")
    base = test_settings()
    api = Api(replace(base, root=tmp_path, auth=replace(base.auth, session_file=str(tmp_path / "none.json"))))
    api.conn = lambda: db.connect(tmp_path / "brain.db")
    assert {r["alpha_id"]: r["tags"] for r in api.candidates("tagged", 50)["rows"]} == \
        {"NM1": ["mine", "alpha_vault", "ASI_PASS"], "NM2": ["alpha_vault", "ASI_ROBUST"]}
    assert all(r["max_trade"] == "ON" for r in api.candidates("recent", 50)["rows"])
