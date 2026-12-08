"""Explorer lane, scheduler, quota book, error analyst and idea memory."""

import json
import random
import re
from datetime import datetime, timedelta, timezone

import pytest

from conftest import LOGIN_OK
from fake_sim import FakeSimServer, make_alpha
from test_agent import CONFIG
from vault.agent.analyst import classify, preflight
from vault.agent.engine import Engine
from vault.agent.explorer import coverage_report, family_of
from vault.agent.memory import idea_key
from vault.agent.platform_rules import SignatureBook
from vault.agent.quota import daily_header
from vault.agent.research import exclusion_reason, shortlist_fields
from vault.agent.settings import deep_merge
from vault.agent.simulator import SimResult, SimulationPool
from vault.agent.style import HELPER_FIELDS
from vault.jobs.sync import _stamp
from vault.storage import db

STAMP = "2026-11-20T00:00:00+00:00"                       # when the data fields were downloaded
T0 = datetime(2026, 12, 1, 11, 0, tzinfo=timezone.utc)    # 06:00 in the quota day (UTC-5): three quarters of it left
OPS = {"ts_backfill": "ts_backfill(x,lookback = d, k=1)", "vec_avg": "vec_avg(x)", "vec_sum": "vec_sum(x)",
       "ts_zscore": "ts_zscore(x, d)", "ts_delta": "ts_delta(x, d)", "ts_rank": "ts_rank(x, d, constant = 0)",
       "ts_mean": "ts_mean(x, d)", "ts_delay": "ts_delay(x, d)", "ts_decay_linear": "ts_decay_linear(x, d, dense = false)",
       "ts_quantile": "ts_quantile(x, d, driver = gaussian)", "group_neutralize": "group_neutralize(x, group)",
       "group_rank": "group_rank(x, group)", "rank": "rank(x, rate=2)", "abs": "abs(x)", "winsorize": "winsorize(x, std=4)"}
UNIVERSES = ("TOP3000", "TOP1000", "TOP500")
# field, dataset, type, coverage, description, alphas on the platform in TOP3000 (none anywhere else)
FIELDS = [
    ("ana1_hotrev_fy1", "ana1", "MATRIX", 0.95, "Analyst revision of the earnings estimate, fiscal year 1", 7),
    ("ana1_hotrev_fy2", "ana1", "MATRIX", 0.90, "Analyst revision of the earnings estimate, fiscal year 2", 3),
    ("ana1_hotrev_fy3", "ana1", "MATRIX", 0.85, "Analyst revision of the earnings estimate, fiscal year 3", 3),
    ("ana1_hotrev_fy4", "ana1", "MATRIX", 0.80, "Analyst revision of the earnings estimate, fiscal year 4", 3),
    ("ana1_hotrev_fy5", "ana1", "MATRIX", 0.75, "Analyst revision of the earnings estimate, fiscal year 5", 3),
    ("ana1_hotrev_fy6", "ana1", "MATRIX", 0.70, "Analyst revision of the earnings estimate, fiscal year 6", 3),
    ("ana1_eps_1m", "ana1", "MATRIX", 0.90, "Mean analyst estimate of earnings per share, one month ago", 4),
    ("ana1_eps_3m", "ana1", "MATRIX", 0.85, "Mean analyst estimate of earnings per share, three months ago", 4),
    ("ana1_eps_6m", "ana1", "MATRIX", 0.80, "Mean analyst estimate of earnings per share, six months ago", 4),
    ("fnd1_sales", "fnd1", "MATRIX", 0.90, "Net sales of the last fiscal year", 0),
    ("fnd1_assets", "fnd1", "MATRIX", 0.90, "Total assets at the end of the fiscal year", 0),
    ("fnd1_negdebt", "fnd1", "MATRIX", 0.90, "Total debt at the end of the fiscal year", 6),
    ("fnd1_capex", "fnd1", "MATRIX", 0.90, "Capital expenditure of the last fiscal year", 2),
    ("fnd1_thin", "fnd1", "MATRIX", 0.20, "Rarely reported balance sheet item", 0),
    ("mdl1_quality", "mdl1", "MATRIX", 0.90, "Model score of earnings quality", 0),
    ("mdl1_starvalue", "mdl1", "MATRIX", 0.90, "Model score of value", 5),
    ("mdl1_growth", "mdl1", "MATRIX", 0.90, "Model score of growth", 1),
    ("nws1_buzz", "nws1", "VECTOR", 0.80, "News volume of each story about the company", 0),
    ("nws1_tone", "nws1", "VECTOR", 0.80, "News sentiment of each story about the company", 3),
    ("nws1_boomvec", "nws1", "VECTOR", 0.80, "News relevance of each story about the company", 2),
    ("opt1_iv30", "opt1", "MATRIX", 0.70, "Implied volatility of options expiring in 30 days", 9),
    ("opt1_iv60", "opt1", "MATRIX", 0.70, "Implied volatility of options expiring in 60 days", 9),
    ("opt1_pc30", "opt1", "MATRIX", 0.70, "Put call ratio of options expiring in 30 days", 9),
]
CATEGORY = {"ana1": "analyst", "fnd1": "fundamental", "mdl1": "model", "nws1": "news", "opt1": "option"}
FREE_HERE = {f[0] for f in FIELDS if f[5] == 0 and f[3] >= 0.5}       # no alphas in my universe: not counted
FAMILIES = 14                                                         # name families among the usable fields
_FIELD = re.compile(r"\b(?:ana1|fnd1|mdl1|nws1|opt1)_\w+")

XCFG = deep_merge(CONFIG, {
    "quota": {"simulations_per_day": 30, "free_unused_fields": True, "free_list_since": "2026-11-17",
              "free_list_locked_until": "2026-12-06", "free_auto_refresh": False},
    "simulation": {"max_concurrent": 4, "batch_size": 5, "settings_from_history": False},
    "scope": {"skip_fields_i_used": False},
    "playbooks": {"enabled": False},
    "explorer": {"enabled": True, "paid_share": 0.5},
    "diversity": {"max_share_per_dataset": 1.0},        # the per-dataset share of the day has its own tests
    "scheduler": {"enabled": True, "top_up_seconds": 0, "plan_seconds": 0},
    "memory": {"enabled": True},
})


def _sign(expr: str) -> int:
    text, sign = expr.replace(" ", ""), 1
    while text.startswith("-"):
        sign, text = -sign, text[1:].removeprefix("(")
    return sign


def stats_fn(expr, settings):
    """hot = a signal, neg = a signal with the wrong sign, star = passes every check, boom = too heavy to run."""
    if "boom" in expr:
        return {"error": "Your simulation probably took too much resource."}
    sign = _sign(expr)
    if "star" in expr:
        return {"sharpe": 2.0 * sign, "fitness": 1.3 * sign}
    if "hot" in expr:
        return {"sharpe": 1.0 * sign, "fitness": 0.6 * sign}
    if "neg" in expr:
        return {"sharpe": -1.2 * sign, "fitness": -0.7 * sign}
    return {"sharpe": 0.1, "fitness": 0.02}


def platform_free(payload) -> bool:
    """What the announcement says: only fields with Alphas = 0 (in that universe) -> not counted."""
    used = set(_FIELD.findall(payload["regular"]))
    plain = not set(re.findall(r"[a-z_]+", payload["regular"])) & HELPER_FIELDS
    return plain and (payload["settings"]["universe"] != "TOP3000" or used <= FREE_HERE)


@pytest.fixture
def xworld(make_client, tmp_path):
    conn = db.connect(tmp_path / "brain.db")
    with db.Transaction(conn):
        for name, definition in OPS.items():
            db.upsert(conn, "operators", _stamp({"name": name, "definition": definition, "raw_json": "{}"}, STAMP), ("name",))
        options = [("region", "", "USA"), ("delay", "USA", "1"), ("neutralization", "USA", "SUBINDUSTRY"),
                   ("neutralization", "USA", "MARKET"), *[("universe", "USA", u) for u in UNIVERSES]]
        for option, region, value in options:
            db.upsert(conn, "settings_options", _stamp({"option": option, "instrument_type": "EQUITY", "region": region,
                                                        "value": value, "kind": "choice", "raw_json": "{}"}, STAMP),
                      ("option", "instrument_type", "region", "value"))
        for universe in UNIVERSES:
            for dataset_id, category in CATEGORY.items():
                db.upsert(conn, "datasets", _stamp({"dataset_id": dataset_id, "instrument_type": "EQUITY", "region": "USA",
                                                    "delay": 1, "universe": universe, "field_count": 6, "category_id": category,
                                                    "value_score": 3, "pyramid_multiplier": 1.2, "raw_json": "{}"}, STAMP),
                          ("dataset_id", "instrument_type", "region", "delay", "universe"))
            for field_id, dataset_id, field_type, coverage, description, alphas in FIELDS:
                assert exclusion_reason(field_id, description) is None, field_id
                db.upsert(conn, "datafields", _stamp({
                    "field_id": field_id, "instrument_type": "EQUITY", "region": "USA", "delay": 1, "universe": universe,
                    "dataset_id": dataset_id, "type": field_type, "coverage": coverage, "description": description,
                    "category_id": CATEGORY[dataset_id], "user_count": 10,
                    "alpha_count": alphas if universe == "TOP3000" else 0}, STAMP),
                    ("field_id", "instrument_type", "region", "delay", "universe"))
    server = FakeSimServer(stats_fn)
    client, adapter = make_client([LOGIN_OK], handler=server.handler, allow_simulation=True)
    return conn, client, server, adapter


def make(xworld, clock, **overrides):
    conn, client, _, _ = xworld
    engine = Engine(conn, client, config=deep_merge(XCFG, overrides), ideas=[], clock=clock, sleep=clock.sleep,
                    rng=random.Random(11), echo=lambda _m: None, now=lambda: T0 + timedelta(seconds=clock.t - 1000.0))
    engine.setup()
    return engine


def queued(engine, where="1 = 1"):
    return engine.conn.execute(f"SELECT * FROM agent_candidates WHERE status = 'queued' AND {where} ORDER BY cand_id").fetchall()


def finish(engine) -> int:
    """Give every queued candidate its result, as if its simulation had run."""
    rows = queued(engine)
    for r in rows:
        engine.conn.execute("UPDATE agent_candidates SET status = 'running', sim_day = ?, submitted_at = ? WHERE cand_id = ?",
                            (engine.today(), engine.now_iso(), r["cand_id"]))
        payload = {"type": "REGULAR", "settings": json.loads(r["settings_json"]), "regular": r["expression"]}
        stats = stats_fn(r["expression"], payload["settings"])
        if stats.get("error"):
            engine.on_result(SimResult(r["cand_id"], error=stats["error"]))
        else:
            engine.on_result(SimResult(r["cand_id"], alpha=make_alpha(f"A{r['cand_id']:05d}", payload, stats)))
    return len(rows)


def tried(engine, prefix: str) -> list[str]:
    return sorted(f[0] for f in FIELDS if f[0].startswith(prefix) and engine.explorer.ledger.touched("USA", 1, f[0]))


def header(remaining: int, limit: int = 5000) -> dict[str, str]:
    return {"x-ratelimit-limit": str(limit), "x-ratelimit-remaining": str(remaining), "x-ratelimit-reset": "36000"}


# -- pure rules ----------------------------------------------------------------------------------


def test_family_and_idea_keys():
    assert family_of("analyst_revision_fy1_1m") == family_of("analyst_revision_fy2_3m") == "analyst_revision"
    assert family_of("anl39_agrosmgn") == family_of("anl39_agrosmgn2")
    assert family_of("opt4_iv30") == family_of("opt4_iv60") != family_of("opt4_pc30")
    assert family_of("fnd28_value_01001a") != family_of("fnd28_value_01051a")      # item codes, not periods
    assert len({family_of(f[0]) for f in FIELDS if f[3] >= 0.5}) == FAMILIES
    # the same idea with the window moved a little is one key; another horizon, or another field, is not
    assert idea_key("rank(ts_delta(x, 60))") == idea_key("rank( ts_delta(x, 63) )")
    assert idea_key("rank(ts_delta(x, 5))") != idea_key("rank(ts_delta(x, 63))")
    assert idea_key("rank(ts_delta(anl4_fy1, 63))") != idea_key("rank(ts_delta(anl4_fy2, 63))")
    assert idea_key("winsorize(x, std=4.0)") == idea_key("winsorize(x, std=3.5)")


class _Ops:
    def execute(self, sql):
        return list(OPS.items())


def test_preflight_refuses_what_cannot_run():
    types = {"m": "MATRIX", "v": "VECTOR", "grp": "GROUP"}
    book = SignatureBook(_Ops())

    def check(expression):
        names = {n for n in types if re.search(rf"\b{n}\b", expression)}
        return preflight(expression, names, types.get, book, {"industry"}) or ""

    # 665 of the failed simulations of 16 Nov - 3 Dec 2026: a vec_ operator on a field that is not a vector
    assert "MATRIX field" in check("rank(ts_backfill(vec_avg(m), 120))")
    assert "must be inside a vec_ operator" in check("rank(ts_delta(v, 21))")
    assert "directly" in check("vec_avg(ts_backfill(v, 20))")
    assert "scientific" in check("rank(m) * 1e-3")
    assert "positive integer" in check("ts_mean(m, 0)")
    assert "read as a lookback" in check("ts_zscore(m, 21.5)")
    assert "constant" in check("ts_delta(m, m)")
    assert "by name" in check("ts_decay_linear(m, 21, 0.5)")
    assert "not a group" in check("group_rank(m, m)")
    # Checked on 109,911 of my own alphas that ran (June 2025 on): none of these rules may refuse one of them.
    # Brackets around the field are fine, and a vector operator inside another is not judged.
    for fine in ("rank(ts_backfill(vec_avg(v), 120))", "group_rank(ts_zscore(m, 252), industry)", "-ts_delta(m, 63)",
                 "ts_rank(m, 126, constant = 0)", "rank(unknown_name + m)", "winsorize(ts_backfill(m, 120), std=4)",
                 "ts_rank(ts_backfill(vec_sum((v)), 252), 260)", "zscore(vec_avg( ( (v) ) ))", "vec_sum(vec_filter(v, value=nan))"):
        assert check(fine) == "", fine


def test_errors_are_classified():
    cases = {"Your simulation probably took too much resource.": "resource", "simulation timed out": "timeout",
             "progress HTTP 404: {}": "lost", "simulation status CANCELLED": "cancelled",
             "Invalid number of inputs : 3, should be exactly 1 input(s)": "inputs",
             'Unknown attribute "rate" for operator ts_rank': "attribute", "Incompatible unit for input of group_mean": "unit",
             "Attempted to use inaccessible or unknown operator \"ts_foo\"": "operator",
             "simulation status FAIL": "fail_silent", "HTTP 400: bad": "rejected", "something new": "other"}
    for text, expected in cases.items():
        assert classify(text) == expected, text


def test_daily_header_is_read_defensively():
    assert daily_header(header(4990)) == {"limit": 5000, "remaining": 4990, "reset": 36000}
    assert daily_header({"x-ratelimit-limit": "60", "x-ratelimit-remaining": "59"}) is None      # a per-minute limiter
    assert daily_header({"x-ratelimit-limit": "5000", "x-ratelimit-remaining": "many"}) is None
    assert daily_header({"x-ratelimit-limit": "5000", "x-ratelimit-remaining": "6000"}) is None
    assert daily_header(None) is None and daily_header({}) is None


# -- the explorer --------------------------------------------------------------------------------


def test_first_look_per_family_then_only_where_it_pays(xworld, clock):
    engine = make(xworld, clock, quota={"free_unused_fields": False}, explorer={"never_dry": False})
    explorer = engine.explorer
    assert explorer.fill(100) == FAMILIES
    rows = queued(engine)
    assert {r["stage"] for r in rows} == {"explore"} and {r["lane"] for r in rows} == {"explore"}
    assert len({(r["dataset_id"], family_of(r["field_id"])) for r in rows}) == FAMILIES       # one member per family
    assert {r["dataset_id"] for r in rows} == set(CATEGORY)                                   # every data category
    assert not any("fnd1_thin" in r["expression"] for r in rows)                              # coverage too low
    for r in rows:      # a vector field is reduced first, a matrix field never goes through vec_
        assert ("vec_avg(" in r["expression"]) == r["field_id"].startswith("nws1"), r["expression"]
        assert r["fields"] == r["field_id"] or set(r["fields"].split(",")) - {r["field_id"]} <= HELPER_FIELDS
    assert explorer.fill(100) == 0            # no second member while the first is still being simulated

    for _ in range(12):
        finish(engine)
        if not explorer.fill(100) and not queued(engine):
            break
    # a quiet family gets `family_tries` looks and is left alone; one with a signal is followed to its end
    assert tried(engine, "ana1_eps") == ["ana1_eps_1m", "ana1_eps_3m"]
    assert len(tried(engine, "ana1_hotrev")) == 6
    assert tried(engine, "opt1_iv") == ["opt1_iv30", "opt1_iv60"] and tried(engine, "opt1_pc") == ["opt1_pc30"]
    # the strongly negative first look was simulated once with the sign turned, and that one is the signal
    flips = engine.conn.execute("SELECT expression, score FROM agent_candidates WHERE idea_id = 'explore:flip'").fetchall()
    assert flips and all(f["expression"].startswith("-(") for f in flips)
    assert any("fnd1_negdebt" in f["expression"] and f["score"] > 0.45 for f in flips)
    # a signal earns other forms on the same field, never more than `variants_on_hit`
    variants = engine.conn.execute("SELECT field_id, COUNT(*) n FROM agent_candidates WHERE idea_id LIKE 'explore:variant:%' "
                                   "GROUP BY 1").fetchall()
    assert variants and all(v["n"] <= 2 for v in variants)
    leads = {r["field_id"] for r in explorer.leads("USA", 1)}
    assert {"ana1_hotrev_fy1", "mdl1_starvalue"} <= leads and "ana1_eps_1m" not in leads
    assert explorer.lead_datasets("USA", 1).keys() >= {"ana1", "mdl1", "fnd1"}
    # every simulation above used a different expression: the same thing is never simulated twice
    assert engine.conn.execute("SELECT COUNT(*) - COUNT(DISTINCT sig) FROM agent_candidates").fetchone()[0] == 0


def test_never_dry_goes_deeper_when_every_family_had_its_tries(xworld, clock):
    engine = make(xworld, clock, quota={"free_unused_fields": False})
    for _ in range(14):
        engine.explorer.fill(100)
        if not finish(engine):
            break
    # with nothing new left, the remaining members of quiet families are simulated too: nothing stays unexplored
    assert tried(engine, "ana1_eps") == ["ana1_eps_1m", "ana1_eps_3m", "ana1_eps_6m"]
    untouched = [f[0] for f in FIELDS if f[3] >= 0.5 and not engine.explorer.ledger.touched("USA", 1, f[0])]
    assert untouched == [] and engine.explorer.fill(100) == 0
    assert engine.explorer.summary()["dry"]         # and the dashboard says why nothing more is queued
    report = coverage_report(engine.conn, [("USA", 1, "TOP3000")], 0.5)[0]
    assert report["total"]["fields"] == report["total"]["tried"] == 22 and report["share"] == 1.0
    assert report["total"]["families"] == FAMILIES and report["families_left"] == 0
    assert {c["category"] for c in report["categories"]} == set(CATEGORY.values())


def test_free_first_looks_use_only_fields_without_alphas(xworld, clock):
    engine = make(xworld, clock, explorer={"never_dry": False})
    explorer = engine.explorer
    assert engine.platform.free_fields("USA", 1, "TOP3000") == FREE_HERE | {"fnd1_thin"}
    assert explorer.fill(100, free_only=True) == len(FREE_HERE)       # scouting has not been proven safe yet
    free = queued(engine)
    assert {r["field_id"] for r in free} == FREE_HERE and all(r["free"] == 1 and r["universe"] == "TOP3000" for r in free)
    for r in free:       # a price field has alphas: with one in the expression the simulation would count
        assert not set(re.findall(r"[a-z_]+\d*", r["expression"])) & HELPER_FIELDS, r["expression"]
        assert platform_free({"regular": r["expression"], "settings": json.loads(r["settings_json"])})
    # counted first looks leave those fields to the free lane
    assert explorer.fill(100) == FAMILIES - len(FREE_HERE)
    paid = queued(engine, "free = 0")
    assert len(paid) == FAMILIES - len(FREE_HERE) and not {r["field_id"] for r in paid} & FREE_HERE


def test_scouting_waits_for_proof_and_hits_are_confirmed_in_my_universe(xworld, clock):
    engine = make(xworld, clock, explorer={"never_dry": False})
    explorer, target = engine.explorer, engine.targets[0]
    assert explorer.scout_universes(target) == [] and explorer.scout_keys() == set()
    engine.quota.checks["USA|1|TOP3000"] = {"state": "verified", "day": engine.today()}      # the platform's count agreed
    assert explorer.scout_universes(target) == ["TOP1000", "TOP500"]
    assert explorer.scout_keys() == {"USA|1|TOP1000", "USA|1|TOP500"}
    assert explorer.fill(200, free_only=True) == FAMILIES
    rows = queued(engine)
    assert all(r["free"] == 1 for r in rows)
    assert {r["field_id"] for r in rows if r["universe"] == "TOP3000"} == FREE_HERE          # free at home: looked at at home
    assert {r["universe"] for r in rows if r["field_id"] not in FREE_HERE} == {"TOP1000"}
    assert explorer.fill(200) == 0             # nothing is paid for that a free look already covers
    finish(engine)
    star = engine.conn.execute("SELECT * FROM agent_candidates WHERE field_id = 'mdl1_starvalue' AND universe = 'TOP1000' "
                               "AND idea_id NOT LIKE 'explore:variant%'").fetchone()
    assert star["verdict"] == "scouted"        # a lead, not a finalist: I never chose TOP1000
    confirm = engine.conn.execute("SELECT * FROM agent_candidates WHERE idea_id = 'explore:confirm' "
                                  "AND field_id = 'mdl1_starvalue'").fetchone()
    assert (confirm["universe"], confirm["free"], confirm["expression"]) == ("TOP3000", 0, star["expression"])
    assert json.loads(confirm["settings_json"])["universe"] == "TOP3000" and confirm["priority"] >= 70
    finish(engine)
    done = engine.conn.execute("SELECT verdict FROM agent_candidates WHERE cand_id = ?", (confirm["cand_id"],)).fetchone()
    assert done["verdict"] == "candidate"      # confirmed at home: now it goes through the guard like any finalist
    # a testing universe I ticked is scouted first, and a result there is mine to keep
    mine = make(xworld, clock, scope={"targets": [{"region": "USA", "delay": 1, "universe": "TOP3000", "test_universes": ["TOP500"]}]})
    mine.quota.checks["USA|1|TOP3000"] = {"state": "verified", "day": mine.today()}
    assert mine.explorer.scout_universes(mine.targets[0]) == ["TOP500", "TOP1000"]
    assert mine.is_my_universe({"region": "USA", "delay": 1, "universe": "TOP500"})
    assert not mine.is_my_universe({"region": "USA", "delay": 1, "universe": "TOP1000"})


# -- the quota book --------------------------------------------------------------------------------


def test_agent_follows_the_platforms_own_count(xworld, clock):
    conn, _, server, _ = xworld
    server.daily_limit, server.counted = 5000, 4990          # 4,990 were already used by hand today
    engine = make(xworld, clock, quota={"free_unused_fields": False})
    engine.run(max_sims=200, stop_when_idle=True)
    done = conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE status = 'done'").fetchone()[0]
    assert done == 10 and server.counted == 5000             # my own cap said 30; the platform had 10 left
    status = engine.quota.status()
    assert status["source"] == "platform" and status["left"] == 0 and status["platform"]["limit"] == 5000
    assert xworld[3].paths().count("POST /simulations") == server.posted      # it stopped by itself: no POST was refused


def test_failed_simulations_do_not_use_the_day_up(xworld, clock):
    conn, _, server, _ = xworld
    engine = make(xworld, clock, quota={"free_unused_fields": False, "simulations_per_day": 12})
    target = engine.targets[0]
    for expression in ("rank(ts_backfill(vec_avg(nws1_boomvec), 120))", "ts_zscore(ts_backfill(vec_avg(nws1_boomvec), 120), 63)"):
        assert engine.enqueue(expression, dict(target.settings), stage="style", idea_id=None, target=target,
                              field_id="nws1_boomvec", dataset_id="nws1", priority=99)
    engine.run(max_sims=200, stop_when_idle=True)
    done, failed = conn.execute("SELECT SUM(status = 'done'), SUM(status = 'failed') FROM agent_candidates").fetchone()
    assert done == 12 == engine.sims_today() and failed >= 2     # the heavy field failed, and 12 good ones still ran
    for row in conn.execute("SELECT error_class, retries FROM agent_candidates WHERE status = 'failed'").fetchall():
        assert row["error_class"] == "resource" and row["retries"] == 1     # each was tried once more alone first
    assert engine.submitted >= 12 + 4


def test_counted_free_simulations_are_stopped(xworld, clock):
    engine = make(xworld, clock)
    key = ("USA", 1, "TOP3000")
    engine.explorer.fill(100, free_only=True)
    assert engine.quota.free_allowance(key) == 1000 and not engine.quota.verified(key)       # capped until proven
    book = engine.quota
    book.note_post(header(4000), 0, 5, True)
    for _ in range(5):
        book.note_result(True, True, key)
    clock.sleep(30)
    book.note_post(header(3995), 0, 15, True)          # the platform's count moves with the free simulations
    for _ in range(15):
        book.note_result(True, True, key)
    clock.sleep(90)
    book.note_post(header(3980), 0, 5, True)
    assert book.verify() == "counted" and book.suspended(key) and book.free_allowance(key) == 0
    assert not queued(engine, "free = 1")              # the free first looks waiting there were dropped
    target = engine.targets[0]
    assert engine.enqueue("rank(ts_delta(ts_backfill(fnd1_sales, 120), 21))", dict(target.settings), stage="style",
                          idea_id=None, target=target, field_id="fnd1_sales", dataset_id="fnd1", priority=50)
    assert queued(engine, "field_id = 'fnd1_sales'")[-1]["free"] == 0       # from now on it counts, and is planned so
    assert engine.explorer.fill(100, free_only=True) == 0
    warning = engine.conn.execute("SELECT message FROM agent_events WHERE level = 'warning' ORDER BY rowid DESC").fetchone()
    assert "COUNTED" in warning[0] and "USA / 1 / TOP3000" in warning[0]
    clock.sleep(13 * 3600)                              # tried again after the first stop of 12 hours
    assert not book.suspended(key)


def test_free_simulations_are_verified_against_the_platform_count(xworld, clock):
    engine = make(xworld, clock)
    key, book = ("USA", 1, "TOP3000"), engine.quota
    book.note_post(header(4000), 4, 5, True)
    for _ in range(5):
        book.note_result(True, True, key)
    for _ in range(4):
        book.note_result(False, True, key)
    clock.sleep(30)
    book.note_post(header(3996), 0, 15, True)          # only the four counted ones moved the platform's number
    for _ in range(15):
        book.note_result(True, True, key)
    clock.sleep(90)
    book.note_post(header(3993), 0, 5, True)           # ... plus three I ran by hand: no false alarm
    assert book.verify() == "verified" and book.verified(key) and not book.suspended(key)
    assert book.free_allowance(key) == 5000 - engine.free_today()        # the cap for unproven universes is gone
    assert engine.explorer.scout_universes(engine.targets[0]) == ["TOP1000", "TOP500"]
    assert "verified" in engine.conn.execute("SELECT message FROM agent_events ORDER BY rowid DESC").fetchone()[0]
    # without the header nothing can be checked; the owner can say they checked it themself
    other = make(xworld, clock, quota={"free_checked_by_me": True})
    assert other.quota.verified(("USA", 1, "TOP1000")) and other.quota.free_allowance(("USA", 1, "TOP1000")) > 1000


def test_free_list_is_only_trusted_from_a_fresh_download(xworld, clock):
    conn = xworld[0]
    engine = make(xworld, clock)
    assert engine.platform.free_since() == "2026-11-17"                   # the list is locked through 6 Dec
    info = engine.platform.free_list_info("USA", 1, "TOP3000")
    assert (info["fields"], info["fresh"], info["fresh_share"], info["free"]) == (23, 23, 1.0, 5)
    # a row that was only copied from another universe says nothing about Alphas = 0 here
    conn.execute("UPDATE datafields SET stats_from = 'TOP1000' WHERE field_id = 'fnd1_sales' AND universe = 'TOP3000'")
    engine.platform._free.clear()
    assert "fnd1_sales" not in engine.platform.free_fields("USA", 1, "TOP3000")
    # after the lock the list may change at any time: an old download is not trusted any more ...
    clock.sleep(9 * 86400)
    engine.platform._free.clear()
    assert engine.today() == "2026-12-10" and engine.platform.free_since() == "2026-12-07"
    assert engine.platform.free_fields("USA", 1, "TOP3000") == set()
    assert engine.platform.free_list_info("USA", 1, "TOP3000")["fresh_share"] == 0.0
    assert engine.explorer.fill(100, free_only=True) == 0
    # ... until that universe's data fields were downloaded again
    conn.execute("UPDATE datafields SET stats_synced_at = '2026-12-09T08:00:00+00:00', stats_from = NULL WHERE universe = 'TOP3000'")
    engine.platform._free.clear()
    assert engine.platform.free_fields("USA", 1, "TOP3000") == FREE_HERE | {"fnd1_thin"}


# -- the scheduler ---------------------------------------------------------------------------------


def test_scheduler_gives_spare_slots_to_free_work(xworld, clock):
    engine = make(xworld, clock, explorer={"never_dry": False})
    plan = engine.scheduler.plan(fresh=True)
    assert plan["state"] == "nothing counted is queued" and engine.scheduler.next_kind() is None
    engine.scheduler.top_up()
    plan = engine.scheduler.plan(fresh=True)
    assert plan["paid_queued"] == FAMILIES - len(FREE_HERE) and plan["free_ready"] == len(FREE_HERE)
    # 30 counted simulations are quickly done at 40 per slot and hour: two slots are enough, two run free work
    assert (plan["state"], plan["paid_slots"], plan["free_slots"]) == ("on pace", 2, 2)
    assert engine.scheduler.next_kind() == "free" and engine.scheduler.next_kind({"free"}) == "main"
    # behind the clock: every slot does counted work
    slow = make(xworld, clock, explorer={"never_dry": False}, scheduler={"default_sims_per_slot_hour": 0.3})
    plan = slow.scheduler.plan(fresh=True)
    assert (plan["state"], plan["paid_slots"], plan["free_slots"]) == ("behind", 4, 0) and slow.scheduler.next_kind() == "main"
    # the daily limit is used: every slot runs simulations that do not count
    spent = make(xworld, clock, quota={"simulations_per_day": 0})
    plan = spent.scheduler.plan(fresh=True)
    assert (plan["state"], plan["paid_slots"], plan["free_slots"]) == ("daily limit used", 0, 4)
    assert spent.scheduler.next_kind() == "free"


def test_a_day_uses_the_whole_limit_and_free_work_fills_the_rest(xworld, clock):
    conn, _, server, _ = xworld
    server.daily_limit, server.free_fn = 5000, platform_free
    engine = make(xworld, clock, quota={"simulations_per_day": 9, "free_checked_by_me": True},
                  scope={"targets": [{"region": "USA", "delay": 1, "universe": "TOP3000", "test_universes": ["TOP1000"]}]})
    engine.run(max_sims=60, stop_when_idle=True)
    paid, free = conn.execute("SELECT SUM(free = 0 AND status = 'done'), SUM(free = 1 AND status = 'done') "
                              "FROM agent_candidates").fetchone()
    assert paid == 9 == engine.sims_today()            # the whole daily limit, not one more
    assert server.counted == 9                         # and the platform counted exactly those
    assert free >= 12 and engine.free_today() >= free  # simulations did not stop: the rest of the run was free
    assert conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE free = 1 AND universe = 'TOP1000'").fetchone()[0] > 0
    # free work ran next to the counted work, not only after it
    first_free = conn.execute("SELECT MIN(submitted_at) FROM agent_candidates WHERE free = 1").fetchone()[0]
    last_paid = conn.execute("SELECT MAX(finished_at) FROM agent_candidates WHERE free = 0 AND status = 'done'").fetchone()[0]
    assert first_free < last_paid
    beat = json.loads(engine.get_state("heartbeat"))
    assert beat["quota_book"]["left"] == 0 and beat["quota_book"]["source"] == "platform"
    assert beat["scheduler"]["state"] == "daily limit used" and beat["explorer"]["fields_tried"] >= 14
    assert beat["free_today"] == engine.free_today() and beat["sims_today"] == 9


def test_slot_limit_recovers_and_glb_takes_two(xworld, clock):
    conn, client, server, _ = xworld
    server.max_running = 1
    pool = SimulationPool(client, conn, max_concurrent=3, poll_seconds=1, clock=clock)
    payload = {"type": "REGULAR", "settings": {"region": "USA", "delay": 1}, "regular": "rank(x)"}
    assert pool.submit([1], [payload]).ok
    assert pool.submit([2], [dict(payload, regular="rank(y)")]).busy and pool.learned_limit == 1
    clock.sleep(400)
    assert not pool.has_slot()                 # the refusal is remembered for a while ...
    clock.sleep(300)
    server.max_running = None
    assert pool.has_slot() and pool.learned_limit == 2          # ... then one more slot is tried again
    assert pool.submit([2], [dict(payload, regular="rank(y)")], weight=2, free=True).ok
    assert pool.used() == 3 and pool.used(free=True) == 2 and pool.used(free=False) == 1
    clock.sleep(700)
    assert not pool.has_slot() and pool.learned_limit is None and pool.limit == 3     # back at the configured slots
    wide = SimulationPool(client, conn, max_concurrent=8, poll_seconds=1, clock=clock)
    wide.active = list(pool.active)
    assert wide.has_slot(2) and wide.used() == 3
    wide.max_concurrent = 4
    assert wide.has_slot(1) and not wide.has_slot(2)            # a GLB batch waits until two slots are free


# -- the error analyst and the idea memory -----------------------------------------------------------


def test_analyst_learns_a_field_that_never_finishes(xworld, clock):
    engine = make(xworld, clock, quota={"free_unused_fields": False})
    target = engine.targets[0]

    def queue(expression, field_id, dataset_id, stage="style"):
        return engine.enqueue(expression, dict(target.settings), stage=stage, idea_id=None, target=target,
                              field_id=field_id, dataset_id=dataset_id, priority=50)

    # static: what cannot run is not simulated at all
    assert not queue("rank(ts_backfill(vec_avg(fnd1_sales), 120))", "fnd1_sales", "fnd1")
    assert engine.last_refusal.startswith("analyst: static: vec_avg on fnd1_sales, a MATRIX field")
    assert not queue("rank(ts_delta(nws1_tone, 21))", "nws1_tone", "nws1")
    assert "must be inside a vec_ operator" in engine.last_refusal
    assert engine.analyst.summary()["prevented"] == {"static": 2, "total": 2}
    # learned: a field whose simulations only ever fail
    assert queue("rank(ts_backfill(vec_avg(nws1_boomvec), 120))", "nws1_boomvec", "nws1")
    assert queue("ts_zscore(ts_backfill(vec_avg(nws1_boomvec), 120), 63)", "nws1_boomvec", "nws1")
    assert queue("rank(ts_backfill(vec_avg(nws1_tone), 120))", "nws1_tone", "nws1")
    for _ in range(3):
        finish(engine)          # too heavy inside a batch: each is tried once more alone, then given up
    failed = engine.conn.execute("SELECT error_class, retries FROM agent_candidates WHERE status = 'failed'").fetchall()
    assert [(f["error_class"], f["retries"]) for f in failed] == [("resource", 1), ("resource", 1)]
    assert engine.analyst.refresh(force=True) == 1
    assert not queue("group_rank(ts_backfill(vec_avg(nws1_boomvec), 120), industry)", "nws1_boomvec", "nws1")
    assert engine.last_refusal.startswith("analyst: learned: nws1_boomvec failed 2 of 2 simulations")
    assert queue("group_rank(ts_backfill(vec_avg(nws1_tone), 120), industry)", "nws1_tone", "nws1")     # its neighbour is fine
    report = engine.analyst.summary()
    assert report["classes"] == {"resource": 2} and report["rules"] == {"field": 1} and report["prevented"]["learned"] == 1
    rule = engine.conn.execute("SELECT * FROM error_rules WHERE active = 1").fetchone()
    assert (rule["kind"], rule["key"], rule["failed"]) == ("field", "USA|nws1_boomvec", 2)
    # the explorer does not walk into it either
    engine.explorer.fill(100)
    assert not queued(engine, "field_id = 'nws1_boomvec'")
    # a rule dissolves when the evidence does: the field ran once after all
    engine.conn.execute("UPDATE field_coverage SET done = 1 WHERE field_id = 'nws1_boomvec'")
    assert engine.analyst.refresh(force=True) == 0
    assert engine.conn.execute("SELECT COUNT(*) FROM error_rules WHERE active = 1").fetchone()[0] == 0


RESOURCE = "Your simulation probably took too much resource."


def test_a_batch_that_failed_as_a_whole_is_one_failure_and_one_cause_is_one_rule(xworld, clock):
    engine = make(xworld, clock, quota={"free_unused_fields": False}, simulation={"max_batch_retries": 0},
                  analyst={"min_tries": 4}, memory={"enabled": False})
    target = engine.targets[0]
    stamps = (f"2026-12-01T10:{i:02d}:00+00:00" for i in range(60))

    def put(expression, field_id):
        return engine.enqueue(expression, dict(target.settings), stage="probe", idea_id=None, target=target,
                              field_id=field_id, dataset_id=field_id[:4], priority=50)

    def batch(*items, alone=False):
        """Run alphas as one multi-simulation: (expression, field, error or None) each."""
        for expression, field_id, _ in items:
            assert put(expression, field_id), engine.last_refusal
        stamp = next(stamps)
        for r, (_, _, error) in zip(queued(engine), items):
            engine.conn.execute("UPDATE agent_candidates SET status = 'running', sim_day = ?, submitted_at = ?, batch_cap = ? "
                                "WHERE cand_id = ?", (engine.today(), stamp, 1 if alone else None, r["cand_id"]))
            if error:
                engine.on_result(SimResult(r["cand_id"], error=error, batch=not alone))
            else:
                payload = {"type": "REGULAR", "settings": json.loads(r["settings_json"]), "regular": r["expression"]}
                engine.on_result(SimResult(r["cand_id"], alpha=make_alpha(f"B{r['cand_id']:05d}", payload,
                                                                          {"sharpe": 0.1, "fitness": 0.02})))

    def heavy(field_id, window=252):
        return f"rank(ts_quantile(ts_backfill({field_id}, 120), {window}))"

    # Two multi-simulations failed as a whole, five alphas each, opt1_iv30 in both: nobody knows which alpha it was.
    batch(*[(f"ts_mean(ts_backfill({f}, 120), 21)", f, RESOURCE)
            for f in ("opt1_iv30", "opt1_pc30", "fnd1_capex", "fnd1_negdebt", "mdl1_growth")])
    batch(*[(f"ts_mean(ts_backfill({f}, 120), 63)", f, RESOURCE)
            for f in ("opt1_iv30", "opt1_iv60", "fnd1_sales", "fnd1_assets", "mdl1_quality")])
    assert engine.analyst.refresh(force=True) == 0          # two failures, each a fifth of a batch's failure
    report = engine.analyst.summary()
    assert report["classes"] == {"resource": 10} and report["whole_batches"] == 2 and report["rules"] == {}
    # Run alone it fails twice more: now the failures are its own.
    batch((heavy("opt1_iv30"), "opt1_iv30", RESOURCE), alone=True)
    batch((heavy("opt1_iv30", 126), "opt1_iv30", RESOURCE), alone=True)
    assert engine.analyst.refresh(force=True) == 1 and ("field", "USA|opt1_iv30") in engine.analyst.rules
    # An operator that fails on one dataset while the alphas next to it finish. rank() is around every one of
    # the failures too, but it is not a second cause.
    fy = [f"ana1_hotrev_fy{i}" for i in range(1, 5)]
    batch(*[(heavy(f), f, RESOURCE) for f in fy],
          *[(f"rank(ts_delta(ts_backfill({f}, 120), 21))", f, None) for f in fy],
          *[(f"ts_zscore(ts_backfill({f}, 120), 63)", f, None) for f in fy])
    assert engine.analyst.refresh(force=True) == 2
    assert ("op_dataset", "USA|ana1|ts_quantile") in engine.analyst.rules
    assert ("op_dataset", "USA|ana1|rank") not in engine.analyst.rules
    assert not put(heavy("ana1_eps_1m"), "ana1_eps_1m")
    assert engine.last_refusal.startswith("analyst: learned: operator ts_quantile on ana1 failed 4 of 4 simulations")
    assert put("rank(ts_delta(ts_backfill(ana1_eps_1m, 120), 21))", "ana1_eps_1m")
    # The explorer does not give the field up for it: a refusal about the form means the next form.
    x = engine.explorer
    x.templates = lambda kind, free_only: [("q", "rank(ts_quantile({x}, 252))"), ("z", "ts_zscore({x}, 126)")]
    x.usage["ts_zscore({x}, 126)"] = 9                     # so the refused form is the one it tries first
    field = next(f for f in x.pool(target)[0] if f.field_id == "ana1_eps_3m")
    assert x._first_look(field, target, 1, False, False, False)
    assert queued(engine, "field_id = 'ana1_eps_3m'")[0]["expression"] == "ts_zscore(ts_backfill(ana1_eps_3m, 120), 126)"


def test_a_dull_idea_is_not_tested_again_with_another_window(xworld, clock):
    engine = make(xworld, clock, quota={"free_unused_fields": False})
    target = engine.targets[0]

    def queue(expression, field_id, stage="style", round_=0):
        return engine.enqueue(expression, dict(target.settings), stage=stage, idea_id=None, target=target,
                              field_id=field_id, dataset_id=field_id[:4], priority=50, round_=round_)

    assert queue("rank(ts_delta(ts_backfill(fnd1_capex, 120), 60))", "fnd1_capex")
    assert queue("rank(ts_delta(ts_backfill(ana1_hotrev_fy1, 120), 60))", "ana1_hotrev_fy1")
    finish(engine)
    assert not queue("rank(ts_delta(ts_backfill(fnd1_capex, 120), 63))", "fnd1_capex")           # the same idea, 3 days on
    assert engine.last_refusal.startswith("memory:") and engine.memory.summary()["refused"] == 1
    assert not queue("rank(ts_delta(ts_backfill(fnd1_capex, 120), 66))", "fnd1_capex", stage="hypothesis", round_=1)
    assert queue("rank(ts_delta(ts_backfill(fnd1_capex, 120), 5))", "fnd1_capex")                # another horizon is another idea
    assert queue("rank(ts_delta(ts_backfill(fnd1_assets, 120), 63))", "fnd1_assets")             # so is another field
    assert queue("rank(ts_delta(ts_backfill(ana1_hotrev_fy1, 120), 63))", "ana1_hotrev_fy1")     # a signal may be refined
    assert queue("rank(ts_delta(ts_backfill(fnd1_capex, 120), 70))", "fnd1_capex", stage="hypothesis", round_=2)   # a reviewer's follow-up
    # it survives a restart: the memory is rebuilt from the candidates table
    again = make(xworld, clock, quota={"free_unused_fields": False})
    assert again.memory.summary()["weak_ideas"] >= 1
    assert not again.enqueue("rank(ts_delta(ts_backfill(fnd1_capex, 120), 61))", dict(target.settings), stage="style",
                             idea_id=None, target=again.targets[0], field_id="fnd1_capex", dataset_id="fnd1", priority=50)


def test_research_shortlist_rotates_to_fields_it_has_not_seen(xworld, clock):
    engine = make(xworld, clock, quota={"free_unused_fields": False})
    target = engine.targets[0]
    first = [f["field_id"] for f in shortlist_fields(engine.conn, target, "ana1", 50)]
    assert first[0] == "ana1_hotrev_fy1" and {"ana1_hotrev_fy2", "ana1_eps_1m", "ana1_eps_3m"} <= set(first)
    state = {"ana1_hotrev_fy3": (2, 1), "ana1_eps_1m": (1, 0), "ana1_eps_3m": (3, 0), "ana1_hotrev_fy1": (4, 0)}
    rotated = shortlist_fields(engine.conn, target, "ana1", 50, tried=lambda f: state.get(f, (0, 0)), family_tries=2)
    names = [f["field_id"] for f in rotated]
    assert "ana1_hotrev_fy1" not in names            # tried four times without a signal
    assert not any(n.startswith("ana1_eps") for n in names)      # two members showed nothing: the whole family rests
    assert "ana1_hotrev_fy3" in names and next(f for f in rotated if f["field_id"] == "ana1_hotrev_fy3")["signal"]
    assert rotated[0]["left_out"] == 4


# -- the dashboard ------------------------------------------------------------------------------------


def test_dashboard_explore_tab_reads_the_agents_own_numbers(xworld, clock, tmp_path):
    from dataclasses import replace

    from conftest import test_settings
    from vault.dashboard.server import Api

    engine = make(xworld, clock, explorer={"never_dry": False}, quota={"free_unused_fields": False})
    assert engine.explorer.fill(8) == 8
    finish(engine)
    finish(engine)              # follow-ups of the signals, and a heavy one once more alone
    done = engine.sims_today()
    failed = engine.conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE status = 'failed'").fetchone()[0]
    looked = len({family_of(f[0]) for f in FIELDS if engine.explorer.ledger.touched("USA", 1, f[0])})
    assert done >= 7 and looked >= 8      # failed simulations are not counted
    engine.analyst.refresh(force=True)
    engine.heartbeat("running")
    (tmp_path / "config").mkdir()
    base = test_settings()
    api = Api(replace(base, root=tmp_path, auth=replace(base.auth, session_file=str(tmp_path / "none.json"))))
    api.conn = lambda: db.connect(tmp_path / "brain.db")
    for targets in ("auto", "[{region: USA, delay: 1, universe: TOP3000}]"):     # found by itself, or as I set them
        (tmp_path / "config" / "agent.yaml").write_text("scope: {targets: " + targets + "}", encoding="utf-8")
        api._cache.clear()
        view = api.explore_view()
        assert view["agent"]["reports"] and view["quota"]["used"] == done
        assert view["scheduler"]["state"] == "nothing counted is queued" and view["scheduler"]["limit"] == 4
        assert view["explorer"]["done"] == done and view["explorer"]["failed"] == failed
        cover = view["coverage"][0]
        assert (cover["region"], cover["universe"]) == ("USA", "TOP3000")
        assert cover["total"]["families"] == FAMILIES and cover["total"]["families_tried"] == looked
        assert sum(c["families_tried"] for c in cover["categories"]) == looked and cover["families_left"] == FAMILIES - looked
        assert {s["field_id"] for s in view["signals"]} <= {f[0] for f in FIELDS} and isinstance(view["days"], list)
    # an agent started before this code existed reports none of it: the page says so instead of showing zeros
    engine.conn.execute("UPDATE agent_state SET value = ? WHERE key = 'heartbeat'", (json.dumps({"status": "running"}),))
    old = api.explore_view()
    assert not old["agent"]["reports"] and old["quota"] == {} and old["coverage"]
    day = api.overview()["day"]
    assert (day["counted"], day["free"]) in ((done, 0), (0, 0))   # (0, 0) once the test's day is no longer "today"

