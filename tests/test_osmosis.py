"""The Osmosis lab: it reads my submitted alphas, suggests points by rules and by an LLM, and writes to the
platform only after the typed confirmation, with nothing but the points in each request."""

import json
import random
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from fake_sim import pnl_recordset
from test_agent import CONFIG, NOW, make_engine, world  # noqa: F401  (world is a fixture)
from vault.agent import osmosis
from vault.agent.llm import LLMReply
from vault.agent.osmosis import allocate, cap_groups, fit_budget, from_llm, gradual, idea_groups, lock_times, request_run, score_alpha
from vault.agent.settings import deep_merge
from vault.client.guard import WriteBlockedError, check_body
from vault.dashboard.server import Api
from vault.jobs.sync import _stamp, store_alphas
from vault.storage import db

LAB = {"explorer": {"enabled": False}, "team": {"enabled": False}, "scheduler": {"enabled": False},
       "robustness": {"enabled": False},
       "osmosis": {"every_seconds": 0, "pnl_per_step": 50, "points_per_scope": 100_000, "min_alphas": 10,
                   "gradual": {"max_move": 1.0}, "history_start": "2020-01-01"}}


class FakeLLM:
    name = "fake"

    def __init__(self, answer):
        self.answer, self.prompts, self.systems = answer, [], []

    def ask_json(self, system, prompt, schema, role="plan"):
        self.systems.append(system)
        self.prompts.append(prompt)
        out = self.answer(prompt)
        if isinstance(out, Exception):
            raise out
        return LLMReply(out, "fake-1", 5, 10, 10)


# -- the pure parts ------------------------------------------------------------------------------------

def test_points_are_whole_add_up_exactly_and_respect_the_cap():
    points = fit_budget({"a": 5, "b": 3, "c": 1, "d": 0, "e": -2}, 100_000)
    assert sum(points.values()) == 100_000 and set(points) == {"a", "b", "c"} and points["a"] > points["b"] > points["c"]
    capped = fit_budget({f"x{i}": w for i, w in enumerate([50, 10, 10, 10, 5, 5, 4, 3, 2, 1])}, 100_000, cap_share=0.15)
    assert sum(capped.values()) == 100_000 and max(capped.values()) <= 15_001 and min(capped.values()) >= 1
    assert fit_budget({"a": 1e-9, "b": 1}, 10)["a"] == 1                       # never under one point
    assert fit_budget({"a": 1, "b": 1}, 100, cap_share=0.1) == {"a": 50, "b": 50}      # a cap two alphas cannot keep
    assert fit_budget({}, 100) == {} and fit_budget({"a": 1, "b": 1, "c": 1}, 2) == {}


def test_no_group_holds_more_than_its_share():
    weights = {"a": 6, "b": 2, "c": 1, "d": 1}
    out = cap_groups(weights, {"a": "model", "b": "model", "c": "news", "d": "analyst"}, 0.5)
    assert out["a"] + out["b"] == pytest.approx(0.5) and sum(out.values()) == pytest.approx(1.0)
    assert out["a"] / out["b"] == pytest.approx(3.0) and out["c"] == pytest.approx(out["d"])
    one = cap_groups(weights, {k: "model" for k in weights}, 0.35)             # one group: the cap cannot hold, nothing breaks
    assert sum(one.values()) == pytest.approx(1.0)


def test_the_lock_is_sunday_night_est_and_counts_the_week_after_next():
    got = lock_times(datetime(2026, 2, 4, 12, 0, tzinfo=timezone.utc))         # a Wednesday; the guide's own example
    assert got["lock"].startswith("2026-02-08T23:59") and got["used_from"] == "2026-02-16" and got["used_to"] == "2026-02-22"
    late = lock_times(datetime(2026, 2, 9, 5, 30, tzinfo=timezone.utc))        # Monday 00:30 EST: the lock has just passed
    assert late["lock"].startswith("2026-02-15T23:59")


def test_alphas_that_move_together_are_one_idea():
    corr = {("a", "b"): 0.9, ("b", "c"): 0.75, ("a", "c"): 0.2, ("c", "d"): 0.1}
    groups = idea_groups(["a", "b", "c", "d"], corr, 0.7)
    assert groups["a"] == groups["b"] == groups["c"] != groups["d"]


def fact(alpha_id, sharpe, investable=None, turnover=0.1, os_is=0.8, dataset="ds1", category="model", **more):
    f = {"alpha_id": alpha_id, "type": "REGULAR", "sharpe": sharpe, "investable": investable, "turnover": turnover, "os_is": os_is,
         "dataset": dataset, "category": category, "now": 0, "measured": True, **more}
    score_alpha(f, {}, 0.8)
    return f


def test_the_score_uses_what_the_platform_reports():
    solid, weak, fast = fact("s", 2.0, 1.8), fact("w", 2.0, 0.6), fact("f", 2.0, 1.2, turnover=0.4)
    unknown, fading = fact("u", 2.0, None), fact("d", 2.0, 1.8, os_is=0.0)
    assert solid["score"] > fading["score"] > 0 and solid["score"] > unknown["score"] > weak["score"]
    assert weak["weak_investable"] and "70%" in weak["notes"][-1] and not solid["weak_investable"]       # [OG]: down by ~60% or more
    assert fast["score"] == pytest.approx(solid["score"] * 1.2 / 1.8 * 0.5) and "turnover" in fast["notes"][0]
    assert unknown["base"] == pytest.approx(1.6) and "estimated" in unknown["notes"][0]                  # unknown is said, not hidden
    assert not fact("n", -0.5)["eligible"] and fact("n", None)["score"] == 0


def test_the_rules_keep_one_alpha_per_idea_and_follow_the_guides_exceptions():
    facts = [fact(f"g{i:02d}", 2.5 - i * 0.05, 2.0 - i * 0.04, dataset=f"ds{i}", category=f"cat{i % 5}") for i in range(11)]
    twin = fact("twin", 2.4, 1.9, dataset="ds0", category="cat0")
    weak_same = fact("weak_same", 3.0, 0.9, dataset="ds1", category="cat1")       # falls 70%, moves with g01, on g01's dataset
    weak_new = fact("weak_new", 3.0, 0.9, dataset="other", category="cat9")       # falls 70%, but on a dataset of its own
    unread = fact("unread", 2.6, 2.1, dataset="ds77", category="cat7")
    unread["measured"] = False
    facts += [twin, weak_same, weak_new, unread]
    corr = {tuple(sorted(("twin", "g00"))): 0.93, tuple(sorted(("weak_same", "g01"))): 0.5, tuple(sorted(("weak_new", "g02"))): 0.5}
    points = allocate(facts, corr, {}, {"points_per_scope": 100_000, "min_alphas": 10})
    assert sum(points.values()) == 100_000 and len(points) >= 10
    assert "twin" not in points and "the same idea as g00" in twin["why"] and twin["corr_max"] == 0.93
    assert "weak_same" not in points and "neither unique nor on a different dataset" in weak_same["why"]
    assert "weak_new" in points and weak_new["why"].startswith("kept although")
    assert "unread" not in points and "could not be compared" in unread["why"]      # unknown correlation is not "unique"
    assert max(points.values()) <= 15_001 and points["g00"] >= points["g10"]
    by_cat = {}
    for f in facts:
        by_cat[f["category"]] = by_cat.get(f["category"], 0) + points.get(f["alpha_id"], 0)
    assert max(by_cat.values()) <= 35_100


def test_too_few_alphas_are_filled_up_or_the_scope_gets_no_allocation():
    facts = [fact(f"a{i}", 2.0, 1.6, dataset=f"d{i}") for i in range(10)]
    corr = {tuple(sorted(("a0", f"a{i}"))): 0.9 for i in range(1, 4)}             # three twins of a0
    points = allocate(facts, corr, {}, {"min_alphas": 10})
    assert len(points) == 10 and "kept to reach 10 alphas" in facts[1]["why"]
    assert allocate(facts[:6], {}, {}, {"min_alphas": 10}) == {}


def test_far_below_the_best_is_measured_against_an_alpha_that_can_be_in_the_mix():
    facts = [fact("top", 9.0, 8.0, dataset="dt", measured=False)] + [fact(f"a{i}", 2.0, 1.6, dataset=f"d{i}") for i in range(12)]
    points = allocate(facts, {}, {}, {"min_alphas": 10})
    assert "top" not in points and "not read" in facts[0]["why"]                  # unknown PnL: no points
    assert len(points) == 12 and all(f["why"] == "kept" for f in facts[1:])       # and it does not push the others out


def test_a_valid_allocation_changes_gradually():
    now = {f"a{i}": 10_000 for i in range(10)}
    target = {f"b{i}": 10_000 for i in range(10)}
    step = gradual(target, now, 100_000, 10, 0.5, 0.005)
    assert sum(step.values()) == 100_000 and len(step) == 20 and all(v == 5_000 for v in step.values())
    assert gradual(target, now, 100_000, 10, 1.0, 0.005) == target                # no limit
    assert gradual(target, {"a0": 500}, 100_000, 10, 0.5, 0.005) == target        # nothing valid to protect: straight to the target
    near = {**now, "a0": 9_000, "b0": 1_000}
    assert gradual(near, now, 100_000, 10, 0.5, 0.005) == near                    # a small change is not slowed


def test_the_llm_split_must_keep_the_platforms_rules():
    labels = {f"A{i:02d}": f"id{i}" for i in range(1, 13)}
    data = {"allocations": [{"label": f"a{i:02d}", "points": 10 + i, "why": "x"} for i in range(1, 12)]
            + [{"label": "ZZ9", "points": 99999}, {"label": "A12", "points": -5}],
            "left_out": [{"label": "A12", "why": "twin of A01"}]}
    points, why, problem = from_llm(data, labels, {"points_per_scope": 100_000, "min_alphas": 10})
    assert problem is None and sum(points.values()) == 100_000 and len(points) == 11 and "id12" not in points
    assert why["id12"].startswith("left out by the LLM") and max(points.values()) <= 15_001
    few, _, problem = from_llm({"allocations": data["allocations"][:4]}, labels, {"min_alphas": 10})
    assert few == {} and "at least 10" in problem


# -- the write guard -----------------------------------------------------------------------------------

@pytest.mark.parametrize("body, ok", [
    ({"osmosisPoints": 2500}, True), ({"osmosisPoints": None}, True), ({"osmosisPoints": 100_000}, True),
    ({"osmosisPoints": 0}, False), ({"osmosisPoints": 100_001}, False), ({"osmosisPoints": 12.5}, False),
    ({"osmosisPoints": True}, False), ({"osmosisPoints": "500"}, False),
    ({"osmosisPoints": 500, "tags": ["x"]}, False), ({"osmosisPoints": 500, "name": "x"}, False),
    ({"status": "ACTIVE"}, False), ({"name": "x"}, False)])
def test_a_patch_carries_the_points_alone_or_is_refused(body, ok):
    if ok:
        check_body("PATCH", json.dumps(body))
    else:
        with pytest.raises(WriteBlockedError):
            check_body("PATCH", json.dumps(body))


def test_a_read_only_client_cannot_set_points(make_client):
    client, _ = make_client([(200, {}, {})])
    with pytest.raises(WriteBlockedError):
        client.request("PATCH", "/alphas/ABC123", json={"osmosisPoints": 10})


# -- the lab against a fake platform -----------------------------------------------------------------------

def series(seed, drift=0.06, days=900, like=None, noise=0.0):
    rng = random.Random(seed)
    base = like if like is not None else [rng.gauss(drift, 1.0) for _ in range(days)]
    return [b + rng.gauss(0, noise) for b in base] if noise else list(base)


def submitted(alpha_id, sharpe, investable, dataset, turnover=0.1, os_is=0.8, points=None, kind="REGULAR", region="USA", delay=1):
    alpha = {"id": alpha_id, "type": kind, "status": "ACTIVE", "dateCreated": "2025-03-01T00:00:00-05:00",
             "dateSubmitted": "2025-03-02T00:00:00-05:00", "osmosisPoints": points,
             "settings": {"instrumentType": "EQUITY", "region": region, "universe": "TOP3000", "delay": delay, "decay": 4,
                          "neutralization": "SUBINDUSTRY", "truncation": 0.08, "maxTrade": "ON"},
             "is": {"sharpe": sharpe, "fitness": 1.4, "turnover": turnover, "returns": 0.08, "drawdown": 0.04, "margin": 0.0012,
                    "bookSize": 20_000_000, "checks": []},
             "os": {"osISSharpeRatio": os_is}}
    if investable is not None:
        alpha["is"]["investabilityConstrained"] = {"sharpe": investable, "fitness": 1.0}
    if kind == "SUPER":
        alpha["selection"], alpha["combo"] = {"code": "sharpe > 2"}, {"code": "combo_a(alpha)"}
    else:
        alpha["regular"] = {"code": f"rank(field_of_{dataset})", "operatorCount": 2}
    return alpha, dataset


class Platform:
    """My submitted alphas as the platform lists them, and what a PATCH does to them."""

    def __init__(self, server):
        self.server, self.alphas, self.refuse, self.list_calls, self.filter_ok = server, {}, set(), [], True

    def handler(self, request):
        url = urlsplit(request.url)
        if request.method == "GET" and url.path == "/users/self/alphas":
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            self.list_calls.append(q)
            if "settings.region" in q and not self.filter_ok:
                return (400, {"detail": "Unknown filter"}, {})
            rows = [a for a in self.alphas.values() if a["status"] == q.get("status", a["status"])
                    and ("settings.region" not in q or (a["settings"]["region"] == q["settings.region"]
                                                       and str(a["settings"]["delay"]) == q["settings.delay"]))]
            start, size = int(q.get("offset", 0)), int(q.get("limit", 100))
            return (200, {"count": len(rows), "results": rows[start:start + size]}, {})
        if request.method == "PATCH" and url.path.startswith("/alphas/"):
            alpha_id, body = url.path.split("/")[2], json.loads(request.body)
            self.server.patches.setdefault("all", []).append((alpha_id, body))
            if alpha_id in self.refuse:
                return (400, {"detail": "Osmosis points cannot be set for this alpha"}, {})
            self.alphas[alpha_id]["osmosisPoints"] = body["osmosisPoints"]
            return (200, {"id": alpha_id}, {})
        if request.method == "GET" and url.path.startswith("/alphas/") and url.path.count("/") == 2:
            return (200, self.alphas[url.path.split("/")[2]], {})
        return self.server.handler(request)


def book(world, clock, answer=None, extra=None, points=None):
    """Fourteen submitted alphas in USA delay 1 (and one in another scope): ten good ones on their own datasets, a
    twin of the best, a SuperAlpha, one that dies under investability constraints, one that trades too fast."""
    conn, _, server, adapter = world
    plat = Platform(server)
    adapter.handler = plat.handler
    base = series("G00")
    rows = [submitted(f"G{i:02d}", 2.6 - 0.1 * i, 2.2 - 0.09 * i, f"dsg{i}") for i in range(10)]
    rows += [submitted("TWIN", 2.3, 1.9, "dsg0"), submitted("SUPER1", 4.0, 3.0, "superalpha", kind="SUPER"),
             submitted("WEAK", 2.8, 0.7, "dsg1"), submitted("FAST", 2.4, 1.2, "dsfast", turnover=0.45),
             submitted("EUR1", 2.0, 1.7, "dseur", region="EUR")]
    cats = ["model", "analyst", "news", "fundamental", "sentiment"]
    with db.Transaction(conn):
        for n, (alpha, dataset) in enumerate(rows):
            if points and alpha["id"] in points:
                alpha["osmosisPoints"] = points[alpha["id"]]
            plat.alphas[alpha["id"]] = alpha
            store_alphas(conn, [{**alpha, "osmosisPoints": None}], "test", NOW)      # the vault knows them from an earlier sync
            if alpha["type"] != "SUPER":
                db.upsert(conn, "datasets", _stamp({"dataset_id": dataset, "instrument_type": "EQUITY", "region": "USA", "delay": 1,
                                                    "universe": "TOP3000", "name": f"Data {dataset}", "category_id": cats[n % 5],
                                                    "category_name": cats[n % 5].title(), "raw_json": "{}"}, NOW),
                          ("dataset_id", "instrument_type", "region", "delay", "universe"))
                db.upsert(conn, "datafields", _stamp({"field_id": f"field_of_{dataset}", "instrument_type": "EQUITY", "region": "USA",
                                                      "delay": 1, "universe": "TOP3000", "dataset_id": dataset, "type": "MATRIX",
                                                      "coverage": 0.9, "category_id": cats[n % 5]}, NOW),
                          ("field_id", "instrument_type", "region", "delay", "universe"))
                conn.execute("INSERT OR REPLACE INTO alpha_datafields(alpha_id, part, field_id, occurrences, region, delay, dataset_id, "
                             "field_type) VALUES (?, 'regular', ?, 1, 'USA', 1, ?, 'MATRIX')", (alpha["id"], f"field_of_{dataset}", dataset))
    for alpha, _ in rows:
        like = (series("TWIN", like=base, noise=0.25) if alpha["id"] == "TWIN" else base if alpha["id"] == "G00" else
                series("WEAK", like=series("G01"), noise=1.7) if alpha["id"] == "WEAK" else series(alpha["id"]))     # WEAK: about 0.5 with G01
        server.pnl[alpha["id"]] = pnl_recordset(alpha["id"], like=like)
    engine = make_engine(world, clock, config=deep_merge(deep_merge(CONFIG, LAB), extra or {}), ideas=[])
    engine.setup()
    engine.team.llm = FakeLLM(answer if callable(answer) else (lambda prompt: answer)) if answer is not None else None
    if answer is None:
        engine.cfg = deep_merge(engine.cfg, {"osmosis": {"llm": {"enabled": False}}})
    return engine, plat


def run(engine, clock, loops=400):
    conn = engine.conn
    for _ in range(loops):
        engine._step("run", False)
        for job in (engine.osmosis.task, engine.osmosis.work):
            if job is not None:
                try:
                    job["future"].result(timeout=20)
                except Exception:
                    pass
        clock.sleep(4)
        if not conn.execute("SELECT 1 FROM osmosis_runs WHERE status IN ('requested', 'loading', 'judging') "
                            "OR apply_status IN ('requested', 'applying')").fetchone() and engine.osmosis.task is None:
            break
    return [dict(r) for r in conn.execute("SELECT * FROM osmosis_runs ORDER BY run_id")]


def ask(engine, region="USA", delay=1, kind="suggest"):
    with db.Transaction(engine.conn):
        return request_run(engine.conn, region, delay, NOW, kind)


def api_of(engine):
    class S:
        db_path = engine.conn.execute("PRAGMA database_list").fetchone()[2]
        root = Path(osmosis.__file__).parents[3]             # the project's own config/agent.yaml
    api = Api.__new__(Api)
    api.settings = S()
    api.heartbeat = lambda conn: {"alive": True, "osmosis": {"state": "idle"}}
    return api


def test_a_scope_gets_a_suggestion_by_the_rules_and_nothing_is_written(world, clock):
    engine, plat = book(world, clock)
    assert ask(engine) and not ask(engine)                                  # one run per scope at a time
    row = run(engine, clock)[-1]
    assert row["status"] == "done" and row["pool"] == 14 and row["measured"] == 14, row["note"]
    final, alphas = json.loads(row["final_json"]), {a["alpha_id"]: a for a in json.loads(row["alphas_json"])}
    assert sum(final.values()) == 100_000 and len(final) >= 10 and "EUR1" not in alphas
    assert "TWIN" not in final and "the same idea as G00" in alphas["TWIN"]["why"] and alphas["TWIN"]["idea"] == alphas["G00"]["idea"]
    assert "WEAK" not in final and "investability" in alphas["WEAK"]["why"]
    assert final["G00"] > final["G09"] and alphas["FAST"]["score"] < alphas["G09"]["score"]
    assert alphas["G00"]["category_name"] == "Model" and alphas["SUPER1"]["category_name"] == "SuperAlpha"
    mix = json.loads(row["portfolio_json"])
    assert mix["final"]["alphas"] == len(final) and mix["final"]["sharpe"] > 0 and mix["now"] is None and not mix["slowed"]
    assert "the LLM is switched off" in row["note"] and row["llm_json"] is None
    # read-only: the list (scope filter first), one PnL per alpha, and not a single write
    methods = {p.split(" ")[0] for p in world[3].paths() if not p.endswith("/authentication")}
    assert methods == {"GET"} and plat.list_calls[0]["settings.region"] == "USA" and plat.list_calls[0]["status"] == "ACTIVE"
    assert all(a["osmosisPoints"] is None for a in plat.alphas.values())
    assert sum(1 for p in world[3].paths() if p.endswith("/recordsets/pnl")) == 14


def test_the_llm_gives_the_final_split_within_the_rules(world, clock):
    def answer(prompt):
        labels = [line.split(" | ")[0] for line in prompt.splitlines() if line[:1] == "A" and " | " in line]
        return {"allocations": [{"label": lab, "points": 30 if n == 0 else 5, "why": "carries the mix" if n == 0 else "steady"}
                                for n, lab in enumerate(labels[:12])],
                "summary": "Spread over ten datasets.", "risks": ["all alphas are SUBINDUSTRY neutral"], "confidence": 0.7}
    engine, _ = book(world, clock, answer=answer)
    ask(engine)
    row = run(engine, clock)[-1]
    final, llm = json.loads(row["final_json"]), json.loads(row["llm_json"])
    assert row["status"] == "done" and llm["used"] and llm["summary"] == "Spread over ten datasets." and llm["provider"] == "fake"
    assert sum(final.values()) == 100_000 and len(final) == 12 and max(final.values()) <= 15_001       # 30 of 85 is over the cap
    alphas = json.loads(row["alphas_json"])
    assert all(a["final"] == final.get(a["alpha_id"], 0) for a in alphas) and any(a["ai_why"] == "carries the mix" for a in alphas)
    prompt, system = engine.team.llm.prompts[-1], engine.team.llm.systems[-1]
    assert "exactly 100000 points" in system and "at least 10 alphas" in system
    assert "G00" not in prompt.split("Formulas")[0] and "A01 | " in prompt           # alpha ids stay here: the LLM sees labels
    assert "rank(field_of_dsg0)" in prompt                                           # this provider may see my formulas
    assert engine.conn.execute("SELECT COUNT(*) FROM llm_calls WHERE purpose = 'osmosis:allocate' AND ok = 1").fetchone()[0] == 1


def test_an_llm_answer_that_breaks_the_rules_is_not_used(world, clock):
    engine, _ = book(world, clock, answer={"allocations": [{"label": "A01", "points": 100000}], "summary": "all in"})
    ask(engine)
    row = run(engine, clock)[-1]
    assert row["status"] == "done" and json.loads(row["final_json"]) == json.loads(row["rule_json"])
    assert "at least 10" in row["note"] and json.loads(row["llm_json"])["used"] is False


def test_points_change_only_after_the_typed_confirmation_and_each_request_carries_only_points(world, clock):
    now = {f"G{i:02d}": 10_000 for i in range(9)}
    now["TWIN"] = 10_000                                                    # valid today: 100,000 points on ten alphas
    engine, plat = book(world, clock, points=now)
    api = api_of(engine)
    ask(engine)
    row = run(engine, clock)[-1]
    final = json.loads(row["final_json"])
    assert json.loads(row["portfolio_json"])["now"]["alphas"] == 10 and "TWIN" not in final
    view = api.osmosis_view()
    usa = next(s for s in view["scopes"] if (s["region"], s["delay"]) == ("USA", 1))
    assert usa["state"] == "valid" and usa["points"] == 100_000 and view["valid_scopes"] == 1 and view["runs"][0]["phrase"] == "APPLY USA D1"
    # without the phrase nothing happens
    assert not api.osmosis_action({"apply": row["run_id"], "confirm": "yes"})["ok"]
    assert not api.osmosis_action({"apply": row["run_id"]})["ok"]
    run(engine, clock)
    assert not world[2].patches and plat.alphas["TWIN"]["osmosisPoints"] == 10_000
    # with it: one PATCH per changed alpha, lower first, and the platform ends at the suggestion
    assert api.osmosis_action({"apply": row["run_id"], "confirm": " apply usa d1 "})["ok"]
    row = run(engine, clock)[-1]
    assert row["apply_status"] == "applied", row["note"]
    sent = world[2].patches["all"]
    assert all(set(body) == {"osmosisPoints"} for _, body in sent) and len({a for a, _ in sent}) == len(sent)
    there = {a: v["osmosisPoints"] for a, v in plat.alphas.items() if v["osmosisPoints"]}
    assert there == final and ("TWIN", {"osmosisPoints": None}) in sent
    kinds = [0 if body["osmosisPoints"] and body["osmosisPoints"] < now.get(a, 0) else 1 if body["osmosisPoints"] is None else 2
             for a, body in sent]
    assert kinds == sorted(kinds)                                           # lower, then take away, then raise
    assert not any("/submit" in p for p in world[3].paths())
    assert not api.osmosis_action({"apply": row["run_id"], "confirm": "APPLY USA D1"})["ok"]       # not twice
    # and back again
    assert not api.osmosis_action({"restore": row["run_id"], "confirm": "APPLY USA D1"})["ok"]
    assert api.osmosis_action({"restore": row["run_id"], "confirm": "RESTORE USA D1"})["ok"]
    row = run(engine, clock)[-1]
    assert row["apply_status"] == "applied" and json.loads(row["apply_json"])["mode"] == "restore"
    assert {a: v["osmosisPoints"] for a, v in plat.alphas.items() if v["osmosisPoints"]} == now


def test_a_refusal_stops_the_writing_at_once(world, clock):
    engine, plat = book(world, clock)
    api = api_of(engine)
    ask(engine)
    row = run(engine, clock)[-1]
    plat.refuse = {sorted(json.loads(row["final_json"]))[0]}                # the first alpha the lab will send
    assert api.osmosis_action({"apply": row["run_id"], "confirm": "APPLY USA D1"})["ok"]
    row = run(engine, clock)[-1]
    assert row["apply_status"] == "failed" and "refused" in row["note"] and len(world[2].patches["all"]) == 1
    assert all(a["osmosisPoints"] is None for a in plat.alphas.values())


def test_the_apply_button_can_be_switched_off_and_old_suggestions_are_not_applied(world, clock):
    engine, plat = book(world, clock, extra={"osmosis": {"apply": {"max_age_hours": 1}}})
    api = api_of(engine)
    ask(engine)
    row = run(engine, clock)[-1]
    engine.conn.execute("UPDATE osmosis_runs SET finished_at = '2026-01-01T00:00:00+00:00' WHERE run_id = ?", (row["run_id"],))
    assert api.osmosis_action({"apply": row["run_id"], "confirm": "APPLY USA D1"})["ok"]
    row = run(engine, clock)[-1]
    assert row["apply_status"] == "failed" and "make a new one" in row["note"] and not world[2].patches


def test_my_points_are_read_for_every_scope_and_a_refused_filter_falls_back(world, clock):
    engine, plat = book(world, clock, points={"G00": 700, "EUR1": 300})
    plat.filter_ok = False
    plat.alphas["NEW1"] = submitted("NEW1", 2.2, 1.9, "dsg3", points=50)[0]      # submitted after the vault's last sync
    world[2].pnl["NEW1"] = pnl_recordset("NEW1", like=series("NEW1"))
    ask(engine, None, None, "refresh")
    row = run(engine, clock)[-1]
    assert row["status"] == "done" and row["kind"] == "refresh" and row["pool"] == 16
    got = dict(engine.conn.execute("SELECT alpha_id, osmosis_points FROM alphas WHERE osmosis_points IS NOT NULL"))
    assert got == {"G00": 700, "EUR1": 300, "NEW1": 50}
    ask(engine)                                                             # the scope filter is refused: the plain list is read
    row = run(engine, clock)[-1]
    assert row["status"] == "done" and row["pool"] == 15
    new = next(a for a in json.loads(row["alphas_json"]) if a["alpha_id"] == "NEW1")
    assert new["category_name"] == "Unknown" and new["now"] == 50            # its data fields are not analysed yet: said, not guessed
    assert any("settings.region" in q for q in plat.list_calls) and "settings.region" not in plat.list_calls[-1]


def test_a_scope_with_too_few_alphas_gets_no_suggestion_and_the_tab_says_why(world, clock):
    engine, _ = book(world, clock)
    api = api_of(engine)
    assert not api.osmosis_action({"suggest": "EUR:1"})["ok"]               # one alpha there
    assert not api.osmosis_action({"suggest": "nonsense"})["ok"]
    assert api.osmosis_action({"suggest": "usa:1"})["ok"] and api.osmosis_action({"refresh": True})["ok"]
    rows = run(engine, clock)
    assert [r["status"] for r in rows] == ["done", "done"]
    view = api.osmosis_view()
    assert view["ready"] and view["rules"] == {"points_per_scope": 100_000, "min_alphas": 10, "min_scopes": 3}
    card = view["runs"][0]
    assert card["alphas"][0]["url"].endswith(card["alphas"][0]["alpha_id"]) and card["portfolio"]["final"]["category_name"]
    assert api._osmosis_counts(engine.conn) == {"open": 0}


def test_the_page_has_the_tab_and_talks_only_to_its_own_endpoint():
    page = (Path(osmosis.__file__).parents[1] / "dashboard" / "index.html").read_text(encoding="utf-8")
    assert 'OS="Osmosis"' in page and '[OS]:"/api/osmosis"' in page and 'post("/api/osmosis",b)' in page
    assert "Type <b>${esc(r.phrase)}</b> to go on" in page and "/submit" not in page
