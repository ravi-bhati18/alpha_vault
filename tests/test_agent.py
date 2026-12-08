import json
import random

import pytest

from conftest import LOGIN_OK, test_settings
from fake_sim import FakeSimServer, pnl_recordset
from vault.agent.correlation import pearson, returns_from_recordset
from vault.agent.engine import Engine, evaluate, signature
from vault.agent.ideas import Idea, idea_errors, load_ideas
from vault.agent.settings import coerce, deep_merge
from vault.agent.simulator import SimulationPool
from vault.client.guard import WriteBlockedError
from vault.jobs.sync import _stamp, store_alphas
from vault.storage import db

NOW = "2026-11-16T00:00:00+00:00"
OPS = ["ts_backfill", "vec_avg", "ts_zscore", "ts_delta", "ts_rank", "group_neutralize", "group_rank", "rank",
       "ts_decay_linear", "hump", "winsorize", "ts_av_diff"]
IDEAS = [
    Idea("p_level", "probe", "{x}"),
    Idea("p_z", "probe", "ts_zscore({x}, 252)"),
    Idea("e_rank", "expand", "ts_rank({x}, {d})", params={"d": [22, 66]}),
    Idea("r_gn", "refine", "group_neutralize({expr}, {g})", params={"g": "$groups"}, fixes=["LOW_SHARPE"]),
    Idea("r_decay", "refine", "{expr}", settings={"decay": [6, 12]}, fixes=["HIGH_TURNOVER", "LOW_FITNESS"]),
]
CONFIG = {
    "quota": {"simulations_per_day": 1000, "free_unused_fields": False},
    "properties": {"enabled": False},             # alpha properties have their own tests (test_platform.py)
    "simulation": {"max_concurrent": 3, "batch_size": 4, "poll_seconds": 1, "settings_from_history": True,
                   "default_settings": {"decay": 0, "neutralization": "SUBINDUSTRY", "truncation": 0.08,
                                        "pasteurization": "ON", "nanHandling": "ON", "unitHandling": "VERIFY",
                                        "maxTrade": "OFF", "testPeriod": "P2Y"}},
    "scope": {"targets": [{"region": "USA", "delay": 1, "universe": "TOP3000"}], "groups": ["industry"],
              "min_field_coverage": 0.5, "skip_fields_i_used": True, "field_types": ["MATRIX", "VECTOR"]},
    "atoms": {"MATRIX": "ts_backfill({f}, 120)", "VECTOR": "ts_backfill(vec_avg({f}), 120)"},
    "search": {"explore_share": 0.5, "fields_per_pull": 5, "expand_min_score": 0.45, "expand_max_per_field": 4,
               "refine_min_score": 0.7, "max_refine_rounds": 2, "max_variants_per_parent": 6, "max_operators": 14},
    "finalize": {"max_self_corr": 0.65, "corr_years": 4, "min_overlap_days": 60, "pnl_fetch_per_loop": 4,
                 "platform_check": True, "max_check_tries": 3},
    "loop": {"sleep_seconds": 1, "idle_sleep_seconds": 5},
    "guard": {"enabled": False},      # the overfitting guard has its own tests (test_overfit_guard.py)
    "lanes": {"style": False, "expand_per_hypothesis": 0, "nugget": False},           # lanes have their own tests (test_lanes.py)
    "style": {"model_path": "no-such-model.json"},
}


def stats_fn(expr, settings):
    """Deterministic world: good1 needs group neutralisation, neg1 is inverted, turn1 needs decay."""
    if "broken" in expr:
        return {"error": "Invalid data field"}
    if "good1" in expr:
        if expr.startswith("group_neutralize(ts_backfill(good1"):
            return {"sharpe": 1.9, "fitness": 1.2}
        return {"sharpe": 1.25, "fitness": 0.8} if expr == "ts_backfill(good1, 120)" else {"sharpe": 0.3, "fitness": 0.1}
    if "neg1" in expr:
        if expr.startswith("-(ts_zscore("):
            return {"sharpe": 1.8, "fitness": 1.1}
        return {"sharpe": -1.8, "fitness": -1.1} if expr.startswith("ts_zscore(") else {"sharpe": 0.1, "fitness": 0.0}
    if "turn1" in expr and expr == "ts_backfill(turn1, 120)":
        return ({"sharpe": 2.0, "fitness": 1.3, "turnover": 0.3} if settings["decay"] >= 6
                else {"sharpe": 2.0, "fitness": 0.75, "turnover": 0.9})
    return {"sharpe": 0.1, "fitness": 0.02}


@pytest.fixture
def world(make_client, tmp_path):
    conn = db.connect(tmp_path / "brain.db")
    with db.Transaction(conn):
        for name in OPS:
            db.upsert(conn, "operators", _stamp({"name": name, "raw_json": "{}"}, NOW), ("name",))
        opts = [("region", "EQUITY", "", "USA"), ("universe", "EQUITY", "USA", "TOP3000"), ("delay", "EQUITY", "USA", "1"),
                ("neutralization", "EQUITY", "USA", "SUBINDUSTRY"), ("neutralization", "EQUITY", "USA", "MARKET")]
        for option, it, region, value in opts:
            db.upsert(conn, "settings_options", _stamp({"option": option, "instrument_type": it, "region": region,
                                                        "value": value, "kind": "choice", "raw_json": "{}"}, NOW),
                      ("option", "instrument_type", "region", "value"))
        db.upsert(conn, "datasets", _stamp({"dataset_id": "ds1", "instrument_type": "EQUITY", "region": "USA", "delay": 1,
                                            "universe": "TOP3000", "field_count": 6, "category_id": "model",
                                            "value_score": 3, "pyramid_multiplier": 1.2, "raw_json": "{}"}, NOW),
                  ("dataset_id", "instrument_type", "region", "delay", "universe"))
        fields = [("good1", 0.9), ("neg1", 0.9), ("turn1", 0.9), ("dull1", 0.8), ("broken", 0.8), ("sparse", 0.1),
                  ("mine_used", 0.95)]
        for field_id, coverage in fields:
            db.upsert(conn, "datafields", _stamp({"field_id": field_id, "instrument_type": "EQUITY", "region": "USA",
                                                  "delay": 1, "universe": "TOP3000", "dataset_id": "ds1",
                                                  "type": "MATRIX", "coverage": coverage, "category_id": "model"}, NOW),
                      ("field_id", "instrument_type", "region", "delay", "universe"))
        # One submitted alpha of mine: it uses `mine_used`, and is the correlation reference.
        store_alphas(conn, [{"id": "REF1", "type": "REGULAR", "status": "ACTIVE",
                             "dateSubmitted": "2026-01-01T00:00:00-05:00",
                             "settings": {"region": "USA", "delay": 1, "universe": "TOP3000", "decay": 4,
                                          "neutralization": "MARKET", "truncation": 0.08, "pasteurization": "ON",
                                          "nanHandling": "ON", "unitHandling": "VERIFY", "maxTrade": "OFF",
                                          "testPeriod": "P2Y"},
                             "regular": {"code": "rank(mine_used)"}, "is": {"sharpe": 2.0, "checks": [
                                 {"name": "LOW_SHARPE", "result": "PASS", "limit": 1.58, "value": 2.0},
                                 {"name": "LOW_FITNESS", "result": "PASS", "limit": 1.0, "value": 1.2}]}}], "test", NOW)
    server = FakeSimServer(stats_fn)
    server.pnl["REF1"] = pnl_recordset("REF1")
    client, adapter = make_client([LOGIN_OK], handler=server.handler, allow_simulation=True)
    return conn, client, server, adapter


def make_engine(world, clock, config=CONFIG, ideas=IDEAS):
    conn, client, server, _ = world
    return Engine(conn, client, config=config, ideas=list(ideas), clock=clock, sleep=clock.sleep,
                  rng=random.Random(7), echo=lambda _m: None)


def press_check_corr(engine, clock, loops=400):
    """What the owner does in the dashboard: press Check corr on every finalist waiting for it."""
    conn = engine.conn
    with db.Transaction(conn):
        for (alpha_id,) in conn.execute("SELECT alpha_id FROM agent_candidates WHERE verdict = 'checking'").fetchall():
            conn.execute("INSERT OR REPLACE INTO alpha_corr(alpha_id, source, status, requested_at) "
                         "VALUES (?, 'manual', 'requested', ?)", (alpha_id, NOW))
    for _ in range(loops):
        if engine.corr.job is None and not engine.corr.waiting():
            break
        engine.corr.step()
        clock.sleep(5)


def verdicts(conn):
    return {r["alpha_id"]: dict(r) for r in conn.execute(
        "SELECT * FROM agent_candidates WHERE verdict IN ('ready', 'correlated', 'check_failed', 'checking', 'passing')")}


def test_full_pipeline_finds_repairs_and_screens(world, clock):
    conn, client, server, adapter = world
    engine = make_engine(world, clock)
    # good1's fixed version has the same PnL as my submitted alpha; turn1's fails the platform check.
    engine.run(max_sims=300, stop_when_idle=True)
    press_check_corr(engine, clock)
    all_rows = [dict(r) for r in conn.execute("SELECT * FROM agent_candidates ORDER BY cand_id")]
    by_expr = {r["expression"]: r for r in reversed(all_rows)}      # first candidate per expression

    # History drives the base settings (decay 4, MARKET from my submitted alpha).
    probe = by_expr["ts_backfill(good1, 120)"]
    assert probe["stage"] == "probe" and probe["verdict"] == "promising"
    assert json.loads(probe["settings_json"])["decay"] == 4

    # Each discovery route produced an alpha that passed the in-sample checks.
    fixed = [r for e, r in by_expr.items() if e.startswith("group_neutralize(ts_backfill(good1")]
    flipped = by_expr["-(ts_zscore(ts_backfill(neg1, 120), 252))"]
    decayed = [r for r in all_rows if r["expression"] == "ts_backfill(turn1, 120)" and json.loads(r["settings_json"])["decay"] >= 6]
    assert fixed and fixed[0]["stage"] == "refine" and fixed[0]["idea_id"] == "r_gn"
    assert flipped["idea_id"] == "flip" and decayed
    for row in (fixed[0], flipped, decayed[0]):
        assert row["verdict"] in ("ready", "correlated", "check_failed") and row["alpha_id"]

    # Scope rules: low coverage and my own used field were never simulated; broken field failed cleanly.
    assert not any("sparse" in e or "mine_used" in e for e in by_expr)
    assert by_expr["ts_backfill(broken, 120)"]["status"] == "failed"
    # Nothing left in limbo, quota counted, and never a second simulation of the same thing.
    assert conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE status = 'running'").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM agent_sims").fetchone()[0] == 0
    # The daily count follows the platform: it counts successful simulations, so the failed one is not in it.
    done = conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE status = 'done'").fetchone()[0]
    assert engine.sims_today() == done > 0 and engine.submitted > done
    assert conn.execute("SELECT COUNT(*) - COUNT(DISTINCT sig) FROM agent_candidates").fetchone()[0] == 0
    # The agent's alphas are in the vault too.
    assert conn.execute("SELECT COUNT(*) FROM alphas WHERE alpha_id = ?", (flipped["alpha_id"],)).fetchone()[0] == 1
    # Only reads and simulation posts ever left the machine.
    assert {c.method for c in adapter.calls} <= {"GET", "POST"}
    assert {c.url.split("?")[0].rsplit("/", 1)[-1] for c in adapter.calls if c.method == "POST"} <= {"authentication", "simulations"}


def test_correlated_and_check_failed_are_not_ready(world, clock):
    conn, client, server, _ = world
    engine = make_engine(world, clock)
    original = server.handler

    def handler(request):
        spec = original(request)
        # Give every good1 alpha my submitted alpha's PnL, and make turn1 alphas fail the platform check.
        for alpha_id, alpha in server.alphas.items():
            code = alpha["regular"]["code"]
            if "good1" in code:
                server.pnl.setdefault(alpha_id, server.pnl["REF1"])
            if "turn1" in code:
                server.check_fail.setdefault(alpha_id, "SELF_CORRELATION")
        return spec

    client.session.get_adapter("https://").handler = handler
    engine.run(max_sims=300, stop_when_idle=True)
    press_check_corr(engine, clock)
    all_rows = [dict(r) for r in conn.execute("SELECT * FROM agent_candidates WHERE verdict IS NOT NULL")]
    rows = {r["expression"]: r for r in all_rows}
    good = next(r for r in all_rows if r["expression"].startswith("group_neutralize(ts_backfill(good1"))
    neg = rows["-(ts_zscore(ts_backfill(neg1, 120), 252))"]
    turn = next(r for r in all_rows if r["expression"] == "ts_backfill(turn1, 120)" and r["verdict"] != "promising")
    assert good["verdict"] == "correlated" and good["self_corr"] > 0.99 and good["self_corr_with"] == "REF1"
    assert neg["verdict"] == "ready" and neg["self_corr"] == pytest.approx(0.3)   # platform value replaces the estimate
    assert turn["verdict"] == "check_failed" and "SELF_CORRELATION" in turn["fails"]
    assert all("good1" not in r["expression"] and "turn1" not in r["expression"]
               for r in all_rows if r["verdict"] == "ready")


def test_pending_platform_verdict_is_unverified_not_failed(world, clock):
    conn, client, server, _ = world
    engine = make_engine(world, clock, config=deep_merge(CONFIG, {"correlation": {"wait_minutes": 5}}))
    original = server.handler

    def handler(request):
        if request.url.endswith("/correlations/self"):     # the platform never finishes computing
            return (200, None, {"Retry-After": "5"})
        return original(request)

    client.session.get_adapter("https://").handler = handler
    engine.run(max_sims=300, stop_when_idle=True)
    press_check_corr(engine, clock)
    verdicts = {r[0] for r in conn.execute("SELECT verdict FROM agent_candidates WHERE verdict IS NOT NULL")}
    assert "unverified" in verdicts and "ready" not in verdicts and "check_failed" not in verdicts


def test_quota_and_max_sims_are_respected(world, clock):
    conn, *_ = world
    cfg = deep_merge(CONFIG, {"quota": {"simulations_per_day": 6}})
    engine = make_engine(world, clock, config=cfg)
    engine.run(max_sims=300, stop_when_idle=True)
    press_check_corr(engine, clock)
    assert engine.sims_today() == 6
    # Six successful simulations, as the platform counts them. A failed one does not use the limit up.
    assert conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE status = 'done' AND sim_day IS NOT NULL").fetchone()[0] == 6

    engine2 = make_engine(world, clock, config=deep_merge(CONFIG, {"quota": {"simulations_per_day": 1000}}))
    engine2.run(max_sims=5)
    assert engine2.submitted == 5


def test_strict_quota_counts_failed_simulations_too(world, clock):
    conn, *_ = world
    cfg = deep_merge(CONFIG, {"quota": {"simulations_per_day": 6, "count_failed": True}})      # the count used until 3 Dec 2026
    engine = make_engine(world, clock, config=cfg)
    engine.run(max_sims=300, stop_when_idle=True)
    assert engine.sims_today() == 6
    assert conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE status IN ('done', 'failed') AND sim_day IS NOT NULL").fetchone()[0] == 6


def test_restart_recovers_running_simulations(world, clock):
    conn, client, server, _ = world
    engine = make_engine(world, clock)
    server.interrupt_after_posts = 2
    with pytest.raises(KeyboardInterrupt):
        engine.run(max_sims=300, stop_when_idle=True)
    press_check_corr(engine, clock)
    running = conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE status = 'running'").fetchone()[0]
    assert running > 0 and conn.execute("SELECT COUNT(*) FROM agent_sims").fetchone()[0] == 2

    server.interrupt_after_posts = None
    engine2 = make_engine(world, clock)
    engine2.run(max_sims=300, stop_when_idle=True)
    press_check_corr(engine2, clock)
    assert conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE status = 'running'").fetchone()[0] == 0
    # The simulations from before the crash were collected, not repeated.
    assert conn.execute("SELECT COUNT(*) - COUNT(DISTINCT alpha_id) FROM agent_candidates WHERE alpha_id IS NOT NULL").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE verdict IN ('ready', 'correlated', 'check_failed')").fetchone()[0] >= 3


def test_pool_adapts_to_platform_concurrency_limit(world, clock):
    conn, client, server, _ = world
    server.max_running = 1
    pool = SimulationPool(client, conn, max_concurrent=3, poll_seconds=1, clock=clock)
    payload = {"type": "REGULAR", "settings": {"region": "USA", "delay": 1}, "regular": "rank(x)"}
    assert pool.submit([1], [payload]).ok
    second = pool.submit([2], [dict(payload, regular="rank(y)")])
    assert second.busy and not second.ok and pool.learned_limit == 1 and not pool.has_slot()


def test_stop_and_pause_flags(world, clock):
    conn, *_ = world
    engine = make_engine(world, clock)
    sleeps = {"n": 0}

    def sleep(seconds):
        sleeps["n"] += 1
        clock.sleep(seconds)
        if sleeps["n"] == 3:
            engine.set_state("desired", "pause")
        if sleeps["n"] == 12:
            engine.set_state("desired", "stop")

    engine.sleep = sleep
    engine.run()
    paused_at = engine.submitted
    assert json.loads(engine.get_state("heartbeat"))["status"] == "stopped"
    assert 0 < paused_at < 40          # paused long before the tiny universe was exhausted


def test_agent_cannot_submit_or_patch(world):
    conn, client, *_ = world
    for method, path in (("POST", "/alphas/AL1/submit"), ("PATCH", "/alphas/AL1"), ("DELETE", "/alphas/AL1")):
        with pytest.raises(WriteBlockedError):
            client.send_once(method, path)


def test_read_only_client_cannot_simulate(make_client):
    client, adapter = make_client([LOGIN_OK])
    with pytest.raises(WriteBlockedError):
        client.send_once("POST", "/simulations", json={"regular": "close"})
    assert adapter.calls == []


def test_background_client_never_sends_credentials(make_client):
    from vault.client.auth import AuthError
    client, adapter = make_client([], interactive=False)
    with pytest.raises(AuthError, match="vault login"):
        client.get("/operators")
    assert adapter.calls == []


def test_evaluate_signature_and_settings():
    alpha = {"is": {"sharpe": -2.0, "fitness": -0.5, "checks": [
        {"name": "LOW_SHARPE", "result": "FAIL", "limit": 1.58}, {"name": "LOW_FITNESS", "result": "FAIL", "limit": 1.0}]}}
    ev = evaluate(alpha)
    assert ev.score == pytest.approx(-0.5) and not ev.passing and ev.fails == ["LOW_SHARPE", "LOW_FITNESS"]
    s = {"region": "USA", "universe": "TOP3000", "delay": 1, "decay": 4, "truncation": 0.08}
    assert signature("rank( close )", s) == signature("rank(close)", {**s, "decay": 4.0})
    assert signature("rank(close)", s) != signature("rank(close)", {**s, "decay": 5})
    assert coerce("quota.simulations_per_day", "4000") == 4000
    with pytest.raises(ValueError):
        coerce("quota.simulations_per_day", 99999)
    with pytest.raises(ValueError):
        coerce("simulation.default_settings", "x")


def test_idea_validation_and_real_library():
    ops = set(OPS)
    assert idea_errors(Idea("bad", "probe", "nonexistent_op({x})"), ops)
    assert idea_errors(Idea("bad2", "refine", "rank({x})"), ops)          # refine needs {expr}
    assert idea_errors(Idea("bad3", "expand", "ts_rank({x}, {d})"), ops)  # {d} has no values
    ideas, problems = load_ideas(set())                                   # no operator table: syntax only
    assert len(ideas) >= 30 and not problems
    assert {i.kind for i in ideas} == {"probe", "expand", "refine"}


def test_correlation_math():
    a = returns_from_recordset(pnl_recordset("a"))
    b = returns_from_recordset(pnl_recordset("b"))
    assert pearson(a, a) == pytest.approx(1.0)
    assert abs(pearson(a, b)) < 0.3
    assert pearson(a, {k: v for k, v in list(b.items())[:10]}) is None


def test_background_relogin_is_opt_in_and_tried_once(make_client):
    from dataclasses import replace
    from vault.client.auth import AuthError
    from vault.config import AuthSettings
    on = test_settings(auth=replace(AuthSettings(), background_relogin=True))
    # switched on: one login with the stored credentials, then normal work
    client, adapter = make_client([LOGIN_OK, (200, {"results": []}, {})], settings=on, interactive=False)
    client.get("/operators")
    assert [c.method for c in adapter.calls] == ["POST", "GET"]
    # BRAIN asks for biometrics: the agent cannot answer, says so, and does not try again
    persona = (401, None, {"WWW-Authenticate": "persona", "Location": "/authentication/persona?inquiry=x"})
    client, adapter = make_client([persona], settings=on, interactive=False)
    with pytest.raises(AuthError, match="biometric"):
        client.get("/operators")
    with pytest.raises(AuthError, match="Log in"):
        client.get("/operators")
    assert len(adapter.calls) == 1                 # exactly one authentication request for this expiry
    # a rejected password is never retried either
    client, adapter = make_client([(401, {}, {})], settings=on, interactive=False)
    for _ in range(3):
        with pytest.raises(AuthError):
            client.get("/operators")
    assert len(adapter.calls) == 1


def test_expired_session_warns_once_and_notifies(world, clock, no_desktop_notifications):
    conn, client, server, _ = world
    engine = make_engine(world, clock)
    from vault.client.auth import AuthError
    calls = {"n": 0}

    def step(desired, finalize):
        calls["n"] += 1
        if calls["n"] <= 5:
            raise AuthError("Session expired. Press Log in on the dashboard")
        engine.set_state("desired", "stop")
        return False

    engine._step = step
    engine.run()
    warnings = conn.execute("SELECT COUNT(*) FROM agent_events WHERE message LIKE 'Session expired%'").fetchone()[0]
    assert warnings == 1                                    # five failed loops, one event
    assert [t for t, _ in no_desktop_notifications] == ["Alpha Vault: BRAIN login needed"]
    assert conn.execute("SELECT COUNT(*) FROM agent_events WHERE message LIKE 'BRAIN session is back%'").fetchone()[0] == 1
