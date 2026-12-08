"""Sign flips of strongly negative results, and the value rule (margin and turnover)."""

import json

import pytest

from test_agent import NOW
from test_regions import JPN_OK, PROFILE, asia, make, near_miss  # noqa: F401  (asia is a fixture)
from vault.agent.engine import Engine
from vault.agent.quality import calmer, quantile
from vault.storage import db

FORM = "group_rank(ts_zscore(ts_backfill(mdl_a, 60), {}), country)"
FINALIST = ("passing", "unverified", "checking", "ready", "robust_test")


def put(engine, n, stage="style", **more):
    target = engine.targets[0]
    return engine.enqueue(FORM.format(n), dict(target.settings), stage=stage, idea_id=None, target=target,
                          field_id="mdl_a", dataset_id="model9", **more)


def test_the_sign_is_turned_once():
    assert Engine.turned("rank(x)") == "-(rank(x))" and Engine.turned("-(rank(x))") == "rank(x)"
    assert Engine.turned("-(a) + (b)") == "-(-(a) + (b))" and Engine.turned("  rank( x )  ") == "-(rank( x ))"


def test_a_strongly_negative_result_is_simulated_with_the_sign_turned(asia, clock):
    conn, _, server, _ = asia

    def stats(expr, settings):
        if "100" in expr:                     # the signal with the wrong sign
            sharpe = 1.9 if expr.startswith("-(") else -1.9
            return {"sharpe": sharpe, "fitness": 1.3 if sharpe > 0 else -1.3, "turnover": 0.15, "checks": JPN_OK}
        return {"sharpe": -0.6, "fitness": -0.3, "checks": JPN_OK}      # weak with either sign: left alone
    server.stats_fn = stats
    engine = make(asia, clock)
    engine.setup()
    with db.Transaction(conn):
        assert put(engine, 100) and put(engine, 101, stage="nugget")
    engine.run(max_sims=20, stop_when_idle=True)
    rows = {r["expression"]: dict(r) for r in conn.execute("SELECT * FROM agent_candidates WHERE status = 'done'")}
    original, turned = rows[FORM.format(100)], rows["-(" + FORM.format(100) + ")"]
    assert original["sharpe"] == -1.9 and original["flipped"] == 1
    assert (turned["stage"], turned["lane"], turned["idea_id"], turned["parent_id"]) == ("flip", "flip", "flip", original["cand_id"])
    assert turned["sharpe"] == 1.9 and turned["field_id"] == "mdl_a" and turned["flipped"] is None      # never turned back
    assert turned["verdict"] in FINALIST                       # judged with the other alphas of its field: the finalist
    assert rows[FORM.format(101)]["flipped"] is None and "-(" + FORM.format(101) + ")" not in rows       # Sharpe -0.6: not turned
    assert conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE stage = 'flip'").fetchone()[0] == 1
    assert engine.flips == {"queued": 1}
    # switched off: nothing is turned
    off = make(asia, clock, {"search": {"flip_min_sharpe": 0}})
    off.setup()
    assert off.flip(conn.execute("SELECT * FROM agent_candidates WHERE cand_id = ?", (original["cand_id"],)).fetchone(), -1.9) is False


def test_earlier_negative_results_get_their_turn_strongest_first(asia, clock):
    conn = asia[0]
    engine = make(asia, clock, {"search": {"flip_backlog_per_day": 2}})
    engine.setup()
    target = engine.targets[0]
    with db.Transaction(conn):
        for n, sharpe in ((1, -1.2), (2, -2.4), (3, -1.7), (4, -0.8), (5, 1.5)):
            near_miss(conn, target, n, FORM.format(200 + n), None, sharpe=sharpe)
        near_miss(conn, target, 6, FORM.format(206), None, stage="robust", sharpe=-3.0)        # a neighbour: never
        near_miss(conn, target, 7, FORM.format(207), None, sharpe=-3.0)
        conn.execute("UPDATE agent_candidates SET universe = 'TOP500' WHERE sig = 'nm7'")       # not a universe I work in
    assert engine.flip_backlog() == 2                               # two a day here, the strongest first
    queued = [r[0] for r in conn.execute("SELECT expression FROM agent_candidates WHERE stage = 'flip' ORDER BY priority DESC")]
    assert queued == ["-(" + FORM.format(202) + ")", "-(" + FORM.format(203) + ")"]
    assert dict(conn.execute("SELECT sig, flipped FROM agent_candidates WHERE sig LIKE 'nm%'").fetchall()) == \
        {"nm1": None, "nm2": 1, "nm3": 1, "nm4": None, "nm5": None, "nm6": None, "nm7": None}
    assert any("sign turned on 2 earlier results" in r[0] for r in conn.execute("SELECT message FROM agent_events"))
    assert engine.flip_backlog() == 0                               # not asked again within two minutes
    clock.sleep(200)
    assert engine.flip_backlog() == 0 and engine.flips == {"backlog": 2}          # today's number is used
    # a form that was simulated before is marked and not looked at again
    more = make(asia, clock)
    more.setup()
    with db.Transaction(conn):
        conn.execute("UPDATE agent_candidates SET flipped = NULL WHERE sig = 'nm2'")
    assert more.flip_backlog() == 1                                 # nm1; nm2's form exists already
    assert dict(conn.execute("SELECT sig, flipped FROM agent_candidates WHERE sig IN ('nm1', 'nm2')").fetchall()) == {"nm1": 1, "nm2": 2}


def test_thin_alphas_are_not_finalists_and_get_calmer_variants(asia, clock):
    conn, _, server, _ = asia

    def stats(expr, settings):
        calm = settings["decay"] >= 8                # the longer decay halves the turnover and lifts the margin
        return {"sharpe": 1.9, "fitness": 1.3, "turnover": 0.2 if calm else 0.55, "margin": 0.0009 if calm else 0.0002,
                "checks": JPN_OK}
    server.stats_fn = stats
    engine = make(asia, clock, {"quality": {"high_turnover": 0.3, "low_margin_bps": 5}})
    engine.setup()
    assert engine.quality.limits() == (0.3, 0.0005)
    assert engine.quality.thin(0.55, 0.0002) and not engine.quality.thin(0.55, 0.0009) and not engine.quality.thin(0.2, 0.0002)
    assert not engine.quality.thin(None, 0.0002) and not engine.quality.thin(0.55, None)
    with db.Transaction(conn):
        assert put(engine, 300)
    engine.run(max_sims=20, stop_when_idle=True)
    rows = [dict(r) for r in conn.execute("SELECT * FROM agent_candidates WHERE status = 'done' AND stage != 'robust' ORDER BY cand_id")]
    first = rows[0]
    assert first["verdict"] == "thin" and first["turnover"] == 0.55 and first["margin"] == 0.0002
    coach = {r["idea_id"]: r for r in rows[1:]}
    assert set(coach) == {"coach: decay 4 -> 8", "coach: smoothed with ts_mean 5"}        # the operators this platform copy has
    assert all(r["stage"] == "fix" and r["parent_id"] == first["cand_id"] for r in coach.values())
    assert coach["coach: decay 4 -> 8"]["verdict"] in FINALIST and coach["coach: decay 4 -> 8"]["margin"] == 0.0009
    assert coach["coach: smoothed with ts_mean 5"]["verdict"] == "thin"                  # still thin: left alone, no second round
    assert conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE idea_id LIKE 'coach:%'").fetchone()[0] == 2
    assert engine.quality.summary()["thin_seen"] == 2
    # the rule can be switched off: the same alpha is then a finalist
    conn.execute("DELETE FROM agent_candidates")
    free = make(asia, clock, {"quality": {"high_turnover": 0.3, "low_margin_bps": 5, "block_thin": False}})
    free.setup()
    with db.Transaction(conn):
        assert put(free, 301)
    free.run(max_sims=20, stop_when_idle=True)
    assert conn.execute("SELECT verdict FROM agent_candidates WHERE expression = ?", (FORM.format(301),)).fetchone()[0] in FINALIST


def test_limits_are_read_from_my_submitted_alphas(asia, clock):
    conn = asia[0]
    engine = make(asia, clock, {"quality": {"min_alphas": 4}})
    engine.setup()
    assert engine.quality.limits() == (None, None) and not engine.quality.thin(0.9, 0.00001)        # no turnover / margin stored yet
    values = [(0.05, 0.0020), (0.10, 0.0012), (0.15, 0.0008), (0.40, 0.0004)]
    for (turnover, margin), (alpha_id,) in zip(values, conn.execute("SELECT alpha_id FROM alphas ORDER BY alpha_id").fetchall()):
        conn.execute("UPDATE alphas SET is_turnover = ?, is_margin = ? WHERE alpha_id = ?", (turnover, margin, alpha_id))
    engine.quality.setup()
    high, low = engine.quality.limits()
    assert (high, low) == (quantile([v[0] for v in values], 0.9), quantile([v[1] for v in values], 0.25)) == (0.15, 0.0004)
    assert engine.quality.summary()["learned_from"] == 4 and engine.quality.summary()["low_margin_bps"] == 4.0
    few = make(asia, clock)                                    # 30 submitted alphas are needed by default
    few.setup()
    assert few.quality.limits() == (None, None)


def test_among_near_equal_finalists_the_higher_margin_wins(asia, clock):
    engine = make(asia, clock)
    row = lambda i, sharpe, margin, train=None: {"cand_id": i, "sharpe": sharpe, "train_sharpe": train, "margin": margin}  # noqa: E731
    ids = lambda rows: [r["cand_id"] for r in engine.quality.order(rows)]  # noqa: E731
    assert ids([row(1, 2.0, 0.0003), row(2, 1.9, 0.0010), row(3, 1.5, 0.0030)]) == [2, 1, 3]     # 1.9 is within 10 % of 2.0
    assert ids([row(1, 2.0, 0.0003), row(2, 1.7, 0.0010)]) == [1, 2]                              # 1.7 is not
    assert ids([row(1, 2.0, 0.0003, train=1.0), row(2, 1.2, 0.0001, train=2.2)]) == [2, 1]         # the train part decides first
    assert ids([row(1, 2.0, None), row(2, 1.95, None)]) == [1, 2]


def test_calmer_variants_use_what_the_platform_has():
    out = calmer("rank(x)", {"decay": 0}, {"ts_decay_linear", "hump", "ts_mean"}, 4)
    assert [label for _, _, label in out] == ["decay 0 -> 4", "smoothed with ts_decay_linear 5", "small changes not traded (hump 0.01)",
                                              "smoothed with ts_mean 5"]
    assert out[0][1] == {"decay": 4} and out[1][0] == "ts_decay_linear(rank(x), 5)" and out[2][0] == "hump(rank(x), hump=0.01)"
    assert calmer("rank(x)", {"decay": 6}, set(), 3) == [("rank(x)", {"decay": 12}, "decay 6 -> 12")] and calmer("rank(x)", {}, set(), 0) == []


def test_a_typing_mistake_in_a_limit_means_auto_and_no_alphas_means_no_limits(asia, clock):
    engine = make(asia, clock, {"quality": {"high_turnover": "o.3", "low_margin_bps": "", "min_alphas": 0}})
    engine.setup()                                                    # none of my alphas here has turnover and margin
    assert engine.quality.learned is None and engine.quality.limits() == (None, None)
    assert engine.quality.blocks(0.9, 0.0) is False and engine.quality.summary()["enabled"] is True
    engine.cfg["quality"].update({"high_turnover": 0.3, "low_margin_bps": "5"})
    assert engine.quality.limits() == (0.3, 0.0005) and engine.quality.blocks(0.9, 0.0) is True
    engine.cfg["quality"].update({"high_turnover": float("nan")})
    assert engine.quality.limits() == (None, 0.0005)


def test_results_waiting_for_their_field_do_not_hold_up_the_ones_behind(asia, clock):
    conn = asia[0]
    engine = make(asia, clock)
    engine.setup()
    target = engine.targets[0]
    with db.Transaction(conn):
        for n in range(1, 11):
            near_miss(conn, target, n, FORM.format(500 + n), None, sharpe=-3.0 - n / 100)
        near_miss(conn, target, 98, FORM.format(598), None, stage="refine", label="flip", sharpe=-4.0)    # a turned sign: never again
        near_miss(conn, target, 99, FORM.format(599), None, sharpe=-1.1)
    today = engine.today()
    for (cand_id,) in conn.execute("SELECT cand_id FROM agent_candidates WHERE sharpe < -2.5 AND sig != 'nm98'").fetchall():
        engine._flip_wait[cand_id] = today                            # ten stronger results wait for tomorrow's share
    assert engine.flip_backlog(chunk=2) == 1                          # a step tries eight: the one behind them gets its turn
    assert dict(conn.execute("SELECT sig, flipped FROM agent_candidates WHERE sig IN ('nm1', 'nm98', 'nm99')").fetchall()) == \
        {"nm1": None, "nm98": None, "nm99": 1}
