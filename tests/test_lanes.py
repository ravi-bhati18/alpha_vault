"""Style library, scoring model, style and expand lanes, retrieval, provider keys, feedback."""

import json
import random

import pytest

from test_agent import NOW, stats_fn, world  # noqa: F401  (fixture)
from test_research import RESEARCH, FakeLLM, research_world  # noqa: F401  (fixture)
from vault.agent import style
from vault.agent.engine import Engine
from vault.agent.llm import build_chain, key_hint, write_env_key
from vault.agent.retrieval import BM25, Retriever
from vault.agent.settings import deep_merge
from vault.jobs.sync import _stamp
from vault.storage import db


def test_templatize_and_family():
    code = "group_rank(ts_zscore(ts_backfill(vec_avg(anl_rev), 120), 63), industry) - rank(close)"
    t = style.templatize(code, ["anl_rev"])
    assert t == "group_rank(ts_zscore(ts_backfill(vec_avg({x}), 120), 63), industry)-rank(close)"
    assert style.family(t) == "group_rank(ts_zscore(ts_backfill(vec_avg({x}), N), N), industry)-rank(close)"
    assert style.fill(t, ["other_f"]).startswith("group_rank(ts_zscore(ts_backfill(vec_avg(other_f)")
    assert style.templatize("a = rank(f1); a", ["f1"]) is None                       # multi-statement: skipped
    two = style.templatize("rank(f_b) - rank(f_a)", ["f_a", "f_b"])
    assert two == "rank({x})-rank({y})"                                             # slots in order of first use
    assert style.templatize("rank(f1_x) + f1", ["f1"]) == "rank(f1_x)+{x}"            # whole names only


def test_model_learns_and_ranks():
    rng = random.Random(3)
    rows = []
    for _ in range(3000):
        good_family = rng.random() < 0.5
        feats = [f"fam={'A' if good_family else 'B'}", f"region={rng.choice(['USA', 'EUR'])}"]
        rows.append((feats, int(rng.random() < (0.3 if good_family else 0.03))))
    model = style.StyleModel.train(rows, epochs=3)
    assert model.predict(["fam=A", "region=USA"]) > 3 * model.predict(["fam=B", "region=USA"])
    assert style.auc([(model.predict(f), y) for f, y in rows]) > 0.7
    assert style.auc([(0.5, 1), (0.5, 0)]) == 0.5 and style.auc([(1, 1)]) is None


@pytest.fixture
def styled(research_world, tmp_path):  # noqa: F811
    """A vault with 300 of 'my' alphas: one pattern works on model scores, another never works."""
    conn = research_world[0]
    rng = random.Random(5)
    with db.Transaction(conn):
        for i in range(300):
            field = f"hist{i % 30}"
            if i < 30:
                db.upsert(conn, "datafields", _stamp({"field_id": field, "instrument_type": "EQUITY", "region": "USA", "delay": 1,
                                                      "universe": "TOP3000", "dataset_id": "ds1", "type": "MATRIX",
                                                      "coverage": 0.9, "description": f"Model score {i}"}, NOW),
                          ("field_id", "instrument_type", "region", "delay", "universe"))
            good_pattern = i % 2 == 0
            code = f"rank(ts_zscore(ts_backfill({field}, 120), 63))" if good_pattern else f"ts_delta({field}, 5)"
            sharpe = (2.0 if rng.random() < 0.6 else 0.5) if good_pattern else 0.2
            conn.execute(
                "INSERT INTO alphas(alpha_id, type, status, region, delay, universe, neutralization, decay, regular_code, "
                "is_sharpe, is_fitness, date_created, first_seen_at, last_synced_at) VALUES (?, 'REGULAR', 'UNSUBMITTED', "
                "'USA', 1, 'TOP3000', 'MARKET', 4, ?, ?, ?, ?, ?, ?)",
                (f"H{i}", code, sharpe, sharpe * 0.7, f"2026-10-{1 + i % 28:02d}T00:00:00+00:00", NOW, NOW))
            conn.execute("INSERT INTO alpha_datafields(alpha_id, part, field_id, occurrences, region, delay, dataset_id, field_type) "
                         "VALUES (?, 'regular', ?, 1, 'USA', 1, 'ds1', 'MATRIX')", (f"H{i}", field))
    path = tmp_path / "model.json"
    summary = style.build(conn, {"good_score": 1.0, "epochs": 3}, model_path=path, recent_count=1000)
    return research_world, path, summary


def test_build_learns_patterns_and_fields(styled):
    (conn, *_), path, summary = styled
    assert summary["patterns"] >= 2 and path.exists()
    good = conn.execute("SELECT * FROM style_patterns WHERE template = 'rank(ts_zscore(ts_backfill({x}, 120), 63))'").fetchone()
    bad = conn.execute("SELECT * FROM style_patterns WHERE template = 'ts_delta({x}, 5)'").fetchone()
    assert good["n"] == 150 and good["hit"] > 0.4 and bad["good"] == 0 and bad["hit"] < 0.15
    assert json.loads(good["settings_json"])["USA"] == {"neutralization": "MARKET", "decay": 4}
    assert json.loads(good["slot_types"]) == ["MATRIX"]
    rec = conn.execute("SELECT n, good, kind, stem FROM field_records WHERE field_id = 'hist3'").fetchone()
    assert rec[0] == 10 and rec[2] == "model_score" and rec[3] == "hist#"
    model = style.StyleModel.load(path)
    s = style.Style(conn, model)
    p_good, feats = s.predict("rank(ts_zscore(ts_backfill(good1, 120), 63))", {"region": "USA", "delay": 1, "universe": "TOP3000",
                                                                              "neutralization": "MARKET", "decay": 4})
    p_bad, _ = s.predict("ts_delta(good1, 5)", {"region": "USA", "delay": 1, "universe": "TOP3000", "neutralization": "MARKET", "decay": 4})
    assert p_good > 3 * p_bad and any(f.startswith("fam=") for f in feats)
    assert any("rank(ts_zscore" in line for line in s.lines_for(["model_score"], "USA"))
    assert not style.stale(conn)


def test_style_lane_fills_the_quota_with_my_best_pattern(styled, clock):
    (conn, client, server, _), path, _ = styled
    cfg = deep_merge(RESEARCH, {"style": {"model_path": str(path), "min_pattern_alphas": 5},
                                "lanes": {"style": True, "research_share": 0.0, "style_patterns_per_field": 2,
                                          "style_min_predicted": 0.0, "expand_per_hypothesis": 0},
                                "scope": {"skip_fields_i_used": True}})
    engine = Engine(conn, client, config=cfg, ideas=[], clock=clock, sleep=clock.sleep, rng=random.Random(1),
                    echo=lambda _m: None, llm=FakeLLM())
    engine.setup()
    assert engine.style is not None and engine.lanes.fill() > 0
    rows = [dict(r) for r in conn.execute("SELECT * FROM agent_candidates WHERE lane = 'style'")]
    assert rows and all(r["predicted"] is not None and r["pattern"] for r in rows)
    assert "mine_used" not in {r["field_id"] for r in rows}                                         # not in my submitted book
    assert "gvkey_code" not in {r["field_id"] for r in rows}                                        # never non-signals
    best = max(rows, key=lambda r: r["predicted"])
    assert best["pattern"] == "rank(ts_zscore(ts_backfill({x}, 120), 63))"
    assert json.loads(best["settings_json"])["neutralization"] == "MARKET"                          # my settings for it
    per_field = {}
    for r in rows:
        per_field.setdefault(r["field_id"], set()).add(style.family(r["pattern"]))
    assert all(len(f) <= 2 for f in per_field.values())


def test_research_reserve_shrinks_with_the_day(styled, clock):
    (conn, client, *_), path, _ = styled
    cfg = deep_merge(RESEARCH, {"style": {"model_path": str(path)}, "lanes": {"research_share": 0.4},
                                "quota": {"simulations_per_day": 1000}})
    from datetime import datetime, timezone
    times = iter([datetime(2026, 11, 17, 5, 0, tzinfo=timezone.utc), datetime(2026, 11, 17, 23, 0, tzinfo=timezone.utc)])
    engine = Engine(conn, client, config=cfg, ideas=[], clock=clock, sleep=clock.sleep, echo=lambda _m: None, llm=FakeLLM())
    engine.setup()
    engine.now = lambda: next(times)
    morning = engine.lanes.research_reserve()            # 00:00 local: whole day left
    evening = engine.lanes.research_reserve()            # 18:00 local
    assert morning == 400 and evening == 100


def test_style_finalist_one_per_field_through_the_guard(styled, clock):
    (conn, client, server, _), path, _ = styled
    cfg = deep_merge(RESEARCH, {"style": {"model_path": str(path)},
                                "lanes": {"style": True, "research_share": 0.0, "style_min_predicted": 0.0,
                                          "style_patterns_per_field": 3, "style_batch": 200, "style_fields_per_fill": 60,
                                          "style_per_dataset_per_fill": 200},
                                "guard": {"enabled": True, "neighbours": 0, "min_test_sharpe": 0.5, "min_test_train_ratio": 0.4,
                                          "min_deflated_sharpe_prob": 0.5, "min_supporting_variants": 2,
                                          "min_expected_retention": -1, "max_operators": 10},
                                "research": {"max_llm_calls_per_day": 0, "offline_fallback": False}})

    def stats(expr, settings):
        if "good1" in expr:
            return {"sharpe": 2.0, "fitness": 1.3, "train": 2.0, "test": 1.7}
        return stats_fn(expr, settings)

    server.stats_fn = stats
    engine = Engine(conn, client, config=cfg, ideas=[], clock=clock, sleep=clock.sleep, rng=random.Random(2),
                    echo=lambda _m: None, llm=FakeLLM())
    engine.run(max_sims=200, stop_when_idle=True)
    good = [dict(r) for r in conn.execute("SELECT * FROM agent_candidates WHERE field_id = 'good1' AND lane = 'style'")]
    assert len(good) >= 2
    finals = [r for r in good if r["verdict"] not in ("sibling", "weak", "signal", "promising")]
    assert len(finals) == 1 and finals[0]["verdict"] in ("ready", "checking", "correlated", "check_failed", "unverified")
    assert json.loads(finals[0]["guard_json"])["supporting"] >= 2


def test_bm25_and_retrieval(research_world, tmp_path):  # noqa: F811
    index = BM25(["short interest predicts lower returns", "analyst revisions drift for weeks", "the weather is nice"])
    assert index.search("revisions of analyst estimates", 2)[0][1] == 1
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "ideas.md").write_text("# Notes\n\nShort interest works best with a 21 day decay in USA.\n\n"
                                                  "Options skew is noisy in Asia, avoid it for now.\n", encoding="utf-8")
    r = Retriever(research_world[0], tmp_path)
    hits = r.notes("short interest float decay")
    assert len(hits) == 1 and "21 day decay" in hits[0]
    assert Retriever(research_world[0], tmp_path / "nothing").notes("x") == []


def test_env_keys_are_written_safely(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("BRAIN_EMAIL=me@example.com\n# comment\nGROQ_API_KEY=old-value-123456\n", encoding="utf-8")
    write_env_key("GROQ_API_KEY", "gsk_new_value_1234567890", env)
    write_env_key("GEMINI_API_KEY", "AIzaSy-abcdefghijk", env)
    text = env.read_text(encoding="utf-8")
    assert "BRAIN_EMAIL=me@example.com" in text and "# comment" in text
    assert "GROQ_API_KEY=gsk_new_value_1234567890" in text and "old-value" not in text and text.count("GROQ_API_KEY") == 1
    for bad_name, bad_value in (("BRAIN_PASSWORD", "x" * 10), ("lower", "x" * 10), ("OK_KEY", "has space inside"),
                                ("OK_KEY", "short"), ("OK_KEY", "a\nB=c" * 3)):
        with pytest.raises(ValueError):
            write_env_key(bad_name, bad_value, env)
    write_env_key("GROQ_API_KEY", None, env)
    assert "GROQ_API_KEY" not in env.read_text(encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    chain = build_chain({"providers": [{"name": "gemini"}]}, env_file=env)
    assert chain.providers[0].available()                                   # a key saved now counts at once
    assert key_hint("AIzaSy-abcdefghijk") == "…hijk" and key_hint(None) is None


def test_dashboard_provider_save_validates(tmp_path):
    from dataclasses import replace

    from conftest import test_settings
    from vault.dashboard.server import Api

    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "agent.yaml").write_text("research: {}\n", encoding="utf-8")
    db.connect(tmp_path / "data" / "brain.db").close()
    api = Api(replace(test_settings(), root=tmp_path))
    view = api.providers_view()
    assert [p["name"] for p in view["providers"]][:2] == ["claude", "gemini"] and view["providers"][1]["key"] is None
    ok = api.save_providers([{"name": "groq", "enabled": True, "models": {"plan": "llama-3.3-70b-versatile"}, "max_calls_per_day": 50},
                             {"name": "mine", "base_url": "https://llm.example.com/v1", "key_env": "MINE_KEY", "share_track_record": True},
                             {"name": "claude", "type": "claude_cli", "models": {"plan": "opus"}}])
    assert ok["ok"]
    saved = api.providers_view()["providers"]
    assert [p["name"] for p in saved] == ["groq", "mine", "claude"] and saved[0]["max_calls_per_day"] == 50
    assert saved[2]["models"] == {"plan": "opus"} and saved[1]["share_track_record"] is True
    for bad in ([{"name": "x y"}], [{"name": "mine", "base_url": "http://evil.example.com/v1"}],
                [{"name": "groq", "models": {"plan": "bad model; rm"}}], [], [{"name": "a1"}, {"name": "a1"}]):
        with pytest.raises(ValueError):
            api.save_providers(bad)
    api.save_key("GROQ_API_KEY", "gsk_live_key_abcdef123456")
    groq = api.providers_view()["providers"][0]
    assert groq["key"] == "…3456" and groq["key_in_file"]
    assert "gsk_live_key_abcdef123456" not in json.dumps(api.providers_view())
    assert api.save_providers(None)["ok"] and api.providers_view()["providers"][0]["name"] == "claude"


def test_feedback_moves_lesson_confidence(research_world, clock):  # noqa: F811
    conn = research_world[0]
    with db.Transaction(conn):
        sid = conn.execute("INSERT INTO research_sessions(region, delay, universe, dataset_id, status, created_at, updated_at) "
                           "VALUES ('USA', 1, 'TOP3000', 'ds1', 'done', ?, ?)", (NOW, NOW)).lastrowid
        hyp = conn.execute("INSERT INTO hypotheses(session_id, title, created_at) VALUES (?, 't', ?)", (sid, NOW)).lastrowid
        conn.execute("INSERT INTO lessons(created_at, session_id, text, confidence) VALUES (?, ?, 'L', 0.5)", (NOW, sid))
        conn.execute("INSERT INTO agent_candidates(sig, stage, status, verdict, alpha_id, expression, settings_json, region, delay, "
                     "universe, created_at, hyp_id, lane) VALUES ('s1', 'hypothesis', 'done', 'ready', 'SUB1', 'rank(good1)', '{}', "
                     "'USA', 1, 'TOP3000', ?, ?, 'research')", (NOW, hyp))
        conn.execute("INSERT INTO alphas(alpha_id, type, status, date_submitted, os_is_sharpe_ratio, first_seen_at, last_synced_at) "
                     "VALUES ('SUB1', 'REGULAR', 'ACTIVE', ?, 0.8, ?, ?)", (NOW, NOW, NOW))
    engine = Engine(conn, research_world[1], config=RESEARCH, ideas=[], clock=clock, sleep=clock.sleep, echo=lambda _m: None,
                    llm=FakeLLM())
    assert engine.apply_feedback() == 1 and engine.apply_feedback() == 0          # applied once
    assert tuple(conn.execute("SELECT support, contra, ROUND(confidence, 2) FROM lessons").fetchone()) == (1, 0, 0.67)


def test_confirmed_hypothesis_is_retested_on_sibling_fields(research_world, clock):  # noqa: F811
    conn = research_world[0]
    cfg = deep_merge(RESEARCH, {"lanes": {"style": False, "expand_per_hypothesis": 3}, "style": {"model_path": "none.json"}})
    engine = Engine(conn, research_world[1], config=cfg, ideas=[], clock=clock, sleep=clock.sleep, rng=random.Random(3),
                    echo=lambda _m: None, llm=FakeLLM())
    engine.run(max_sims=300, stop_when_idle=True)
    rows = [dict(r) for r in conn.execute("SELECT * FROM agent_candidates WHERE lane = 'expand'")]
    assert 0 < len(rows) <= 6                                                   # at most 3 per confirmed hypothesis
    assert all(r["hyp_id"] and r["parent_id"] and r["status"] in ("done", "failed") for r in rows)
    assert all(r["field_id"] not in ("gvkey_code", "mine_used") for r in rows)  # non-signals and my book stay out
    assert any("sibling fields" in r[0] for r in conn.execute("SELECT message FROM agent_events"))


def test_one_press_puts_the_claude_cli_first_and_keeps_the_other_providers(tmp_path, monkeypatch):
    from dataclasses import replace

    from conftest import test_settings
    from vault.agent.settings import load_agent_config
    from vault.dashboard import server
    from vault.dashboard.server import Api

    monkeypatch.setattr(server, "find_cli", lambda path="": None)          # no Claude program of this machine is looked for
    (tmp_path / "config").mkdir()
    # the public edition's list: free providers, the Claude Code CLI left out but allowed
    (tmp_path / "config" / "agent.yaml").write_text(
        "research:\n  providers:\n    - {name: gemini}\n    - {name: groq, max_calls_per_day: 50}\n", encoding="utf-8")
    db.connect(tmp_path / "data" / "brain.db").close()
    api = Api(replace(test_settings(), root=tmp_path))
    conn = db.connect(tmp_path / "data" / "brain.db")
    assert api.claude_offer(load_agent_config(conn, tmp_path)) == {"cli_found": False}
    done = api.add_claude()
    assert done["ok"] and "first provider" in done["message"] and "not found on this computer yet" in done["message"]
    saved = api.providers_view()["providers"]
    assert [p["name"] for p in saved] == ["claude", "gemini", "groq"] and saved[0]["type"] == "claude_cli"
    assert saved[0]["share_track_record"] is True and saved[2]["max_calls_per_day"] == 50
    assert api.claude_offer(load_agent_config(conn, tmp_path)) is None     # it is listed now: nothing more to offer
    assert "already" in api.add_claude()["message"]
    # switched off in the config file: neither offered nor added
    (tmp_path / "config" / "agent.yaml").write_text("research:\n  claude_cli: false\n  providers:\n    - {name: gemini}\n", encoding="utf-8")
    assert api.save_providers(None)["ok"]
    assert api.claude_offer(load_agent_config(conn, tmp_path)) is None and not api.add_claude()["ok"]
