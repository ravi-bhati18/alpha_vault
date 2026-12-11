"""Every installation researches in its own order; one simulation per field at a time; free AI keys used well;
the SuperAlpha lab starts from the Learn pages' own combos; the regions I research are downloaded first."""

import random
import re
from pathlib import Path

import pytest
import yaml

from test_agent import world  # noqa: F401  (fixture)
from test_lanes import styled  # noqa: F401  (fixture)
from test_llm import GOOD, SCHEMA, Http, Resp, _answer
from test_research import RESEARCH, FakeLLM, research_world  # noqa: F401  (fixture)
from vault.agent import style
from vault.agent import superalpha as sa
from vault.agent.engine import Engine
from vault.agent.llm import (LLMChain, LLMQuota, LLMTooLong, OpenAICompat, build_chain, default_providers, retry_hint,
                             span_seconds)
from vault.agent.settings import deep_merge
from vault.agent.variety import LENSES, STATE_KEY
from vault.jobs import catalog
from vault.storage import db

ROOT = Path(__file__).resolve().parents[1]


def engine_of(world_, clock, extra=None, seed=1):
    conn, client, *_ = world_
    return Engine(conn, client, config=deep_merge(RESEARCH, extra or {}), ideas=[], clock=clock, sleep=clock.sleep,
                  rng=random.Random(seed), echo=lambda _m: None, llm=FakeLLM())


# -- variety ---------------------------------------------------------------------------------------

def test_variety_is_off_unless_asked_for_and_then_writes_nothing(research_world, clock):  # noqa: F811
    engine = engine_of(research_world, clock)
    v = engine.variety
    assert not v.on and v.taste("category", "model") == 1.0 and v.place("field", "f1") == 0.0 and v.lenses("ds1") == []
    assert engine.get_state(STATE_KEY) is None                       # no random number is drawn for nothing


def test_two_installations_get_different_tastes_and_one_keeps_its_own(research_world, clock):  # noqa: F811
    conn = research_world[0]
    on = {"variety": {"enabled": True, "strength": 0.6, "rotate_days": 0}}
    first = engine_of(research_world, clock, on)
    names = [f"dataset{i}" for i in range(40)]
    mine = [first.variety.taste("dataset", n) for n in names]
    seed = first.get_state(STATE_KEY)
    assert seed and len(seed) == 32
    assert all(1 / 1.6 - 1e-9 <= t <= 1.6 + 1e-9 for t in mine) and max(mine) / min(mine) > 1.5
    again = engine_of(research_world, clock, on, seed=99)            # the same database: the same installation
    assert [again.variety.taste("dataset", n) for n in names] == mine
    conn.execute("DELETE FROM agent_state WHERE key = ?", (STATE_KEY,))
    other = engine_of(research_world, clock, on)                     # another installation draws its own number
    theirs = [other.variety.taste("dataset", n) for n in names]
    assert other.get_state(STATE_KEY) != seed and theirs != mine
    order = lambda tastes: sorted(names, key=lambda n: -tastes[names.index(n)])[:8]  # noqa: E731
    assert order(mine) != order(theirs)                              # so their research starts somewhere else
    angles = first.variety.lenses("ds1", "USA", "2026-12-09")
    assert len(angles) == 2 and set(angles) <= set(LENSES) and angles == first.variety.lenses("ds1", "USA", "2026-12-09")


def test_tastes_drift_with_time(research_world, clock):  # noqa: F811
    engine = engine_of(research_world, clock, {"variety": {"enabled": True, "rotate_days": 30}})
    v = engine.variety
    now = engine.now
    before = [v.taste("category", c) for c in sa.CATEGORIES]
    from datetime import timedelta
    engine.now = lambda: now() + timedelta(days=45)
    assert [v.taste("category", c) for c in sa.CATEGORIES] != before
    assert v.place("field", "f1") == v.place("field", "f1")          # a place in line does not move


# -- the style lane, one step at a time --------------------------------------------------------------

def progressive(styled_, clock, lanes=None):
    (conn, client, *_), path, _ = styled_
    cfg = {"style": {"model_path": str(path), "min_pattern_alphas": 5},
           "lanes": {"style": True, "research_share": 0.0, "style_plan": "progressive", "style_min_predicted": 0.0,
                     "expand_per_hypothesis": 0, "nugget": False, **(lanes or {})},
           "scope": {"skip_fields_i_used": True}}
    engine = engine_of((conn, client), clock, cfg)
    engine.setup()
    return engine, conn


def per_field(conn):
    return dict(conn.execute("SELECT field_id, COUNT(*) FROM agent_candidates WHERE lane = 'style' GROUP BY 1").fetchall())


def test_a_new_field_gets_one_pattern_and_earns_the_next_with_its_result(styled, clock):  # noqa: F811
    engine, conn = progressive(styled, clock, {"style_max_per_field": 2})
    assert engine.lanes.fill() > 0
    first = per_field(conn)
    assert first and set(first.values()) == {1}                      # one simulation per field, however many patterns fit
    clock.sleep(30)
    engine.lanes.fill()
    assert all(n == 1 for field, n in per_field(conn).items() if field in first)      # its result is still out: nothing more
    lucky, *dull = sorted(first)
    with db.Transaction(conn):
        conn.execute("UPDATE agent_candidates SET status = 'done', score = 0.05, sharpe = 0.1 WHERE lane = 'style'")
        conn.execute("UPDATE agent_candidates SET score = 0.9, sharpe = 1.4 WHERE lane = 'style' AND field_id = ?", (lucky,))
    clock.sleep(30)
    engine.lanes.fill()
    now = per_field(conn)
    assert now[lucky] == 2                                           # a signal: one more pattern ...
    families = {style.family(r[0]) for r in conn.execute("SELECT pattern FROM agent_candidates WHERE lane = 'style' AND field_id = ?", (lucky,))}
    assert len(families) == 2                                        # ... of another family
    assert all(now[f] == 1 for f in dull)                            # no signal: the field is left alone
    with db.Transaction(conn):
        conn.execute("UPDATE agent_candidates SET status = 'done', score = 0.9, sharpe = 1.4 WHERE lane = 'style' AND field_id = ?", (lucky,))
    clock.sleep(30)
    engine.lanes.fill()
    assert per_field(conn)[lucky] == 2                               # style_max_per_field


def test_the_plan_is_the_old_one_unless_asked_for(styled, clock):  # noqa: F811
    (conn, client, *_), path, _ = styled
    engine = engine_of((conn, client), clock, {"style": {"model_path": str(path), "min_pattern_alphas": 5},
                                               "lanes": {"style": True, "research_share": 0.0, "style_patterns_per_field": 2,
                                                         "style_min_predicted": 0.0, "expand_per_hypothesis": 0, "nugget": False}})
    engine.setup()
    assert engine.lanes.fill() > 0
    assert max(per_field(conn).values()) == 2                        # every pattern family on the best fields at once


# -- free AI keys ------------------------------------------------------------------------------------

def test_what_a_service_says_about_waiting_is_understood():
    assert span_seconds("7.66s") == pytest.approx(7.66) and span_seconds("2m59.5s") == pytest.approx(179.5)
    assert span_seconds("350ms") == pytest.approx(0.35) and span_seconds("12") == 12.0 and span_seconds("1h2m") == 3720.0
    assert span_seconds("soon") is None and span_seconds("") is None and span_seconds(None) is None
    assert retry_hint({"Retry-After": "3"}, "") == 3.0
    assert retry_hint({"x-ratelimit-reset-requests": "2s", "x-ratelimit-reset-tokens": "41.5s"}, "") == pytest.approx(41.5)
    assert retry_hint({}, "Rate limit reached. Please try again in 7.2s.") == pytest.approx(7.2)
    assert retry_hint({}, "Quota exceeded. Please retry in 31.5s") == pytest.approx(31.5)
    assert retry_hint({}, "something else") is None


def provider(name, replies, **more):
    return OpenAICompat(name, f"https://{name}.test/v1", "KEY", models={"default": "m1"}, session=Http(["m1"], replies),
                        env={"KEY": "k-123"}.get, **more)


def test_a_rate_limit_is_a_short_rest_on_a_free_key_and_a_day_limit_a_long_one(clock):
    limited = Resp(429, {"error": {"message": "Rate limit reached for model m1. Please try again in 9s."}})
    daily = Resp(429, {"error": {"message": "You exceeded your quota of requests per day."}})
    plain = Resp(429, {"error": {"message": "Too many requests"}})
    for reply, free, low, high in ((limited, True, 8, 10), (daily, True, 3500, 3700), (plain, True, 55, 65), (plain, False, 890, 910)):
        chain = LLMChain([provider("a", [reply]), provider("b", [_answer(GOOD)])], clock, quota_base=60.0 if free else 900.0)
        assert chain.ask_json("s", "u", SCHEMA).provider == "b"                 # the next provider answers at once
        rest = chain.snapshot()[0]
        assert rest["state"] == "out of quota" and low <= rest["cooldown_seconds"] <= high


def test_a_prompt_too_long_for_one_provider_goes_to_the_next_without_a_rest(clock):
    small = provider("small", [], max_prompt_chars=100)
    big = provider("big", [_answer(GOOD), _answer(GOOD)])
    chain = LLMChain([small, big], clock)
    assert chain.ask_json("s" * 80, "u" * 80, SCHEMA).provider == "big"
    assert chain.snapshot()[0]["cooldown_seconds"] == 0 and small._session.posts == []      # not even asked
    # A service that answers "too large" itself: the size is remembered, and it is not a strike against it.
    refused = Resp(413, {"error": {"message": "Request too large for model m1 on tokens per minute: Limit 6000, Requested 9000"}})
    learner = provider("learner", [refused, _answer(GOOD)])
    chain = LLMChain([learner, big], clock)
    assert chain.ask_json("s" * 500, "u" * 500, SCHEMA).provider == "big"
    assert 0 < learner.max_prompt_chars < 1000 and chain.snapshot()[0]["cooldown_seconds"] == 0
    assert chain.ask_json("s", "short", SCHEMA).provider == "learner"                       # a short prompt still goes there
    with pytest.raises(LLMTooLong):
        raise learner._fail(refused)
    assert isinstance(learner._fail(Resp(429, {"error": {"message": "slow down"}})), LLMQuota)


def test_calls_close_together_go_to_different_providers(clock):
    a, b = provider("a", [_answer(GOOD)] * 3, min_gap_seconds=10), provider("b", [_answer(GOOD)] * 3, min_gap_seconds=10)
    chain = LLMChain([a, b], clock)
    assert [chain.ask_json("s", "u", SCHEMA).provider for _ in range(2)] == ["a", "b"]
    clock.sleep(11)
    assert chain.ask_json("s", "u", SCHEMA).provider == "a"                     # rested: the first in the list again


def test_the_claude_cli_is_left_out_where_it_is_switched_off(tmp_path):
    env = tmp_path / ".env"
    env.write_text("GEMINI_API_KEY=k-123456789\n", encoding="utf-8")
    listed = [{"name": "claude", "type": "claude_cli"}, {"name": "gemini"}]
    assert [p.kind for p in build_chain({"providers": listed}, env_file=env).providers] == ["claude_cli", "openai_compat"]
    off = build_chain({"providers": listed, "claude_cli": False, "free_pacing": True, "temperature": 0.7}, env_file=env)
    assert [p.name for p in off.providers] == ["gemini"] and off.quota_base == 60.0
    assert off.providers[0].temperature == 0.7 and off.providers[0].min_gap == 4.0
    assert all(p.get("name") != "claude" for p in default_providers({"claude_cli": False}))  # nor in the built-in list
    groq = build_chain({"providers": [{"name": "groq"}]}, env_file=env).providers[0]
    assert groq.max_prompt_chars == 22000 and groq.temperature is None and groq.min_gap == 0.0


# -- SuperAlpha lab ------------------------------------------------------------------------------------

def test_the_lab_starts_from_five_combos_and_a_private_file_adds_its_own(tmp_path, monkeypatch):
    assert len(sa.BUILTIN_COMBOS) == 5 and all(sa.combo_problem(e) is None for e, _ in sa.BUILTIN_COMBOS)
    assert sa.extra_combos(tmp_path) == []                           # no file: nothing more
    monkeypatch.setattr(sa, "EXTRA_COMBOS_FILE", "knowledge/super_combos.yaml")
    (tmp_path / "knowledge").mkdir()
    (tmp_path / "knowledge" / "super_combos.yaml").write_text(
        yaml.safe_dump({"combos": [{"expression": "stats = generate_stats(alpha);\nts_ir(stats.returns, 500)", "rationale": "slower"},
                                   {"rationale": "no expression"}, "not a mapping"]}), encoding="utf-8")
    assert sa.extra_combos(tmp_path) == [("stats = generate_stats(alpha);\nts_ir(stats.returns, 500)", "slower")]
    (tmp_path / "knowledge" / "super_combos.yaml").write_text("combos: [", encoding="utf-8")
    assert sa.extra_combos(tmp_path) == []                           # an unreadable file is no file


def test_thresholds_near_the_listed_ones():
    rng = random.Random(4)
    floats = {sa.near(0.3, "prod_correlation < {v}", rng) for _ in range(60)}
    assert len(floats) > 10 and all(0.24 <= v <= 0.36 for v in floats)
    counts = {sa.near(600, "long_count > {v}", rng) for _ in range(60)}
    assert len(counts) > 2 and all(450 <= v <= 750 and v % 50 == 0 for v in counts)
    assert sa.near(6, "operator_count < {v}", rng) == 6 and sa.near(1, "dataset_count == {v}", rng) == 1
    assert sa.near(0.05, "truncation <= {v}", rng) == 0.05 and sa.near("pv", 'in(datacategories, "{v}")', rng) == "pv"


# -- downloads ---------------------------------------------------------------------------------------

def test_the_regions_i_research_are_downloaded_first():
    T = catalog.FieldTask
    tasks = [T("ASI", 1, "EQUITY", "d1", "MINVOL1M", ""), T("EUR", 1, "EQUITY", "d1", "TOP2500", ""),
             T("USA", 0, "EQUITY", "d1", "TOP3000", ""), T("USA", 1, "EQUITY", "d2", "TOP3000", ""),
             T("USA", 1, "EQUITY", "d1", "TOP3000", "")]
    by_name = sorted(tasks, key=catalog.task_order(None))
    assert by_name == sorted(tasks) and by_name[0].region == "ASI"
    mine = sorted(tasks, key=catalog.task_order({("USA", 1): 0, ("EUR", 1): 1}))
    assert [(t.region, t.delay, t.dataset_id) for t in mine] == [("USA", 1, "d1"), ("USA", 1, "d2"), ("EUR", 1, "d1"),
                                                                ("ASI", 1, "d1"), ("USA", 0, "d1")]
    order = catalog.task_order({("USA", 1): 0, ("EUR", 1): 1})
    gone = ["USA", 1, "EQUITY", "d1x", "TOP3000", ""]                # a full pass whose saved dataset no longer exists
    assert catalog.DatafieldsJob._resume(mine, {"task": gone}, True, order) == (1, 0)
    assert catalog.DatafieldsJob._resume(mine, {"task": mine[2].key(), "offset": 50}, True, order) == (2, 50)


def test_research_first_reads_my_alphas(research_world):  # noqa: F811
    conn = research_world[0]
    place = catalog.research_first(conn)
    assert ("USA", 1) in place and min(place.values()) == 0 and sorted(place.values()) == list(range(len(place)))


# -- the public edition's settings ---------------------------------------------------------------------

def test_every_rewrite_for_the_public_edition_still_matches():
    manifest = ROOT / "publish" / "manifest.yaml"
    if not manifest.exists():
        pytest.skip("the public edition has no publish folder")
    data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    text = {}
    for rule in data["rewrites"]:
        before = text.setdefault(rule["file"], (ROOT / rule["file"]).read_text(encoding="utf-8"))
        text[rule["file"]], hits = re.subn(rule["find"], rule.get("replace", ""), before)
        assert hits == rule["count"], rule["find"]
    public = yaml.safe_load(text["config/agent.yaml"])
    private = yaml.safe_load((ROOT / "config" / "agent.yaml").read_text(encoding="utf-8"))
    assert private["variety"]["enabled"] is False and private["lanes"]["style_plan"] == "all"       # mine stays as it is
    assert any(p.get("name") == "claude" for p in private["research"]["providers"])
    assert public["variety"]["enabled"] is True and public["lanes"]["style_plan"] == "progressive"
    assert public["research"]["free_pacing"] is True
    # not in the list a new installation starts with, but allowed: the Settings tab offers it ("Add Claude Code CLI")
    assert public["research"]["claude_cli"] is True
    assert all(p.get("type") != "claude_cli" and p.get("name") != "claude" for p in public["research"]["providers"])
    assert public["research"]["providers"] and public["llm"]["provider"] == "providers"
    assert public["diversity"]["max_sims_per_field"] <= 5 and public["lanes"]["style_max_per_field"] <= 5
    assert public["superalpha"]["selection_variety"] == "wide" and public["superalpha"]["history_min_uses"] == 1
    assert yaml.safe_load(text["config/settings.yaml"])["datafields"]["order"] == "targets"
    assert "knowledge/super_combos.yaml" not in data["include"] + data.get("community", [])          # my combos stay here
