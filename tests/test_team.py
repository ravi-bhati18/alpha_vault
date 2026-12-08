"""The AI team (scout, smith, coach, reader), retrieval and the free research tools. No network: a fake LLM."""

import json
import threading
import time

import pytest

from test_agent import NOW
from test_regions import PROFILE, asia, make, near_miss  # noqa: F401  (asia is a fixture)
from vault.agent import regions, tools
from vault.agent.llm import LLMQuota, LLMReply
from vault.agent.rag import match_query
from vault.agent.team import form_key
from vault.storage import db

FORM = "group_rank(ts_zscore(ts_backfill(mdl_a, 60), {}), country)"
FORMS = [("own", "ts_zscore({x}, 126)"), ("grouped", "group_rank(ts_zscore({x}, 252), {g})")]
ONLY = {"scout": {"enabled": False}, "smith": {"enabled": False}, "coach": {"enabled": False}, "reader": {"enabled": False},
        "rag": {"background": False, "follow": 0.0}}


class FakeLLM:
    name = "fake"

    def __init__(self, answer):
        self.answer, self.prompts = answer, []

    def ask_json(self, system, prompt, schema, role="plan"):
        self.prompts.append(prompt)
        out = self.answer(prompt)
        if isinstance(out, Exception):
            raise out
        return LLMReply(out, "fake-1", 5, 10, 10)


def team_engine(asia, clock, role=None, extra=None, answer=None):
    cfg = {"enabled": True, **ONLY, **({role: {"enabled": True, "min_fields": 2, "window_hours": 1e6}} if role else {})}
    for key, value in (extra or {}).items():
        cfg[key] = {**cfg.get(key, {}), **value} if isinstance(value, dict) else value
    engine = make(asia, clock, {"explorer": {"enabled": True}, "quota": {"free_unused_fields": False}, "team": cfg})
    engine.setup()
    engine.explorer.templates = lambda kind, free_only: list(FORMS)
    engine.team.llm = FakeLLM(answer or (lambda prompt: {}))
    return engine


def settle(team):
    """Start what is due, wait for the worker threads, apply the answers."""
    team.step()
    for task in list(team.tasks.values()):
        try:
            task["future"].result(timeout=10)
        except Exception:
            pass
    team.step()


def test_scout_rates_fields_and_the_explorer_follows(asia, clock):
    conn = asia[0]

    def answer(prompt):
        assert "T1: ts_zscore({x}, 126)" in prompt and "T2: group_rank(ts_zscore({x}, 252), {g})" in prompt
        assert "ebit | fundamental23" in prompt and "anl15_x" not in prompt and "mdl_thin" not in prompt      # not usable here
        return {"fields": [{"id": "ebit", "rating": 3, "form": "T2", "why": "operating profit"},
                           {"id": "assets", "rating": 0, "form": "none", "why": "size, not a signal alone"},
                           {"id": "sales", "rating": 2, "form": "none"}, {"id": "fnd_raw", "rating": 1},
                           {"id": "mdl_a", "rating": 9, "form": "T1"}, {"id": "not_listed", "rating": 3}, "junk"]}
    engine = team_engine(asia, clock, "scout", answer=answer)
    team = engine.team
    settle(team)
    notes = team.notes("ASI", 1)
    assert notes == {"ebit": (1.0, FORMS[1][1]), "assets": (0.0, None), "sales": (pytest.approx(2 / 3), None),
                     "fnd_raw": (pytest.approx(1 / 3), None), "mdl_a": (1.0, FORMS[0][1])}
    run = dict(conn.execute("SELECT * FROM ai_runs").fetchone())
    assert (run["role"], run["ok"], run["proposed"], run["accepted"], run["provider"]) == ("scout", 1, 5, 3, "fake")
    assert conn.execute("SELECT purpose FROM llm_calls").fetchall()[0][0] == "team:scout"
    assert engine.team.calls_today() == 1 and team.summary()["roles"]["scout"]["accepted"] == 3
    # the explorer: the scout's picks first with the form it chose; the non-signal waits
    assert engine.explorer.fill(4) == 4
    looks = {r["field_id"]: (r["pattern"], r["idea_id"]) for r in conn.execute("SELECT * FROM agent_candidates WHERE stage = 'explore'")}
    assert set(looks) == {"ebit", "sales", "fnd_raw", "mdl_a"}                    # assets (rating 0) is not among them
    assert looks["ebit"] == (FORMS[1][1], "explore:scout") and looks["mdl_a"] == (FORMS[0][1], "explore:scout")
    assert looks["sales"][1] in ("explore:own", "explore:grouped")
    assert engine.explorer.fill(4) == 1                                           # nothing else left: now the deep pass takes it
    # every field has a note now: the scout has nothing to ask
    assert team._scout_job() is None


def test_smith_forms_are_checked_tried_and_judged(asia, clock):
    conn = asia[0]
    new = "group_rank(ts_delta({x}, 21) / ts_std_dev({x}, 63), {g})"
    proposals = [{"name": "Change vs noise", "kind": "any", "expr": new, "why": "a change measured in its own volatility"},
                 {"expr": "ts_zscore({x}, 99)"},                      # a built-in form with another window
                 {"expr": "made_up_operator({x})"}, {"expr": "rank({x} / some_other_field)"}, {"expr": "rank(close)"},
                 {"expr": "rank({x}) + {y}"}, {"expr": "rank({x}"},
                 {"expr": "rank(ts_mean(ts_rank(ts_delta(ts_zscore(winsorize({x}), 20), 5), 20), 5))"}]
    engine = team_engine(asia, clock, "smith", {"smith": {"trial_share": 1.0, "trial_looks": 4}}, lambda prompt: {"templates": proposals})
    team = engine.team
    assert team.template_error(new, set()) is None
    assert team.template_error("rank({x} / some_other_field)", set()) == "uses another data field (some_other_field)"
    assert team.template_error("rank({x}) + {y}", set()).startswith("needs {x}") and team.template_error("rank({x}", set()) == "syntax"
    assert form_key("ts_zscore({x}, 99)") == form_key("ts_zscore({x}, 126)")
    settle(team)
    assert [tuple(r) for r in conn.execute("SELECT template, kind, name, status FROM ai_templates")] == [(new, "any", "change_vs_noise", "trial")]
    run = dict(conn.execute("SELECT * FROM ai_runs").fetchone())
    assert (run["proposed"], run["accepted"]) == (8, 1) and "refused" in run["note"]
    assert "Operators:" in team.llm.prompts[0] and "ts_zscore({x}, 126)" not in team.llm.prompts[0]     # no record yet
    # a share of the first looks (here: all) use the form on trial
    assert engine.explorer.fill(2) == 2
    assert {(r[0], r[1]) for r in conn.execute("SELECT pattern, idea_id FROM agent_candidates")} == {(new, "explore:trial:change_vs_noise")}
    # judged on what it found: four looks, two signals, no built-in record to beat yet -> kept
    conn.execute("UPDATE agent_candidates SET status = 'done', score = 0.2")
    conn.execute("UPDATE agent_candidates SET score = 0.9 WHERE cand_id IN (SELECT MIN(cand_id) FROM agent_candidates)")
    with db.Transaction(conn):
        assert team.judge_forms() == 0                                # two looks so far: not enough
        for n, score in enumerate((0.8, 0.1)):
            row = near_miss(conn, engine.targets[0], 50 + n, FORM.format(50 + n), None, stage="explore")
            conn.execute("UPDATE agent_candidates SET pattern = ?, score = ? WHERE cand_id = ?", (new, score, row["cand_id"]))
        assert team.judge_forms() == 1
    assert conn.execute("SELECT status FROM ai_templates").fetchone()[0] == "kept"
    assert any("is kept after 4 first looks (50% found a signal" in r[0] for r in conn.execute("SELECT message FROM agent_events"))
    # a kept form joins the rotation of its kind; a retired one is named to the smith and never offered again
    team._forms = None
    assert ("ai:change_vs_noise", new) in team.arrange(list(FORMS), type("F", (), {"kind": "other", "field_id": "sales"})(), engine.targets[0], False)
    conn.execute("UPDATE ai_templates SET status = 'retired'")
    team._forms = None
    assert team.arrange(list(FORMS), type("F", (), {"kind": "other", "field_id": "sales"})(), engine.targets[0], False)[0][0] in ("own", "grouped")
    prompt = team._smith_job()[1]
    assert "did not earn their place (do not repeat them):" in prompt and prompt.rstrip().endswith("- " + new)


def test_coach_proposes_single_changes_for_near_misses(asia, clock):
    conn = asia[0]
    parent = FORM.format(120)

    def answer(prompt):
        assert f"formula: {parent}" in prompt and "fails LOW_FITNESS: value 0.6, limit 1.0" in prompt
        assert "What cleared LOW_FITNESS before in my simulations:" in prompt
        cand_id = int(prompt.split("Alpha id ")[1].split(" ")[0])
        return {"alphas": [{"id": cand_id, "diagnosis": "fitness is held down by turnover", "variants": [
            {"expr": f"ts_mean({parent}, 5)", "label": "smoothed over 5 days"}, {"expr": parent, "decay": 8, "label": "decay 8"},
            {"expr": "group_rank(ts_zscore(ts_backfill(ebit, 60), 120), country)", "label": "another field"},
            {"expr": parent, "label": "nothing changed"}]}, {"id": 999999, "variants": [{"expr": "rank(close)"}]}]}
    engine = team_engine(asia, clock, "coach", {"coach": {"variants": 4}}, answer)
    team, target = engine.team, engine.targets[0]
    with db.Transaction(conn):
        row = near_miss(conn, target, 1, parent, None)
        conn.execute("UPDATE agent_candidates SET fails = 'LOW_FITNESS', fitness = 0.6 WHERE cand_id = ?", (row["cand_id"],))
        conn.execute("INSERT INTO alphas(alpha_id, type, status, first_seen_at, last_synced_at) VALUES ('NM1', 'REGULAR', 'UNSUBMITTED', ?, ?)", (NOW, NOW))
        conn.execute("INSERT INTO alpha_checks(alpha_id, phase, name, result, limit_value, value, raw_json) "
                     "VALUES ('NM1', 'IS', 'LOW_FITNESS', 'FAIL', 1.0, 0.6, '{}')")
        near_miss(conn, target, 2, FORM.format(121), None, sharpe=0.7)             # below the bar: not coached
        for n in range(3):                                                         # earlier fixes: the record the coach is shown
            old = near_miss(conn, target, 10 + n, FORM.format(130 + n), None)
            conn.execute("UPDATE agent_candidates SET fails = 'LOW_FITNESS', finished_at = '2000-01-01T00:00:00' WHERE cand_id = ?", (old["cand_id"],))
            fix = near_miss(conn, target, 20 + n, FORM.format(140 + n), None, stage="fix", parent=old["cand_id"], label="coach: decay 4 -> 8")
            conn.execute("UPDATE agent_candidates SET fails = '' WHERE cand_id = ?", (fix["cand_id"],))
    key = regions.recipe_key("decay 4 -> 8")
    assert team.cases("LOW_FITNESS") == [f"{key}: cleared it 3 of 3 times"] and team.cases("HIGH_TURNOVER") == []
    settle(team)
    queued = {r["idea_id"]: dict(r) for r in conn.execute("SELECT * FROM agent_candidates WHERE status = 'queued'")}
    assert set(queued) == {"coach: smoothed over 5 days", "coach: decay 8"}
    smooth, longer = queued["coach: smoothed over 5 days"], queued["coach: decay 8"]
    assert smooth["expression"] == f"ts_mean({parent}, 5)" and (smooth["stage"], smooth["parent_id"]) == ("fix", row["cand_id"])
    assert json.loads(longer["settings_json"])["decay"] == 8 and longer["expression"] == parent
    run = dict(conn.execute("SELECT * FROM ai_runs").fetchone())
    assert (run["role"], run["proposed"], run["accepted"]) == ("coach", 4, 2) and "another data field" in run["note"]
    assert team._coach_rows() == []                                   # asked once per alpha


def test_coach_without_an_llm_still_calms_turnover(asia, clock):
    conn = asia[0]
    engine = team_engine(asia, clock, "coach", answer=lambda prompt: LLMQuota("fake: out of quota", 600))
    with db.Transaction(conn):
        hot = near_miss(conn, engine.targets[0], 1, FORM.format(150), None)
        other = near_miss(conn, engine.targets[0], 2, FORM.format(151), None)
        conn.execute("UPDATE agent_candidates SET fails = 'HIGH_TURNOVER' WHERE cand_id = ?", (hot["cand_id"],))
    settle(engine.team)
    fixes = conn.execute("SELECT idea_id, parent_id FROM agent_candidates WHERE stage = 'fix' ORDER BY cand_id").fetchall()
    assert [tuple(f) for f in fixes] == [("coach: decay 4 -> 8", hot["cand_id"]), ("coach: smoothed with ts_mean 5", hot["cand_id"])]
    assert other["cand_id"] in engine.team._coached and engine.team.state["coach"] == "waiting for an LLM provider"
    assert tuple(conn.execute("SELECT ok, note FROM ai_runs").fetchone()) == (0, "no LLM available (fake: out of quota)")
    assert engine.team.next_at["coach"] > engine.clock() + 500           # it waits as long as the provider asked


def test_team_never_holds_the_loop_up(asia, clock):
    gate = threading.Event()

    def slow(prompt):
        gate.wait(10)
        return {"fields": []}
    engine = team_engine(asia, clock, "scout", answer=slow)
    began = time.perf_counter()
    assert engine.team.step() is True and engine.team.step() is True       # the call is out; the loop goes on
    assert time.perf_counter() - began < 1.0 and engine.team.state["scout"] == "asking"
    assert engine.explorer.fill(2) == 2                                    # and queues work meanwhile
    gate.set()
    settle(engine.team)
    assert engine.team.tasks == {} and engine.team.state["scout"].startswith("last: 0 of 0")
    # switched off (the default): nothing is asked, nothing changes for the explorer
    plain = make(asia, clock, {"explorer": {"enabled": True}})
    plain.setup()
    assert plain.team.step() is False and plain.team.summary() == {"enabled": False}
    assert plain.team.arrange(list(FORMS), None, plain.targets[0], False) == FORMS and plain.team.notes("ASI", 1) == {}


def test_similar_fields_decide_the_first_form(asia, clock):
    conn = asia[0]
    engine = team_engine(asia, clock, None, {"rag": {"follow": 1.0}})
    team, target = engine.team, engine.targets[0]
    assert team.rag.ready() and team.rag.fields == 7 and team.rag.summary()["error"] is None
    assert {f for f, _, _ in team.rag.search("fundamental23 profit")} == {"ebit", "assets", "sales", "fnd_raw"}
    assert match_query("anl4_eps_surprise: the EPS surprise of the company") == '"anl4" OR "eps" OR "surprise"'
    with db.Transaction(conn):
        looks = [("assets", FORMS[0][1], 0.9), ("sales", FORMS[0][1], 0.7), ("assets", FORMS[1][1], 0.1), ("fnd_raw", FORMS[1][1], -0.2),
                 ("mdl_a", FORMS[1][1], 2.0), ("mdl_a", FORMS[1][1], 2.0)]              # another data set: does not count for ebit
        for n, (field, pattern, score) in enumerate(looks):
            row = near_miss(conn, target, n, FORM.format(300 + n), None, stage="explore")
            conn.execute("UPDATE agent_candidates SET field_id = ?, pattern = ?, score = ? WHERE cand_id = ?", (field, pattern, score, row["cand_id"]))
    found = team.rag.recommend("ebit", "ebit value of fundamental23", "ASI", 1)
    assert [(form, round(size, 2), n) for form, size, n in found] == [(FORMS[0][1], 0.8, 2), (FORMS[1][1], 0.15, 2)]
    field = type("F", (), {"kind": "other", "field_id": "ebit"})()
    assert team.arrange(list(FORMS), field, target, False)[0] == ("similar", FORMS[0][1])      # the form that found the most
    # abstracts the reader stored are found by topic
    assert team.rag.add_papers([{"key": "p1", "source": "arxiv", "published": "2026-11-30", "title": "Analyst revisions and drift",
                                 "summary": "We study earnings revisions and post announcement drift."},
                                {"key": "p1", "summary": "again"}, {"key": "", "summary": "no key"}]) == 1
    assert [p["title"] for p in team.rag.papers("earnings drift")] == ["Analyst revisions and drift"] and team.rag.papers("zebra") == []


def test_reader_stores_abstracts_and_free_tools_parse_what_they_get(asia, clock, monkeypatch):
    feed = ('<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/1</id><published>2026-12-01T00:00:00Z</published>'
            '<title>Order   imbalance</title><summary> Imbalance predicts\n returns. </summary></entry><entry><id>x</id></entry></feed>')

    class Session:
        def __init__(self, status=200, text="", data=None):
            self.status, self.text_, self.data, self.calls = status, text, data, []

        def get(self, url, params=None, headers=None, timeout=None, stream=False):
            self.calls.append((url, params, headers))
            body = self.text_.encode() if self.data is None else json.dumps(self.data).encode()
            return type("R", (), {"status_code": self.status, "close": lambda s: None,
                                  "iter_content": lambda s, n: iter([body[i:i + n] for i in range(0, len(body), n)])})()
    session = Session(text=feed)
    papers = tools.arxiv("order imbalance returns", 5, session, wait=lambda s: None)
    assert papers == [{"key": "http://arxiv.org/abs/1", "source": "arxiv", "published": "2026-12-01", "title": "Order imbalance",
                       "summary": "Imbalance predicts returns."}]
    url, params, headers = session.calls[0]
    assert url == "https://export.arxiv.org/api/query" and params["search_query"] == "cat:q-fin.* AND all:order AND all:imbalance AND all:returns"
    assert headers == {"User-Agent": "alpha-vault-reader/1.0"}                     # nothing about me in a request
    with pytest.raises(tools.ToolError):
        tools.arxiv("x", 5, Session(text='<!DOCTYPE feed [<!ENTITY a "b">]><feed/>'), wait=lambda s: None)
    with pytest.raises(tools.ToolError):
        tools.arxiv("x", 5, Session(status=503), wait=lambda s: None)
    works = {"results": [{"id": "https://openalex.org/W1", "title": "Short interest", "publication_date": "2026-10-02",
                          "abstract_inverted_index": {"fees": [2], "Lending": [0], "predict": [1]}}, {"id": "W2"}]}
    assert tools.openalex("short interest", 5, Session(data=works)) == [
        {"key": "https://openalex.org/W1", "source": "openalex", "published": "2026-10-02", "title": "Short interest",
         "summary": "Lending predict fees"}]
    found, problems = tools.read("x", ["arxiv", "openalex", "unknown"], 5, Session(status=500))
    assert found == [] and len(problems) == 2
    # an answer in another shape, or one that never ends, is refused; what another source found is kept
    for odd in ([1, 2], "text", {"results": "many"}):
        with pytest.raises(tools.ToolError):
            tools.openalex("x", 5, Session(data=odd))
    with pytest.raises(tools.ToolError, match="too large"):
        tools.openalex("x", 5, Session(text="x" * (tools.MAX_BYTES + 1)))
    monkeypatch.setitem(tools.SOURCES, "arxiv", lambda topic, limit, session: papers)
    monkeypatch.setitem(tools.SOURCES, "openalex", lambda topic, limit, session: {}["no such key"])
    assert tools.read("x", ["arxiv", "openalex"], 5) == (papers, ["openalex: KeyError"])
    # the reader role: one topic at a time, stored for the smith
    monkeypatch.setattr(tools, "read", lambda topic, sources, limit: (papers, ["api.openalex.org: HTTP 500"]))
    engine = team_engine(asia, clock, None, {"reader": {"enabled": True, "topics": ["order imbalance", "short interest"]}})
    settle(engine.team)
    assert engine.team.rag.papers("imbalance returns")[0]["title"] == "Order imbalance"
    run = dict(asia[0].execute("SELECT * FROM ai_runs").fetchone())
    assert (run["role"], run["proposed"], run["accepted"]) == ("reader", 1, 1) and run["note"].startswith("order imbalance (api.openalex.org")
    assert engine.team.calls_today() == 0 and engine.team.next_at["reader"] > engine.clock() + 3600       # no LLM call; next topic in hours


def test_my_own_formulas_are_shown_only_to_a_provider_that_may_see_them(asia, clock):
    conn = asia[0]
    seen = []

    def answer(prompt):
        seen.append(prompt)
        return {"alphas": []}
    engine = team_engine(asia, clock, "coach", answer=answer)
    team, target = engine.team, engine.targets[0]
    team.llm.share_track_record = False                                    # a free third-party service
    with db.Transaction(conn):
        style = near_miss(conn, target, 1, FORM.format(201), None)                                   # my style
        port = near_miss(conn, target, 2, FORM.format(202), None, stage="port")                      # my submitted alpha
        fixed = near_miss(conn, target, 3, FORM.format(203), None, stage="flip", parent=port["cand_id"])   # made from it
        conn.execute("UPDATE agent_candidates SET fails = 'HIGH_TURNOVER' WHERE cand_id = ?", (style["cand_id"],))
    assert all(team.mine(r) for r in (style, port, fixed))
    assert team.step() is False and seen == []                             # nothing is sent anywhere
    assert "my own formulas stay here (2 built-in fixes queued)" in team.state["coach"]
    assert {r[0] for r in conn.execute("SELECT parent_id FROM agent_candidates WHERE stage = 'fix'")} == {style["cand_id"]}
    # with a formula the agent wrote itself: that one is sent, mine still are not
    with db.Transaction(conn):
        idea = near_miss(conn, target, 4, FORM.format(204), None, stage="explore")
        child = near_miss(conn, target, 5, FORM.format(205), None, stage="flip", parent=idea["cand_id"])
        mine = near_miss(conn, target, 6, FORM.format(206), None)
        conn.execute("UPDATE agent_candidates SET fails = 'LOW_FITNESS' WHERE cand_id = ?", (mine["cand_id"],))
    assert not team.mine(idea) and not team.mine(child)
    team.next_at["coach"] = 0
    settle(team)
    assert len(seen) == 1 and FORM.format(204) in seen[0] and FORM.format(205) in seen[0] and FORM.format(206) not in seen[0]
    assert conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE stage = 'fix' AND parent_id = ?", (mine["cand_id"],)).fetchone()[0] == 2
    assert "built-in fix(es) for alphas without an answer" in conn.execute("SELECT note FROM ai_runs WHERE ok = 1").fetchone()[0]
    # a provider marked "sees my alphas" gets them too
    team.llm.share_track_record = True
    with db.Transaction(conn):
        near_miss(conn, target, 7, FORM.format(207), None)
    team.next_at["coach"] = 0
    settle(team)
    assert FORM.format(207) in seen[-1]


def test_roles_start_from_different_providers_and_share_one_daily_budget(asia, clock):
    conn = asia[0]
    providers = [{"name": "gemini"}, {"name": "groq"}, {"name": "openrouter"}, {"name": "off", "preset": "groq", "enabled": False}]
    engine = make(asia, clock, {"explorer": {"enabled": True}, "research": {"providers": providers},
                                "team": {"enabled": True, **ONLY, "max_llm_calls_per_day": 2}})
    engine.setup()
    team = engine.team
    assert [team.chain(role).names()[0] for role in ("scout", "smith", "coach")] == ["groq", "openrouter", "gemini"]
    assert team.chain("scout").names() == ["groq", "openrouter", "gemini"]           # the same list, turned
    engine.cfg["team"]["spread_providers"] = False
    team.chains = {}
    assert [team.chain(role).names()[0] for role in ("scout", "smith", "coach")] == ["gemini"] * 3
    # the team's calls have their own daily number and do not use up the research lane's
    with db.Transaction(conn):
        for role in ("scout", "coach"):
            team._log(role, "groq", "m", 1, 1, 2.0, "x", ok=1)
            conn.execute("INSERT INTO llm_calls(ts, day, purpose, model, ok, duration_ms, provider) VALUES (?, ?, ?, 'm', 1, 5, 'groq')",
                         (engine.now_iso(), engine.today(), f"team:{role}"))
        team._log("reader", None, None, 3, 3, 1.0, "topic", ok=1)                    # reading is not an LLM call
    from vault.agent.research import Researcher
    assert team.calls_today() == 2 and Researcher.calls_today(type("R", (), {"conn": conn, "e": engine})()) == 0
    engine.cfg["team"]["scout"] = {"enabled": True, "min_fields": 2}
    assert team.step() is False and team.state["scout"] == "daily call budget of the team used"


def test_loop_numbers_show_that_nothing_waits(asia, clock):
    engine = team_engine(asia, clock, "scout", answer=lambda prompt: {"fields": []})
    for _ in range(3):
        engine._step("run", False)
    loop = engine.loop_stats
    assert loop["loops"] == 3 and 0 <= loop["ms"] < 2000 and loop["max_ms"] >= loop["ms"] * 0.5
    beat = json.loads(asia[0].execute("SELECT value FROM agent_state WHERE key = 'heartbeat'").fetchone()[0])
    assert beat["loop"]["loops"] == 3 and beat["team"]["enabled"] is True and "scout" in beat["team"]["roles"]
    assert beat["quality"]["enabled"] is not None and "flips" in beat


def test_dashboard_lists_free_platforms_and_what_a_provider_needs(tmp_path):
    from dataclasses import replace

    from conftest import test_settings
    from vault.dashboard.server import Api

    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "agent.yaml").write_text("research: {}\n", encoding="utf-8")
    db.connect(tmp_path / "data" / "brain.db").close()
    api = Api(replace(test_settings(), root=tmp_path))
    catalog = api.providers_view()["catalog"]
    assert catalog["checked"] == "2026-12-04" and len(catalog["providers"]) >= 12 and len(catalog["tools"]) >= 6
    by_name = {p["preset"]: p for p in catalog["providers"] if p["preset"]}
    assert by_name["gemini"]["listed"] and not by_name["gemini"]["ready"] and by_name["gemini"]["url"] == "https://aistudio.google.com/apikey"
    assert not by_name["cloudflare"]["listed"] and by_name["cloudflare"]["status"] == "free" and by_name["mistral"]["status"] == "none"
    offered = {p["name"]: p for p in api.providers_view()["presets"]}
    assert offered["cloudflare"]["needs"] == [{"env": "CLOUDFLARE_ACCOUNT_ID", "set": False}] and offered["cloudflare"]["free"]
    assert offered["alibaba"]["needs"] == [{"env": "DASHSCOPE_WORKSPACE_ID", "set": False}] and offered["mistral"]["free"] is False
    # added: it asks for the token and for the account id; with both it is ready
    assert api.save_providers([{"name": "cloudflare"}, {"name": "groq"}])["ok"]
    row = api.providers_view()["providers"][0]
    assert (row["key_env"], row["needs"], row["key"]) == ("CLOUDFLARE_API_TOKEN", [{"env": "CLOUDFLARE_ACCOUNT_ID", "set": False}], None)
    api.save_key("CLOUDFLARE_API_TOKEN", "cf_token_abcdef123456")
    api.save_key("CLOUDFLARE_ACCOUNT_ID", "0123456789abcdef0123456789abcdef")
    view = api.providers_view()
    assert view["providers"][0]["needs"] == [{"env": "CLOUDFLARE_ACCOUNT_ID", "set": True}]
    ready = {p["preset"]: (p["listed"], p["ready"]) for p in view["catalog"]["providers"] if p["preset"]}
    assert ready["cloudflare"] == (True, True) and ready["groq"] == (True, False) and ready["gemini"] == (False, False)
    assert "cf_token_abcdef123456" not in json.dumps(view)                        # a key is never sent to the page


def test_dashboard_shows_the_team_the_value_rule_and_the_flips(asia, clock, tmp_path):
    from dataclasses import replace

    from conftest import test_settings
    from vault.dashboard.server import Api

    conn = asia[0]
    engine = team_engine(asia, clock, "scout", answer=lambda prompt: {"fields": [
        {"id": "ebit", "rating": 3, "form": "T1"}, {"id": "assets", "rating": 0}, {"id": "sales", "rating": 1}]})
    settle(engine.team)
    target = engine.targets[0]
    with db.Transaction(conn):
        conn.execute("INSERT INTO ai_templates(template, kind, name, reason, by, status, created_at) VALUES (?, 'any', 'mine', 'why', 'smith', 'trial', ?)",
                     ("rank(ts_delta({x}, 21))", NOW))
        look = near_miss(conn, target, 1, FORM.format(401), None, stage="explore")
        conn.execute("UPDATE agent_candidates SET pattern = 'rank(ts_delta({x}, 21))', score = 0.9 WHERE cand_id = ?", (look["cand_id"],))
        bad = near_miss(conn, target, 2, FORM.format(402), None, sharpe=-1.8)
        thin = near_miss(conn, target, 3, FORM.format(403), None)
        conn.execute("UPDATE agent_candidates SET verdict = 'thin', margin = 0.0002, turnover = 0.6 WHERE cand_id = ?", (thin["cand_id"],))
        assert engine.flip(bad, -1.8) is True
        turned = near_miss(conn, target, 4, "-(x)", None, stage="flip", parent=bad["cand_id"], sharpe=1.8)
        conn.execute("UPDATE agent_candidates SET fails = '' WHERE cand_id = ?", (turned["cand_id"],))
        for n, (field, score) in enumerate([("ebit", 0.9), ("assets", 0.1)], start=5):     # first looks after the scout's notes
            seen = near_miss(conn, target, n, FORM.format(400 + n), None, stage="explore")
            conn.execute("UPDATE agent_candidates SET field_id = ?, score = ? WHERE cand_id = ?", (field, score, seen["cand_id"]))
        conn.execute("UPDATE ai_notes SET created_at = '2000-01-01T00:00:00+00:00'")
    engine._step("run", False)
    path = conn.execute("PRAGMA database_list").fetchone()[2]
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "agent.yaml").write_text("team: {enabled: true}\nexplorer: {enabled: true}\n", encoding="utf-8")
    base = test_settings()
    api = Api(replace(base, root=tmp_path, auth=replace(base.auth, session_file=str(tmp_path / "none.json"))))
    api.conn = lambda: db.connect(path)
    view = api.explore_view()
    assert view["team"]["enabled"] and view["team_setting"] and view["team"]["roles"]["scout"]["accepted"] == 1
    assert view["team_runs"][0]["role"] == "scout" and view["team_runs"][0]["provider"] == "fake"
    assert {r["rating"]: r["n"] for r in view["notes"]} == {3: 1, 1: 1, 0: 1}
    # the scout's ratings are checked against what the first looks found: its pick, a field it rated low, one it never saw
    assert {r["kind"]: (r["fields"], r["signals"]) for r in view["scout_record"]} == {"picked": (1, 1), "low": (1, 0), "unrated": (1, 1)}
    assert [(f["name"], f["status"], f["looks"], f["signals"]) for f in view["forms"]] == [("mine", "trial", 1, 1)]
    assert view["loop"]["loops"] == 1 and view["quality"]["enabled"] is True and view["flip_at"] == 1.0
    assert (view["flips"]["done"], view["flips"]["strong"], view["flips"]["passed"], view["flips"]["waiting"]) == (1, 1, 1, 1)
    assert view["thin"]["total"] == 1 and view["negatives_left"] == 0
    rows = api.candidates("thin", 50)["rows"]
    assert len(rows) == 1 and rows[0]["margin"] == 0.0002
    assert [r["stage"] for r in api.candidates("flips", 50)["rows"]] == ["flip"]
    # an agent started before this code: the page shows the setting, not zeros that look like results
    conn.execute("UPDATE agent_state SET value = ? WHERE key = 'heartbeat'", (json.dumps({"status": "running"}),))
    api._cache.clear()
    old = api.explore_view()
    assert old["team"] == {} and old["team_setting"] is True and old["loop"] == {}


def test_a_bug_in_an_extra_never_stops_the_agent(asia, clock):
    engine = team_engine(asia, clock, "scout", answer=lambda prompt: {"fields": []})

    def broken(*args, **kwargs):
        raise RuntimeError("a bug")
    engine.team._scout_job = broken                 # a role cannot start
    engine.flip_backlog = broken                    # an extra step fails outright
    engine.team._arrange = broken                   # the advice for a first look fails
    assert engine._step("run", False) in (True, False)
    assert engine.team.state["scout"] == "error (see logs/)" and sum(engine.extra_errors.values()) == 1
    looks = asia[0].execute("SELECT COUNT(*) FROM agent_candidates WHERE stage = 'explore'").fetchone()[0]
    assert looks > 0 and engine.team._arrange_failed      # first looks go on in the built-in order
    engine.heartbeat("running")
    beat = json.loads(asia[0].execute("SELECT value FROM agent_state WHERE key = 'heartbeat'").fetchone()[0])
    assert beat["loop"]["extra_errors"] == 1
    assert any("failed (1 time(s) in this run" in r[0] for r in asia[0].execute("SELECT message FROM agent_events"))
    # an answer that cannot be handled costs that answer only
    engine.team._scout_job = lambda: ("s", "p", {"type": "object"}, {})
    engine.team._scout_apply = broken
    engine.team.next_at["scout"] = 0
    settle(engine.team)
    assert asia[0].execute("SELECT note FROM ai_runs ORDER BY run_id DESC").fetchone()[0] == "answer not usable: RuntimeError"
    assert engine._step("run", False) in (True, False)


def more_data(conn):
    """Two news data sets (one the explorer prefers by far) and an option data set, with name families."""
    from vault.jobs.sync import _stamp

    data = {"news7": ("news", 5.0, [("nws7_buzz_1d", 0.95), ("nws7_buzz_5d", 0.9), ("nws7_tone_1d", 0.8)]),
            "news8": ("news", 0.1, [("nws8_heat", 0.7)]),
            "option4": ("option", 1.1, [("opt4_iv30", 0.9), ("opt4_iv60", 0.85), ("opt4_pc30", 0.8)])}
    key = ("instrument_type", "region", "delay", "universe")
    with db.Transaction(conn):
        for dataset_id, (category, multiplier, fields) in data.items():
            db.upsert(conn, "datasets", _stamp({"dataset_id": dataset_id, "instrument_type": "EQUITY", "region": "ASI", "delay": 1,
                                                "universe": "MINVOL1M", "field_count": len(fields), "category_id": category,
                                                "value_score": 3, "pyramid_multiplier": multiplier, "raw_json": "{}"}, NOW),
                      ("dataset_id", *key))
            for field_id, coverage in fields:
                db.upsert(conn, "datafields", _stamp({"field_id": field_id, "instrument_type": "EQUITY", "region": "ASI", "delay": 1,
                                                      "universe": "MINVOL1M", "dataset_id": dataset_id, "type": "MATRIX",
                                                      "coverage": coverage, "category_id": category,
                                                      "description": f"{field_id} value of {dataset_id}"}, NOW), ("field_id", *key))


def test_scout_asks_about_the_fields_the_explorer_reaches_next(asia, clock):
    conn = asia[0]
    more_data(conn)
    asked = []

    def answer(prompt):
        listed = [line.split(" | ")[0] for line in prompt.split("description):")[1].splitlines() if " | " in line]
        asked.append(listed)
        return {"fields": [{"id": f, "rating": 0 if f == "opt4_pc30" else 2} for f in listed]}
    engine = team_engine(asia, clock, "scout", {"scout": {"fields_per_dataset": 2}}, answer=answer)
    engine.cfg["explorer"]["paid_scope"] = "all"         # every category, not only the research focus
    team = engine.team
    settle(team)
    # every category in turn; of a data set at most two, one per name family (the member with the most coverage);
    # the data set the explorer prefers first, the other one of its category in the next round
    assert asked == [["assets", "ebit", "mdl_a", "nws7_buzz_1d", "nws7_tone_1d", "opt4_iv30", "opt4_pc30", "nws8_heat"]]
    clock.t += 300
    settle(team)
    # a family with a rated member waits for the explorer's look at it: no nws7_buzz_5d, no opt4_iv60
    assert asked[1] == ["sales", "fnd_raw"]
    clock.t += 300
    assert team._scout_job() is None
    with db.Transaction(conn):                           # the explorer looked at both: the next member of each family is asked about
        for field, dataset in (("nws7_buzz_1d", "news7"), ("opt4_iv30", "option4")):
            engine.explorer.ledger.note_queued("ASI", 1, [field], field, dataset)
    prompt = team._scout_job()[1]
    assert "nws7_buzz_5d | news7" in prompt and "opt4_iv60 | option4" in prompt and "opt4_pc30" not in prompt
    engine.cfg["explorer"]["paid_scope"] = "focus"       # counted looks only in the research focus: nothing else is asked about
    assert team._scout_job() is None


@pytest.mark.parametrize("follow, expected", [(0.0, "nws7_buzz_1d"), (1.0, "nws8_heat")])
def test_a_share_of_first_looks_goes_where_the_scout_pointed(asia, clock, follow, expected):
    conn = asia[0]
    more_data(conn)
    engine = team_engine(asia, clock, None, {"scout": {"follow": follow}})
    engine.cfg["explorer"]["paid_scope"] = "all"         # every category, not only the research focus
    with db.Transaction(conn):
        conn.execute("INSERT INTO ai_notes(region, delay, field_id, rating, form, reason, by, created_at) "
                     "VALUES ('ASI', 1, 'nws8_heat', 1.0, NULL, 'a clear signal', 'scout', ?)", (NOW,))
    engine.team._notes.clear()
    assert engine.explorer.fill(4) == 4                  # one look per category: fundamental, model, news, option
    looks = [r[0] for r in conn.execute("SELECT field_id FROM agent_candidates WHERE stage = 'explore'")]
    # without the share the news look goes to the data set the explorer prefers; with it, to the field the scout rated
    assert [f for f in looks if f.startswith("nws")] == [expected]
    assert len({f[:3] for f in looks}) == 4              # the category turn is kept either way


def test_a_call_that_never_answers_is_given_up_and_the_role_goes_on(asia, clock):
    gate = threading.Event()

    def stuck(prompt):
        gate.wait(20)
        return {"fields": []}
    engine = team_engine(asia, clock, "scout", {"call_timeout_seconds": 100}, answer=stuck)
    team = engine.team
    assert team.step() is True and team.state["scout"] == "asking"
    calls = [t for t in threading.enumerate() if t.name == "team-call"]
    assert calls and all(t.daemon for t in calls)                    # stopping the agent never waits for a model
    clock.t += 99
    assert team.step() is True                                       # still inside its time
    clock.t += 2
    assert team.step() is False and team.tasks == {} and team.state["scout"] == "no answer in time"
    run = dict(asia[0].execute("SELECT * FROM ai_runs").fetchone())
    assert (run["role"], run["ok"], run["note"]) == ("scout", 0, "no answer in time")
    assert team.next_at["scout"] == clock.t + 900 and team.calls_today() == 0
    gate.set()


def test_nothing_is_prepared_while_no_provider_can_answer(asia, clock):
    engine = team_engine(asia, clock, "scout")
    team = engine.team
    team.chain("scout").cool["fake"] = clock.t + 500                 # the only provider is cooling down
    built = []
    team._scout_job = lambda: built.append(1)
    assert team.step() is False and built == [] and team.state["scout"] == "waiting for an LLM provider"
    assert team.next_at["scout"] == clock.t + 500


def test_what_an_llm_writes_is_capped_and_checked_before_use(asia, clock):
    conn = asia[0]
    parent = FORM.format(150)
    seen = {}

    def answer(prompt):
        cand_id = int(prompt.split("Alpha id ")[1].split(" ")[0])
        return {"alphas": [{"id": cand_id, "variants": [
            {"expr": "rank(" * 200 + "mdl_a" + ")" * 200, "label": "endless"},
            {"expr": parent, "neutralization": "made_up", "label": "a setting nobody has"},
            {"expr": parent, "neutralization": seen["other"].lower(), "label": "another neutralization"}]}]}
    engine = team_engine(asia, clock, "coach", answer=answer)
    team, target = engine.team, engine.targets[0]
    seen["other"] = sorted(n for n in target.neutralizations if n != target.settings["neutralization"])[0]
    with db.Transaction(conn):
        near_miss(conn, target, 1, parent, None)
    settle(team)
    queued = [dict(r) for r in conn.execute("SELECT * FROM agent_candidates WHERE status = 'queued'")]
    assert [(q["idea_id"], json.loads(q["settings_json"])["neutralization"]) for q in queued] == [("coach: another neutralization", seen["other"])]
    note = conn.execute("SELECT note FROM ai_runs").fetchone()[0]
    assert "too long" in note and "nothing changed" in note          # the made-up setting changed nothing
    assert team.template_error("rank(" * 150 + "{x}" + ")" * 150, set()) == "too long"         # the smith: the same cap
    # a region without a list of neutralizations: an LLM cannot set one at all
    target.neutralizations = []
    team._coached.clear()
    with db.Transaction(conn):
        conn.execute("DELETE FROM agent_candidates WHERE status = 'queued'")
        assert team._coach_apply({"alphas": [{"id": 1, "variants": [{"expr": parent, "neutralization": "ANYTHING"}]}]},
                                 {"ids": [conn.execute("SELECT cand_id FROM agent_candidates WHERE sig = 'nm1'").fetchone()[0]]})[1] == 0


def test_a_label_that_names_a_field_stays_here_and_research_formulas_can_too(asia, clock):
    conn = asia[0]
    engine = team_engine(asia, clock, None)
    team, target = engine.team, engine.targets[0]
    with db.Transaction(conn):
        for n in range(3):
            old = near_miss(conn, target, 10 + n, FORM.format(130 + n), None)
            conn.execute("UPDATE agent_candidates SET fails = 'LOW_FITNESS' WHERE cand_id = ?", (old["cand_id"],))
            fix = near_miss(conn, target, 20 + n, FORM.format(140 + n), None, stage="fix", parent=old["cand_id"],
                            label="coach: smooth MDL_A over 5 days")
            conn.execute("UPDATE agent_candidates SET fails = '' WHERE cand_id = ?", (fix["cand_id"],))
        plan = near_miss(conn, target, 30, FORM.format(160), None, stage="hypothesis")
    assert team.cases("LOW_FITNESS") == []                            # it would have told every provider a field I use
    assert team.mine(plan) is False                                   # as the research lane itself treats it
    engine.cfg["team"]["coach"]["share_research"] = False
    assert team.mine(plan) is True                                    # my choice: only a provider that may see my alphas
