import json

import pytest

from vault import spc
from vault.agent.llm import FREE_PRESETS, PRESETS, LLMReply
from vault.storage import db

GOOD = [
    {"company_name": "Apple Inc.", "ticker": "AAPL", "isin": "US0378331005", "mic": "XNAS", "confidence_score": 0.82,
     "investment_horizon": 22, "return_prediction": 0.045},
    {"company_name": "Microsoft Corporation", "ticker": "MSFT", "isin": "US5949181045", "mic": "XNAS", "confidence_score": 0.76,
     "investment_horizon": 30, "return_prediction": 0.038},
    {"company_name": "Toyota Motor", "ticker": "7203", "isin": "JP3633400001", "mic": "XTKS", "confidence_score": -0.41,
     "investment_horizon": 25, "return_prediction": 0.018},
    {"company_name": "Diageo", "ticker": "DGE", "isin": "GB0002374006", "mic": "XLON", "confidence_score": -0.58,
     "investment_horizon": 15, "return_prediction": 0.032},
]


def test_isin_check_digit_and_regions():
    assert all(spc.isin_ok(r["isin"]) for r in GOOD)
    assert not spc.isin_ok("US0378331006") and not spc.isin_ok("US037833100") and not spc.isin_ok("us0378331005")
    assert [spc.region_of(r["isin"]) for r in GOOD] == ["Americas", "Americas", "APAC", "EMEA"]


def test_check_accepts_the_faq_format_and_names_what_breaks_it():
    report = spc.check(json.dumps(GOOD))
    assert report["valid"] and (report["positions"], report["long"], report["short"]) == (4, 2, 2)
    assert report["regions"] == {"Americas": 2, "APAC": 1, "EMEA": 1}

    fenced = spc.check("Here is the portfolio:\n```json\n" + json.dumps(GOOD) + "\n```")
    assert not fenced["valid"] and "not pure JSON" in fenced["problems"][0] and fenced["positions"] == 4

    bad = [dict(GOOD[0], isin="US0378331006"), dict(GOOD[1], confidence_score=1.4), dict(GOOD[2], return_prediction=-0.02),
           {k: v for k, v in GOOD[3].items() if k != "mic"}]
    problems = " | ".join(spc.check(json.dumps(bad))["problems"])
    assert "confidence_score must be a number from -1 to 1" in problems and "return_prediction must be positive" in problems
    assert "missing mic" in problems and "1 ISIN(s) are not structurally correct" in problems
    assert not spc.check("")["valid"] and not spc.check('{"a": 1}')["valid"]

    flat = [dict(GOOD[i % 4], isin=isin, confidence_score=0.5, investment_horizon=20)
            for i, isin in enumerate(["US0378331005", "US5949181045", "JP3633400001", "GB0002374006", "US67066G1040",
                                      "US88160R1014", "US4581401001", "US0231351067"])]
    warnings = " | ".join(spc.check(json.dumps(flat))["warnings"])
    assert "same weight" in warnings and "one horizon" in warnings


def test_stability_compares_two_runs():
    other = [GOOD[0], dict(GOOD[1], confidence_score=-0.3), dict(GOOD[2], isin="US67066G1040")]
    result = spc.stability(json.dumps(GOOD), json.dumps(other))
    assert (result["common"], result["union"], result["overlap"], result["same_side"]) == (2, 5, 0.4, 0.5)


def test_prompts_follow_the_faq_and_fit_the_limit():
    theses = spc.library()
    assert len(theses) >= 20 and len({t["id"] for t in theses}) == len(theses)
    assert {t["region"] for t in theses} == set(spc.REGIONS)
    assert {t["sector"] for t in theses if t["sector"]} == set(spc.SECTORS)        # every one of the 14 segments has a thesis
    for thesis in theses:
        text = spc.build_prompt(thesis)
        assert len(text) <= spc.FAQ_RULES["max_prompt_chars"] and 2 <= len(thesis["factors"]) <= 3
        assert "Search the web" in text and "no markdown" in text and "lowest temperature" in text
        assert all(key in text for key in spc.KEYS)


@pytest.fixture
def conn(tmp_path):
    connection = db.connect(tmp_path / "brain.db")
    yield connection
    connection.close()


def test_lab_flow_from_library_to_stable(conn):
    assert spc.add_from_library(conn, 6) == 6
    rows = conn.execute("SELECT prompt_id, region, sector, status FROM spc_prompts").fetchall()
    assert len({r["region"] for r in rows}) == 3 and len({r["sector"] for r in rows}) >= 5      # spread first, not in file order
    pid = rows[0]["prompt_id"]

    assert spc.record_output(conn, pid, "sorry, I cannot", "pasted", None)["status"] == "failed"
    assert spc.record_output(conn, pid, json.dumps(GOOD), "pasted", "gemini 2.5 pro")["status"] == "tested"
    assert spc.record_output(conn, pid, json.dumps(GOOD[:3]), "gemini", "gemini-2.5-flash")["status"] == "stable"
    shifted = [dict(r, isin=i) for r, i in zip(GOOD, ["US67066G1040", "US88160R1014", "US4581401001", "US0231351067"])]
    result = spc.record_output(conn, pid, json.dumps(shifted), "pasted", None)
    assert result["status"] == "unstable" and result["report"]["stability"]["overlap"] == 0.0
    assert conn.execute("SELECT runs, model FROM spc_prompts WHERE prompt_id = ?", (pid,)).fetchone()[:] == (4, "gemini-2.5-flash")

    view = spc.view(conn)
    checks = {c["name"]: c for c in view["coverage"]["checks"]}
    assert checks["Different instruments"]["value"] == 4 and not checks["Different instruments"]["ok"]
    assert checks["Prompts with a valid output"]["value"] == 1 and view["library_left"] == len(spc.library()) - 6
    assert "Americas" in view["coverage"]["segments"] and view["prompts"][0]["has_sample"]


def test_coverage_counts_instruments_segments_and_crowding():
    limits = {**spc.FAQ_RULES, "min_instruments": 5, "min_segments": 2, "max_prompts_per_instrument": 1}
    us = [r["isin"] for r in GOOD[:2]] + ["US67066G1040", "US88160R1014"]
    prompts = [{"sector": "Information Technology", "report": {"valid": True, "isins": us}},
               {"sector": "Financials", "report": {"valid": True, "isins": ["JP3633400001", "GB0002374006", "US0378331005"]}},
               {"sector": "Energy", "report": {"valid": False, "isins": ["US4581401001"]}}]          # invalid: not counted
    cover = spc.coverage(prompts, limits)
    checks = {c["name"]: (c["value"], c["ok"]) for c in cover["checks"]}
    assert checks == {"Prompts with a valid output": (2, True), "Different instruments": (6, True),
                      "Segments covered": (5, True), "Most prompts on one instrument": (2, False)}
    assert cover["segments"] == ["APAC", "Americas", "EMEA", "Financials", "Information Technology"] and cover["shared_instruments"] == 1


def test_gemini_run_uses_search_and_reports_errors():
    seen = {}

    class Reply:
        status_code = 200
        text = ""

        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": "[1]", "thought": True}, {"text": json.dumps(GOOD)}]}}]}

    def post(url, headers, json, timeout):      # noqa: A002
        seen.update(url=url, headers=headers, body=json)
        return Reply()

    assert spc.check(spc.run_gemini("PROMPT", "k", "gemini-x", post=post))["valid"]
    assert seen["url"].endswith("/models/gemini-x:generateContent") and seen["body"]["tools"] == [{"google_search": {}}]
    assert seen["body"]["generationConfig"] == {"temperature": 0} and seen["headers"] == {"x-goog-api-key": "k"}

    class Denied(Reply):
        status_code = 429

        def json(self):
            return {"error": {"message": "quota exceeded"}}

    with pytest.raises(RuntimeError, match="HTTP 429: quota exceeded"):
        spc.run_gemini("PROMPT", "k", "gemini-x", post=lambda *a, **k: Denied())


def test_ai_drafts_are_filtered():
    class Chain:
        def ask_json(self, system, prompt, schema, role):
            assert "Utilities" in prompt and "do not repeat" in prompt
            good = {"name": "Nordic utilities", "region": "EMEA", "sector": "Utilities", "universe": "utilities listed in Sweden.",
                    "factors": ["a", "b"], "long": "x.", "short": "y", "horizon": "h", "frequency": "Monthly"}
            return LLMReply({"theses": [good, {**good, "region": "Mars"}, {**good, "factors": ["only one"]}]}, "fake", 1)

    out = spc.draft_theses(Chain(), [{"name": "n", "region": "APAC", "sector": ""}], ["Utilities"])
    assert len(out) == 1 and out[0]["universe"] == "utilities listed in Sweden"
    assert len(spc.build_prompt(out[0])) < 10000


def test_free_presets_have_a_key_page():
    assert set(FREE_PRESETS) <= set(PRESETS) and {"sambanova", "cohere", "zai", "cloudflare", "alibaba"} <= set(FREE_PRESETS)
    assert all(PRESETS[n]["key_url"].startswith("https://") and PRESETS[n]["base_url"].startswith("http") for n in FREE_PRESETS)
    # the list of 2026-12-04: no free API there any more, or a card is asked for
    assert not {"mistral", "huggingface", "cerebras"} & set(FREE_PRESETS)


def test_free_catalog_is_complete_and_a_base_url_may_need_a_value_from_env():
    from vault.agent import free_tier
    from vault.agent.llm import OpenAICompat, build_chain, url_slots
    assert all(p["status"] in ("free", "card", "none") and p["title"] and p["free"] and p["verified"] in ("checked", "partly")
               and (p["url"].startswith("https://") or p["status"] == "none") for p in free_tier.PROVIDERS)
    assert all(p["preset"] in PRESETS for p in free_tier.PROVIDERS if p["preset"])
    assert all(t["url"].startswith("https://") and t["title"] and isinstance(t["wired"], bool) for t in free_tier.TOOLS)
    assert [t["title"] for t in free_tier.TOOLS if t["wired"]] == ["arXiv API", "OpenAlex"]
    # Cloudflare has the account in the address, Alibaba the workspace: both come from .env like a key
    base = PRESETS["cloudflare"]["base_url"]
    assert url_slots(base) == ["CLOUDFLARE_ACCOUNT_ID"] and url_slots(PRESETS["alibaba"]["base_url"]) == ["DASHSCOPE_WORKSPACE_ID"]
    env = {"CLOUDFLARE_API_TOKEN": "token-12345678"}
    provider = OpenAICompat("cloudflare", base, "CLOUDFLARE_API_TOKEN", env=env.get)
    assert not provider.available() and provider.missing() == ["CLOUDFLARE_ACCOUNT_ID"]
    assert provider.describe() == "not set up: put CLOUDFLARE_ACCOUNT_ID=... in .env"
    env["CLOUDFLARE_ACCOUNT_ID"] = "../other"                     # it goes into a URL: plain characters only
    assert not provider.available()
    env["CLOUDFLARE_ACCOUNT_ID"] = "abc123"
    assert provider.available() and provider.describe() == "https://api.cloudflare.com/client/v4/accounts/abc123/ai/v1"

    class Session:
        def __init__(self):
            self.urls = []

        def post(self, url, json=None, headers=None, timeout=None):
            self.urls.append((url, json["model"]))
            return type("R", (), {"status_code": 200, "text": "", "json": lambda s: {
                "choices": [{"message": {"content": '{"ok": true}'}}], "usage": {}}})()
    provider._session = Session()
    chain = build_chain({"providers": [{"name": "cloudflare"}]})
    provider.models = chain.providers[0].models                  # the preset's default model: this endpoint lists none
    reply = provider.ask_json("s", "p", {"type": "object", "properties": {"ok": {"type": "boolean"}}}, "plan")
    assert reply.data == {"ok": True}
    assert provider._session.urls == [("https://api.cloudflare.com/client/v4/accounts/abc123/ai/v1/chat/completions",
                                       "@cf/meta/llama-3.3-70b-instruct-fp8-fast")]


def test_dashboard_sync_buttons_and_spc_actions(tmp_path):
    from dataclasses import replace

    from conftest import test_settings
    from vault.dashboard.server import Api

    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "agent.yaml").write_text("research: {}\n", encoding="utf-8")
    db.connect(tmp_path / "data" / "brain.db").close()
    base = test_settings()
    api = Api(replace(base, root=tmp_path, auth=replace(base.auth, session_file=str(tmp_path / "no_session.json"))))

    sync = api.overview()["sync"]
    assert not sync["running"] and set(sync["kinds"]) == {"data", "alphas"} and sync["kinds"]["data"]["last"] is None
    assert "Log in first" in api.start_sync("data")["message"] and not api.start_sync("nope")["ok"]
    assert "Log in first" in api.start_sync("all")["message"]                             # the Sync button at the top
    conn = api.conn()
    conn.execute("INSERT INTO sync_state(job, status, cursor_json, updated_at) VALUES ('datafields', 'running', ?, ?)",
                 (json.dumps({"progress": {"done": 3, "total": 9, "requests_left": 40, "seconds_left": 80}}), spc.now_iso()))
    running = api.sync_view(conn)
    assert running["running"] and running["job"] == "datafields" and running["progress"]["total"] == 9
    assert "already running" in api.start_sync("alphas")["message"]
    conn.execute("UPDATE sync_state SET updated_at = '2026-01-01T00:00:00+00:00'")       # a run that died long ago
    assert not api.sync_view(conn)["running"]
    conn.close()

    assert api.spc_action({"action": "add"})["ok"] and len(api.spc_view()["prompts"]) == 6
    pid = api.spc_view()["prompts"][0]["prompt_id"]
    opened = api.spc_action({"action": "open", "prompt_id": pid})
    assert opened["prompt"]["text"].startswith("ROLE") and opened["report"] is None
    pasted = api.spc_action({"action": "paste", "prompt_id": pid, "output": json.dumps(GOOD), "model": "gemini 2.5 pro"})
    assert pasted["status"] == "tested" and "once more" in pasted["message"]
    assert not api.spc_action({"action": "save", "prompt_id": pid, "text": "x" * 10001})["ok"]
    assert api.spc_action({"action": "save", "prompt_id": pid, "text": "A new text"})["ok"]
    after = api.spc_view()["prompts"][0]
    assert after["status"] == "draft" and not after["has_sample"]                      # old outputs do not describe the new text
    api._gemini_key = lambda: None                                                      # never call a real service from a test
    from vault.agent.llm import LLMChain
    api._spc_chain = lambda conn: LLMChain([])
    assert "No LLM can run the test" in api.spc_action({"action": "test", "prompt_id": pid})["message"]
    api.spc_action({"action": "submitted", "prompt_id": pid, "on": True})
    assert api.spc_view()["prompts"][0]["submitted_at"]
    assert api.spc_action({"action": "remove", "prompt_id": pid})["ok"] and len(api.spc_view()["prompts"]) == 5


def test_a_test_run_goes_to_the_next_provider_when_gemini_does_not_answer(tmp_path, monkeypatch):
    """Gemini with Google Search first; when it fails (no quota, no key) the providers of the Settings tab take over,
    and the prompt's note says who answered and whether that model could search the web."""
    import time
    from pathlib import Path

    from vault.agent.llm import LLMChain, LLMQuota
    from vault.dashboard.server import Api

    db.connect(tmp_path / "brain.db").close()

    class Provider:
        kind = "openai_compat"

        def __init__(self, name, answer):
            self.name, self.answer, self.asked = name, answer, []

        def available(self):
            return True

        def ask_text(self, system, prompt, role, web):
            self.asked.append((system, prompt, web))
            if isinstance(self.answer, Exception):
                raise self.answer
            return LLMReply({"text": self.answer, "web": self.name == "claude"}, "model-" + self.name, 1)

    class S:
        db_path = tmp_path / "brain.db"
        root = Path(spc.__file__).parents[2]

    api = Api.__new__(Api)
    api.settings, api._gemini_model, api.spc_draft = S(), "gemini-x", {}
    api._spc_running, api._spc_swept, api._cache = set(), False, {}
    keys = {"gemini": "k"}
    api._gemini_key = lambda: keys["gemini"]
    monkeypatch.setattr(spc, "run_gemini", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("Gemini answered HTTP 429: quota exceeded")))

    def test_with(providers):
        api._spc_chain = lambda conn: LLMChain(providers)
        conn = api.conn()
        pid = conn.execute("SELECT prompt_id FROM spc_prompts ORDER BY prompt_id LIMIT 1").fetchone()[0]
        conn.close()
        answer = api.spc_action({"action": "test", "prompt_id": pid})
        for _ in range(100):
            conn = api.conn()
            row = conn.execute("SELECT status, note, model FROM spc_prompts WHERE prompt_id = ?", (pid,)).fetchone()
            last = conn.execute("SELECT source, model FROM spc_runs ORDER BY run_id DESC LIMIT 1").fetchone()
            conn.close()
            if row["status"] != "testing":
                return answer, row, last
            time.sleep(0.05)
        raise AssertionError("the test run did not finish")

    conn = api.conn()
    assert spc.add_from_library(conn, 1) == 1
    conn.close()
    groq = Provider("groq", json.dumps(GOOD))
    answer, row, last = test_with([Provider("first", LLMQuota("first: out of quota")), groq])
    assert answer["ok"] and row["status"] == "tested" and row["model"] == "model-groq"
    assert last["source"] == "groq (no web search)" and "WITHOUT web search" in row["note"] and "HTTP 429" in row["note"]
    assert groq.asked[0][2] is True and "web search" in groq.asked[0][0]            # it is asked to search if it can

    claude = Provider("claude", json.dumps(GOOD))
    _, row, last = test_with([claude])
    assert last["source"] == "claude" and "with web search" in row["note"] and row["status"] == "stable"

    _, row, _ = test_with([Provider("only", LLMQuota("only: out of quota"))])       # nobody answers: back to where it was
    assert row["status"] == "stable" and row["note"].startswith("Test failed: Gemini with Google Search") and "only:" in row["note"]

    keys["gemini"] = None                                                            # no Gemini key at all: straight to the list
    _, row, last = test_with([Provider("claude", json.dumps(GOOD))])
    assert last["source"] == "claude" and "Gemini" not in row["note"]
    view = api.spc_view()
    assert view["gemini"] is False and view["testers"] == ["claude"]
    api._spc_chain = lambda conn: LLMChain([])
    assert not api.spc_action({"action": "test", "prompt_id": 1})["ok"]

    # an empty answer is a failed test with its reason, and the prompt goes back to where it was
    _, row, _ = test_with([Provider("mute", "")])
    assert row["status"] == "stable" and "Test failed" in row["note"] and "empty answer" in row["note"]

    # a test that was running when the dashboard closed: the prompt is released when the tab opens, and can be tested
    conn = api.conn()
    conn.execute("UPDATE spc_prompts SET status = 'testing', note = NULL")
    conn.close()
    api._spc_swept = False
    shown = api.spc_view()["prompts"][0]
    assert shown["status"] == "draft" and "interrupted" in shown["note"]
    answer, row, _ = test_with([Provider("claude", json.dumps(GOOD))])
    assert answer["ok"] and row["status"] in ("tested", "stable") and not api._spc_running
