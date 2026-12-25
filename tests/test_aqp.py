"""AQP lab: a pool from my own rules, ranks inside it, a model's view of the idea, three different picks."""

import json
import time
from dataclasses import replace

import pytest

from vault.agent import aqp
from vault.agent.llm import LLMChain, LLMReply
from vault.jobs.sync import _stamp, store_alphas
from vault.storage import db

NOW = "2026-12-10T10:00:00+00:00"
COMPETITIONS = {"results": [
    {"id": "AQP202612", "name": "Alpha Quality Project December 2026", "startDate": "2026-12-01T00:00:00-05:00",
     "endDate": "2026-12-31T23:59:59-05:00", "status": "ACCEPTED", "faq": "https://support.example/aqp"},
    {"id": "AQP202611", "name": "Alpha Quality Project November 2026", "startDate": "2026-11-05T00:00:00-05:00",
     "endDate": "2026-11-30T23:59:59-05:00", "status": "ACCEPTED"},
    {"id": "ARC2026", "name": "All Region Competition 2026", "startDate": "2026-09-07T00:00:00-04:00", "endDate": "2026-10-11T23:59:59-04:00"}]}


def alpha(alpha_id, code, sharpe, *, status="ACTIVE", region="USA", turnover=0.2, fail=False, created="2026-12-03", ops=3):
    return {"id": alpha_id, "type": "REGULAR", "status": status, "dateCreated": f"{created}T00:00:00-05:00",
            "dateSubmitted": f"{created}T00:00:00-05:00" if status == "ACTIVE" else None,
            "settings": {"region": region, "delay": 1, "universe": "TOP3000", "decay": 4, "neutralization": "INDUSTRY",
                         "truncation": 0.08, "pasteurization": "ON", "nanHandling": "ON", "unitHandling": "VERIFY",
                         "maxTrade": "OFF", "testPeriod": "P2Y"},
            "regular": {"code": code, "operatorCount": ops},
            "is": {"sharpe": sharpe, "fitness": sharpe * 0.6, "turnover": turnover, "returns": 0.1, "drawdown": 0.05,
                   "margin": 0.001, "checks": [{"name": "LOW_SHARPE", "result": "FAIL" if fail else "PASS", "limit": 1.25, "value": sharpe}]}}


@pytest.fixture
def vault(tmp_path):
    conn = db.connect(tmp_path / "data" / "brain.db")
    with db.Transaction(conn):
        store_alphas(conn, [
            alpha("AAA1", "rank(ts_backfill(quality1, 120))", 2.4),
            alpha("AAA2", "ts_rank(ts_backfill(quality1, 120), 60)", 2.3),                  # the same data as AAA1
            alpha("BBB1", "group_neutralize(ts_delta(est_rev, 20), industry)", 1.9, turnover=0.3),
            alpha("CCC1", "rank(-ts_std_dev(returns, 20) * news_cnt)", 1.6, status="UNSUBMITTED", turnover=0.5),
            alpha("DDD1", "rank(short_int)", 2.9, status="UNSUBMITTED", fail=True),         # a failed check: not a candidate
            alpha("EEE1", "rank(quality1)", 3.0, region="EUR"),                             # another region
            alpha("FFF1", "rank(ts_mean(vol_sig, 5))", 1.2, created="2026-10-02", turnover=0.6, ops=9),
        ], "test", NOW)
        for field, text in (("quality1", "Earnings quality score"), ("est_rev", "Analyst estimate revision"),
                            ("news_cnt", "Count of news items"), ("vol_sig", "Volume signal"), ("short_int", "Short interest")):
            db.upsert(conn, "datafields", _stamp({"field_id": field, "instrument_type": "EQUITY", "region": "USA", "delay": 1,
                                                  "universe": "TOP3000", "dataset_id": "ds1", "type": "MATRIX", "coverage": 0.9,
                                                  "description": text}, NOW), ("field_id", "instrument_type", "region", "delay", "universe"))
        conn.execute("INSERT INTO platform_snapshots(kind, snapshot_date, raw_json, first_seen_at, last_synced_at) "
                     "VALUES ('competitions', '2026-12-09', ?, ?, ?)", (json.dumps(COMPETITIONS), NOW, NOW))
    return conn


class Judge:
    name, share_track_record = "claude", True

    bad_first = 0

    def __init__(self, scores=None):
        self.prompts, self.scores = [], scores or {}

    def available(self):
        return True

    def ask_json(self, system, prompt, schema, role):
        self.prompts.append(prompt)
        refs = [line.split(":")[0] for line in prompt.splitlines() if line[:1] == "A" and line[1:2].isdigit() and ": " in line[:5]]
        if schema is aqp.JUDGE_SCHEMA:
            return LLMReply({"alphas": [{"ref": r, "idea": f"idea of {r}", "idea_score": self.scores.get(r, 3),
                                        "strengths": "plain", "concerns": "none"} for r in refs]}, "m", 5, 100, 50)
        exprs = {line.split(":")[0]: line.split(": ", 1)[1] for line in prompt.splitlines()
                 if line[:1] == "A" and line[1:2].isdigit() and ": " in line[:5]}
        self.writes = getattr(self, "writes", 0) + 1
        if self.bad_first and self.writes <= self.bad_first:           # a lazy first text: no parts, and it boasts
            return LLMReply({"descriptions": [{"ref": r, "description": "A robust alpha with a high Sharpe. " * 4} for r in refs]}, "m", 5)
        return LLMReply({"descriptions": [{"ref": r, "description": f"Idea: the reason behind {r}.\nRationale for data used: "
                                           f"{exprs[r]} is what it measures.\nRationale for operators used: what they do."}
                                          for r in refs]}, "m", 5)


def test_the_cycle_and_the_pool(vault):
    cyc = aqp.cycle(vault, "2026-12-10")
    assert cyc["id"] == "AQP202612" and cyc["running"] and aqp.days_left(cyc, "2026-12-10") == 21
    assert aqp.cycle(vault, "2027-02-01")["id"] == "AQP202612" and not aqp.cycle(vault, "2027-02-01")["running"]
    r = aqp.rules(vault, {"max_tags": 3})
    ids = {x["alpha_id"] for x in aqp.pool(vault, r, cyc)}
    assert ids == {"AAA1", "AAA2", "BBB1", "CCC1", "FFF1"}             # no failed check, no other region
    aqp.store_set(vault, "aqp.settings", {"statuses": ["ACTIVE"], "only_this_cycle": True}, NOW)
    r = aqp.rules(vault, {})
    assert {x["alpha_id"] for x in aqp.pool(vault, r, cyc)} == {"AAA1", "AAA2", "BBB1"}      # submitted in December only


def test_three_different_ideas_with_descriptions_and_no_alpha_id_for_the_model(vault):
    judge = Judge({"A1": 4, "A2": 4, "A3": 5})
    out = aqp.suggest(vault, {}, LLMChain([judge]), "2026-12-10", lambda: NOW)
    picks = [p["alpha_id"] for p in out["picks"]]
    # AAA2 measures almost as well as AAA1 but is the same data: the third pick is another idea
    assert out["pool"] == 5 and len(picks) == 3 and "AAA1" in picks and "BBB1" in picks and "AAA2" not in picks
    assert out["planner"].endswith(":m") and out["cycle"]["id"] == "AQP202612"
    assert all(p["text"].startswith("Idea: the reason behind") and p["text_by"].endswith(":m") for p in out["picks"])
    assert out["picks"][0]["parts"]["sharpe"] >= out["picks"][-1]["parts"]["sharpe"] or out["picks"][0]["idea_score"] >= 4
    assert "AAA2" in [o["alpha_id"] for o in out["others"]]
    sent = "\n".join(judge.prompts)
    assert "rank(ts_backfill(quality1, 120))" in sent and "Earnings quality score" in sent
    assert not any(a in sent for a in ("AAA1", "AAA2", "BBB1", "CCC1", "FFF1"))
    # the writer is told more than the judge: which side is bought, and what the settings do
    assert "sign: no leading minus" in sent and "neutralization" in sent and "Write the description of every alpha above." in sent
    assert all(p.get("text_checks") in (None, []) for p in out["picks"])

    # a first text without the three parts that boasts about results is sent back with what is wrong, once
    lazy = Judge({"A1": 4, "A2": 4, "A3": 5})
    lazy.bad_first = 1
    out = aqp.suggest(vault, {}, LLMChain([lazy]), "2026-12-10", lambda: NOW)
    assert all(p["text"].startswith("Idea: the reason behind") and p["text_by"].endswith(":m") for p in out["picks"])
    assert lazy.writes == 2 and "what is wrong with it: " in lazy.prompts[-1] and "these parts are missing: Idea:" in lazy.prompts[-1]
    assert "it talks about results (sharpe)" in lazy.prompts[-1] and "your last text for A" in lazy.prompts[-1]
    # a writer that never gets it right is asked three times in all, then the vault's own description stays
    stubborn = Judge({"A1": 4, "A2": 4, "A3": 5})
    stubborn.bad_first = 99
    out = aqp.suggest(vault, {}, LLMChain([stubborn]), "2026-12-10", lambda: NOW)
    assert stubborn.writes == 3 and all(p["text_by"] == "rules" for p in out["picks"])
    assert "missed a part or were too short" in out["note"]
    assert aqp.check_description("Idea: x.\nRationale for data used: quality1 y.\nRationale for operators used: z." + " w" * 30,
                                 ["quality1", "other2"]) == ["these data fields are not named and explained: other2"]

    aqp.store_set(vault, "aqp.faq", "Only alphas with a written rationale count.", NOW)
    aqp.suggest(vault, {}, LLMChain([judge]), "2026-12-10", lambda: NOW)
    assert "Only alphas with a written rationale count." in judge.prompts[-1]


def test_without_a_provider_that_may_see_my_alphas_the_numbers_decide(vault):
    stranger = Judge()
    stranger.share_track_record = False
    out = aqp.suggest(vault, {"max_tags": 2}, LLMChain([stranger]), "2026-12-10", lambda: NOW)
    assert out["planner"] == "rules" and len(out["picks"]) == 2 and not stranger.prompts
    assert "sees my alphas" in out["note"] and all(p["text_by"] == "rules" and p["text"] for p in out["picks"])
    with db.Transaction(vault):
        vault.execute("DELETE FROM alphas")
    assert aqp.suggest(vault, {}, None, "2026-12-10", lambda: NOW)["note"].startswith("No alpha of yours fits the pool")


def test_the_tabs_of_the_dashboard(vault, tmp_path, monkeypatch):
    from conftest import test_settings
    from vault.dashboard.server import Api

    monkeypatch.setattr(Api, "_spc_chain", lambda self, conn: LLMChain([]))      # no provider of this machine is asked

    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "agent.yaml").write_text("research: {}\naqp: {max_tags: 2}\n", encoding="utf-8")
    base = test_settings()
    api = Api(replace(base, root=tmp_path, auth=replace(base.auth, session_file=str(tmp_path / "no_session.json"))))
    view = api.aqp_view()
    assert view["ready"] and view["cycle"]["id"] == "AQP202612" and view["rules"]["max_tags"] == 2 and view["run"] is None
    assert api.aqp_action({"action": "faq", "text": "Tag at most three."})["ok"]
    assert not api.aqp_action({"action": "settings", "statuses": []})["ok"]
    assert api.aqp_action({"action": "settings", "statuses": ["ACTIVE"], "max_tags": "3", "delay": "1"})["ok"]
    assert api.aqp_action({"action": "tagged", "alpha_id": "AAA1", "on": True})["ok"]
    assert api.aqp_action({"action": "suggest"})["ok"]
    for _ in range(400):
        if not api._aqp_running:
            break
        time.sleep(0.02)
    view = api.aqp_view()
    assert view["faq"] == "Tag at most three." and view["tagged"] == ["AAA1"] and view["rules"]["statuses"] == ["ACTIVE"]
    assert view["run"]["status"] == "done" and view["run"]["planner"] == "rules" and len(view["run"]["picks"]) == 3

    # directions and code mode: the dashboard only leaves requests
    assert not api.direction_action({"text": "low"})["ok"]
    assert api.direction_action({"text": "Low turnover alphas on fundamentals", "code": True, "target": "USA|1|TOP3000"})["ok"]
    research = api.research()
    assert research["directions"][0]["text"].startswith("Low turnover") and research["directions"][0]["status"] == "active"
    code = api.code_view()
    assert code["ready"] and code["open"] == 1 and code["sessions"][0]["goal"].startswith("Low turnover")
    assert code["sessions"][0]["region"] == "USA" and code["directions"][0]["direction_id"] == research["directions"][0]["direction_id"]
    assert not api.code_action({"action": "start", "goal": "x"})["ok"]
    assert api.code_action({"action": "start", "goal": "Look for unused analyst fields", "max_steps": "5"})["ok"]
    assert api.code_action({"action": "cancel", "session_id": code["sessions"][0]["session_id"]})["ok"]
    assert api.direction_action({"direction_id": research["directions"][0]["direction_id"], "status": "paused"})["ok"]
    assert api.code_view()["directions"] == [] and not api.code_action({"action": "tool", "name": "nope", "enabled": False})["ok"]
