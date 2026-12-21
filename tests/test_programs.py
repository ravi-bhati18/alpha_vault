"""Themes and competitions that run now (vault.agent.programs), and the under-utilised fields rule: what is read
from the platform's announcements, what a followed program adds to the agent's focus, and that it ends by itself."""

import json
import random
import sqlite3
from dataclasses import replace

from conftest import test_settings
from test_agent import CONFIG, NOW, _stamp, world  # noqa: F401  (fixture)
from vault import parsers
from vault.agent import programs
from vault.agent.engine import Engine
from vault.agent.settings import deep_merge, get_path, load_agent_config
from vault.storage import db

UNDER = ("📢 Launching a new D1 Underutilized Fields Power Pool Jan'27 theme for Consultants", """🎉 Exciting news! We have launched a new D1 Underutilized Fields Power Pool Jan'27 theme.

Duration: 21st December'26 - 17th January'27 (4 weeks)
Multiplier: 1X for regular Power Pool Alphas
Requirements: a Power Pool Alpha must meet all of the following:

- Any region, Delay 1

- Must use underutilized fields (find them on the Data page by filtering fields with the Underutilized flag, e.g. ASI D1 underutilized fields)

Recommended datasets for this theme (USA): ds1, news_sentiment_nlp, other546
Recommended datasets for this theme (ASI): ai_news_scores, model307

Alphas that match the theme are eligible for the Power Pool Thematic Competition.

Rank 1: USD 600
""", "2026-12-20T10:00:00-05:00")
EUR = ('📢 Launching a new "EUR/D1 TOP800 Theme"', """🎉 Exciting news! We have launched a new "EUR/D1 TOP800 Theme".

Duration: December 7`th - January 3`rd (4 weeks)

Multiplier: - 2X for Alphas that meet the theme requirements - 3X for Single Dataset Alphas that use at least one underutilized datafield (Theme checkbox: EUR)

Requirements: Delay-1 Alphas in the EUR region on the TOP800 universe. Recommended datasets for this theme: london_sentiment, pv149, model140 Learn more: - Guide to Liquid Universe Research - Region Agnostic Alphas""",
       "2026-12-05T09:00:00-05:00")
CAC = ("📢China Alpha Competition (CAC 2026) is live today!", "Submissions for CAC 2026 are now open. Build your portfolio of CHN "
       "Delay 1 and Delay 0 Alphas (minimum 10 submissions to qualify for stipends) — read the FAQs.", "2026-12-07T08:00:00-05:00")
BOARD = ("GLB/D1 Power Pool Nov`26 leaderboard", "GLB/D1 Power Pool Nov`26 leaderboard is out! Congratulations.", "2026-12-11T08:00:00-05:00")
COMPETITIONS = {"count": 3, "results": [
    {"id": "CAC2026", "name": "China Alpha Competition", "status": "ACCEPTED", "startDate": "2026-12-07T00:00:00-05:00",
     "endDate": "2027-01-03T23:59:59-05:00", "description": "China Alpha Competition", "leaderboard": {"rank": 5}},
    {"id": "AQP202612", "name": "Alpha Quality Project December 2026", "status": "ACCEPTED",
     "startDate": "2026-12-01T00:00:00-05:00", "endDate": "2026-12-31T23:59:59-05:00"},
    {"id": "ARC2026", "name": "All Region Competition 2026", "status": "ACCEPTED", "startDate": "2026-09-07T00:00:00-04:00",
     "endDate": "2026-10-11T23:59:59-04:00"}]}
MARKETS = {"USA": {"universes": ["TOP3000", "TOP500"], "delays": [1, 0]}, "EUR": {"universes": ["TOP2500", "TOP800"], "delays": [1, 0]},
           "ASI": {"universes": ["MINVOL1M"], "delays": [1]}, "CHN": {"universes": ["TOP2000U"], "delays": [1, 0]},
           "GLB": {"universes": ["TOP3000"], "delays": [1]}}


def test_a_theme_is_read_from_the_words_of_its_announcement():
    p = programs.read_theme(*UNDER, MARKETS)
    assert (p.kind, p.title, p.start, p.end) == ("theme", "D1 Underutilized Fields Power Pool Jan'27", "2026-12-21", "2027-01-17")
    assert p.regions == [] and p.delays == [1] and p.underutilized          # "Any region, Delay 1", not the ASI of the example
    assert p.datasets == {"USA": ["ds1", "news_sentiment_nlp", "other546"], "ASI": ["ai_news_scores", "model307"]}
    assert p.multiplier == "1X for regular Power Pool Alphas" and p.source == "announcement of 2026-12-20"
    assert [p.state(d) for d in ("2026-12-20", "2026-12-21", "2027-01-17", "2027-01-18")] == ["upcoming", "running", "running", "ended"]

    e = programs.read_theme(*EUR, MARKETS)
    assert (e.title, e.start, e.end) == ("EUR/D1 TOP800", "2026-12-07", "2027-01-03")        # no year written: the nearest one
    assert e.regions == ["EUR"] and e.delays == [1] and e.universes == {"EUR": "TOP800"}
    assert not e.underutilized                                              # only its multiplier line speaks of such fields
    assert e.datasets == {"": ["london_sentiment", "pv149", "model140"]}    # the list ends before "Learn more"

    assert programs.read_theme(*BOARD, MARKETS) is None and programs.read_theme(*CAC, MARKETS) is None
    odd = programs.read_theme("New ASI theme", "Duration: soon, for a while\nRequirements: ASI region, Delay 1", "2026-12-01", MARKETS)
    assert (odd.start, odd.end, odd.state("2026-12-10")) == (None, None, "dates not read")


def test_a_competition_takes_its_dates_from_the_list_and_its_markets_from_its_announcement():
    said = [{"title": t, "text": x, "date_created": d} for t, x, d in (UNDER, CAC, EUR)]
    p = programs.read_competition(COMPETITIONS["results"][0], said, MARKETS)
    assert (p.key, p.start, p.end, p.status) == ("competition:CAC2026", "2026-12-07", "2027-01-03", "ACCEPTED")
    assert p.regions == ["CHN"] and p.delays == [1, 0] and "2026-12-07" in p.source
    quiet = programs.read_competition(COMPETITIONS["results"][1], said, MARKETS)
    assert quiet.regions == [] and not quiet.has_scope()                    # nothing says what it is about: nothing to follow


def platform(conn, flags=True):
    """The world of test_agent with a second region, the announcements and the competitions list in the vault."""
    with db.Transaction(conn):
        for option, region, value in (("region", "", "CHN"), ("universe", "CHN", "TOP2000U"), ("delay", "CHN", "1"),
                                      ("delay", "CHN", "0"), ("neutralization", "CHN", "MARKET"),
                                      ("neutralization", "CHN", "SUBINDUSTRY")):
            db.upsert(conn, "settings_options", _stamp({"option": option, "instrument_type": "EQUITY", "region": region,
                                                        "value": value, "kind": "choice", "raw_json": "{}"}, NOW),
                      ("option", "instrument_type", "region", "value"))
        db.upsert(conn, "datasets", _stamp({"dataset_id": "cn1", "instrument_type": "EQUITY", "region": "CHN", "delay": 1,
                                            "universe": "TOP2000U", "field_count": 2, "category_id": "model", "value_score": 3,
                                            "pyramid_multiplier": 1.2, "raw_json": "{}"}, NOW),
                  ("dataset_id", "instrument_type", "region", "delay", "universe"))
        for field_id in ("cn_a", "cn_b"):
            db.upsert(conn, "datafields", _stamp({"field_id": field_id, "instrument_type": "EQUITY", "region": "CHN", "delay": 1,
                                                  "universe": "TOP2000U", "dataset_id": "cn1", "type": "MATRIX", "coverage": 0.9,
                                                  "category_id": "model"}, NOW),
                      ("field_id", "instrument_type", "region", "delay", "universe"))
        for n, (title, text, day) in enumerate((UNDER, EUR, CAC, BOARD)):
            conn.execute("INSERT INTO platform_messages(message_id, type, title, text, date_created, raw_json, first_seen_at, "
                         "last_synced_at) VALUES (?, 'ANNOUNCEMENT', ?, ?, ?, '{}', ?, ?)", (f"m{n}", title, text, day, NOW, NOW))
        conn.execute("INSERT INTO platform_snapshots(kind, snapshot_date, raw_json, first_seen_at, last_synced_at) "
                     "VALUES ('competitions', '2026-12-21', ?, ?, ?)", (json.dumps(COMPETITIONS), NOW, NOW))
        if flags:
            conn.execute("UPDATE datafields SET underutilized = (field_id IN ('good1', 'neg1', 'cn_a'))")


def engine_on(world, clock, day, **cfg):  # noqa: F811
    engine = Engine(world[0], world[1], config=deep_merge(CONFIG, cfg), ideas=[], clock=clock, sleep=clock.sleep,
                    rng=random.Random(3), echo=lambda _m: None)
    engine.today = lambda: day
    engine.setup()
    return engine


def test_what_runs_now_is_listed_and_nothing_changes_until_i_follow_it(world, clock):  # noqa: F811
    conn = world[0]
    platform(conn)
    found = programs.collect(conn, "2026-12-22")
    assert [p.key for p in found] == ["competition:AQP202612", "competition:CAC2026", "theme:2026-12-05:eur-d1-top800",
                                      "theme:2026-12-20:d1-underutilized-fields-power-pool-jan-27"]     # the one that ended is gone
    engine = engine_on(world, clock, "2026-12-22")                 # programs.follow is "ask" unless set
    assert [t.key for t in engine.targets] == ["USA|1|TOP3000"] and not engine.under_only("USA", 1, "TOP3000")
    assert engine.enqueue("ts_backfill(dull1, 120)", dict(engine.targets[0].settings), stage="probe", idea_id=None,
                          target=engine.targets[0], field_id="dull1", dataset_id="ds1")


def test_a_followed_program_adds_its_markets_and_its_field_rule_and_ends_by_itself(world, clock):  # noqa: F811
    conn = world[0]
    platform(conn)
    engine = engine_on(world, clock, "2026-12-22", programs={"follow": "auto"})
    # the competition's region is researched too, where the vault has its data; EUR is not an account region here
    assert [t.key for t in engine.targets] == ["USA|1|TOP3000", "CHN|1|TOP2000U"]
    over = engine.overlay()
    assert "no data fields of CHN delay 0" in over.notes["competition:CAC2026"][0]
    assert over.recommended("USA", "ds1") and not over.recommended("CHN", "ds1")
    # the theme: only under-utilised fields in every delay-1 market, with the grouping fields
    usa, chn = engine.targets
    assert engine.under_only("USA", 1, "TOP3000") and engine.under_only("CHN", 1, "TOP2000U")
    queue = lambda expr, t, f, d: engine.enqueue(expr, dict(t.settings), stage="probe", idea_id=None, target=t,  # noqa: E731
                                                 field_id=f, dataset_id=d)
    with db.Transaction(conn):
        assert queue("ts_backfill(good1, 120)", usa, "good1", "ds1")
        assert queue("group_neutralize(ts_backfill(neg1, 120), industry)", usa, "neg1", "ds1")
        assert not queue("ts_backfill(dull1, 120)", usa, "dull1", "ds1")
        assert engine.last_refusal == "focus: dull1 is not an under-utilised field"
        assert not queue("ts_backfill(good1, 120) * ts_backfill(turn1, 120)", usa, "good1", "ds1")     # one other field is one too many
        assert queue("ts_backfill(cn_a, 120)", chn, "cn_a", "cn1") and not queue("ts_backfill(cn_b, 120)", chn, "cn_b", "cn1")
    assert [a.rsplit("|", 1)[1] for a in sorted(engine.arm_weight)] == ["cn1", "ds1"]
    assert "under-utilised fields" in " ".join(programs.prompt_lines(over, "USA", 1)) and "ds1" in " ".join(programs.prompt_lines(over, "USA", 1))
    said = [r[0] for r in conn.execute("SELECT message FROM agent_events WHERE message LIKE 'following the %'")]
    assert len(said) == 0                                          # a start with programs running needs no "following" line

    # I switch the competition off: its market leaves, the theme stays
    engine.cfg["programs"]["off"] = ["competition:CAC2026"]
    assert engine._focus_signature() != engine._focus_sig
    engine.apply_focus()
    assert [t.key for t in engine.targets] == ["USA|1|TOP3000"] and engine.under_only("USA", 1, "TOP3000")
    assert conn.execute("SELECT status FROM agent_candidates WHERE region = 'CHN'").fetchone()[0] == "cancelled"

    # the day after the theme's last day: the agent is back on the focus I set, by itself
    engine.today = lambda: "2027-01-18"
    assert engine._focus_signature() != engine._focus_sig
    engine.apply_focus()
    assert [t.key for t in engine.targets] == ["USA|1|TOP3000"] and not engine.under_only("USA", 1, "TOP3000")
    with db.Transaction(conn):
        assert queue("ts_backfill(dull1, 120)", usa, "dull1", "ds1")
    assert conn.execute("SELECT COUNT(*) FROM agent_events WHERE message LIKE '%is over or switched off%'").fetchone()[0] >= 1


def test_my_own_switch_keeps_the_rest_of_the_focus_and_cancels_what_uses_other_fields(world, clock):  # noqa: F811
    conn = world[0]
    platform(conn)
    engine = engine_on(world, clock, "2026-11-20")                 # before any program runs
    usa = engine.targets[0]
    with db.Transaction(conn):
        for name in ("good1", "dull1"):
            assert engine.enqueue(f"ts_backfill({name}, 120)", dict(usa.settings), stage="probe", idea_id=None, target=usa,
                                  field_id=name, dataset_id="ds1")
    engine.cfg["scope"]["underutilized_only"] = True
    assert engine._focus_signature() != engine._focus_sig
    engine.apply_focus()
    assert dict(conn.execute("SELECT field_id, status FROM agent_candidates").fetchall()) == {"good1": "queued", "dull1": "cancelled"}
    assert [t.key for t in engine.targets] == ["USA|1|TOP3000"]    # where the agent works did not change
    assert conn.execute("SELECT COUNT(*) FROM agent_events WHERE message LIKE '%under-utilised fields only%'").fetchone()[0] == 1
    # a pull of the dataset's next fields offers only flagged ones
    engine.pull_arm("USA|1|TOP3000|ds1")
    assert {r[0] for r in conn.execute("SELECT field_id FROM agent_candidates WHERE status = 'queued'")} <= {"good1", "neg1"}


def test_my_switch_without_any_flag_in_the_vault_says_so(world, clock):  # noqa: F811
    conn = world[0]
    platform(conn, flags=False)
    engine = engine_on(world, clock, "2026-11-20", scope={"underutilized_only": True})
    usa = engine.targets[0]
    with db.Transaction(conn):
        assert not engine.enqueue("ts_backfill(good1, 120)", dict(usa.settings), stage="probe", idea_id=None, target=usa,
                                  field_id="good1", dataset_id="ds1")
    warned = [r[0] for r in conn.execute("SELECT message FROM agent_events WHERE level = 'warning'")]
    assert any("no Underutilized flags for USA delay 1 TOP3000" in m and "vault sync datafields --full" in m for m in warned)
    assert engine.scheduler.needs_flags(("USA", 1, "TOP3000"))     # so the agent downloads that market's fields again
    # a theme's rule, unlike my own switch, waits for the flags instead of stopping the agent
    other = engine_on(world, clock, "2026-12-22", programs={"follow": "auto"})
    assert not other.under_only("USA", 1, "TOP3000")
    assert other.scheduler.needs_flags(("USA", 1, "TOP3000")) and other.scheduler.needs_flags(("CHN", 1, "TOP2000U"))
    with db.Transaction(conn):                                     # downloaded, and BRAIN flags nothing there: not asked again
        conn.execute("UPDATE datafields SET underutilized = 0 WHERE region = 'USA'")
    assert not other.scheduler.needs_flags(("USA", 1, "TOP3000")) and not other.under_only("USA", 1, "TOP3000")
    quiet = engine_on(world, clock, "2026-11-20")                  # nothing asks for the flags: no download for them
    assert not quiet.scheduler.needs_flags(("CHN", 1, "TOP2000U"))


def test_the_flag_comes_with_the_field_and_decides_what_is_free(world, clock):  # noqa: F811
    scope = {"instrument_type": "EQUITY", "region": "USA", "delay": 1, "universe": "TOP3000"}
    row = lambda **f: parsers.datafield_row({"id": "x", **f}, scope)["underutilized"]  # noqa: E731
    assert (row(underutilized=True), row(underutilized=False), row()) == (1, 0, None)

    conn = world[0]
    platform(conn, flags=False)
    with db.Transaction(conn):
        conn.execute("UPDATE datafields SET stats_synced_at = '2026-12-21T00:00:00+00:00', alpha_count = 0, underutilized = NULL")
        conn.execute("UPDATE datafields SET underutilized = 0 WHERE field_id = 'dull1'")                     # unused, but not flagged
        conn.execute("UPDATE datafields SET underutilized = 1, alpha_count = 7 WHERE field_id = 'good1'")    # used, and flagged
    engine = engine_on(world, clock, "2026-12-22", quota={"free_unused_fields": True, "free_list_since": "2026-11-17"})
    free = engine.platform.free_fields("USA", 1, "TOP3000")
    assert "good1" in free and "dull1" not in free and "neg1" in free          # neg1: no flag downloaded yet, Alphas = 0 decides


def test_the_research_tab_lists_programs_and_saves_the_switches(world, tmp_path):  # noqa: F811
    from vault.dashboard.server import Api

    conn = world[0]
    platform(conn)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "agent.yaml").write_text(
        "research: {}\nscope: {targets: [{region: USA, delay: 1, universe: TOP3000}]}\nquota: {day_utc_offset_hours: 0}\n", encoding="utf-8")
    base = test_settings()
    api = Api(replace(base, root=tmp_path, auth=replace(base.auth, session_file=str(tmp_path / "none.json"))))
    api.conn = lambda: db.connect(tmp_path / "brain.db")
    cfg = lambda path, default=None: get_path(load_agent_config(conn, tmp_path), path, default)  # noqa: E731

    listed = programs.view(conn, cfg, "2026-12-22", [("USA", 1, "TOP3000")])
    theme = next(p for p in listed if p["kind"] == "theme" and p["underutilized"])
    assert theme["state"] == "running" and theme["days_left"] == 26 and theme["can_follow"] and not theme["followed"]
    assert next(p for p in listed if p["key"] == "competition:AQP202612")["can_follow"] is False
    assert "leaderboard" not in json.dumps(listed)                 # only what was read, never the raw competition entry

    view = api.focus_view(conn)
    assert view["underutilized_only"] is False and view["follow"] == "ask"
    assert view["under"] == [{"region": "USA", "delay": 1, "universe": "TOP3000", "fields": 7, "known": 7, "underutilized": 2}]
    assert api.save_focus({"targets": [{"region": "USA", "delay": 1, "universe": "TOP3000"}], "categories": [],
                           "underutilized_only": True})["ok"]
    assert cfg("scope.underutilized_only") is True and cfg("scope.targets") == [{"region": "USA", "delay": 1, "universe": "TOP3000"}]
    assert api.focus_view(conn)["underutilized_only"] is True

    api_today = "2026-12-22"
    monkey = programs.collect
    programs.collect = lambda c, today: monkey(c, api_today)       # the dashboard's "today" is the real clock
    try:
        assert not api.program_action({"key": "theme:nothing", "follow": True})["ok"]
        assert not api.program_action({"key": "competition:AQP202612", "follow": True})["ok"]
        done = api.program_action({"key": theme["key"], "follow": True})
        assert done["ok"] and "until 2027-01-17" in done["message"] and cfg("programs.on") == [theme["key"]]
        assert api.program_action({"key": theme["key"], "follow": False})["ok"]
        assert cfg("programs.on") == [] and cfg("programs.off") == [theme["key"]]
        assert api.program_action({"follow_new": True})["ok"] and cfg("programs.follow") == "auto"
    finally:
        programs.collect = monkey


def test_a_vault_from_before_these_tables_has_no_programs():
    conn = sqlite3.connect(":memory:")
    assert programs.collect(conn, "2026-12-22") == [] and programs.markets_of(conn) == {}
