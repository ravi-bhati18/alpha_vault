-- 024: the robustness check (docs/robustness.md). The last look at an alpha before I submit it by hand:
-- a set of stress tests, a verdict by rules set beforehand, and the final verdict of an LLM that may only
-- be more careful than the rules.

CREATE TABLE IF NOT EXISTS robust_checks (
    check_id      INTEGER PRIMARY KEY,
    alpha_id      TEXT NOT NULL,
    cand_id       INTEGER,                    -- the agent's candidate, when the agent simulated the alpha
    source        TEXT NOT NULL,              -- manual (I asked on the dashboard) | auto (a finalist of the agent)
    status        TEXT NOT NULL,              -- requested | testing | judging | done | failed
    requested_at  TEXT NOT NULL,
    started_at    TEXT,
    tested_at     TEXT,                       -- every test simulation is in; the rules have spoken
    finished_at   TEXT,
    region        TEXT,
    delay         INTEGER,
    universe      TEXT,
    expression    TEXT,
    settings_json TEXT,
    sharpe        REAL,
    fitness       REAL,
    turnover      REAL,
    returns       REAL,
    drawdown      REAL,
    margin        REAL,
    plan_json     TEXT,                       -- the test simulations: key, group, label, cand_id / why it was left out
    tests_json    TEXT,                       -- the scorecard: one entry per test with status, value and limit
    rule_verdict  TEXT,                       -- submit | hold | drop, by the rules
    llm_verdict   TEXT,                       -- what the LLM said
    verdict       TEXT,                       -- the final one: the more careful of the two
    summary       TEXT,                       -- one line
    llm_json      TEXT,                       -- the LLM's thesis, reason and concerns, and who answered
    note          TEXT                        -- why it failed, or what it waits for
);

CREATE INDEX IF NOT EXISTS idx_robust_checks_status ON robust_checks(status);
CREATE INDEX IF NOT EXISTS idx_robust_checks_alpha ON robust_checks(alpha_id);
