-- 023: sign flips, value (margin / turnover) and the AI team (docs/agent.md, "AI team, retrieval and value").

-- A strongly negative result is the same signal with the wrong sign. 1 = its sign-turned form was queued,
-- 2 = not needed or refused for good (simulated before, the field has a finalist ...). NULL = not looked at yet.
ALTER TABLE agent_candidates ADD COLUMN flipped INTEGER;
CREATE INDEX IF NOT EXISTS idx_agent_candidates_negative ON agent_candidates(sharpe)
    WHERE sharpe < 0 AND status = 'done' AND flipped IS NULL;

-- What the field scout (an LLM reading the descriptions) said about a data field of a region / delay.
CREATE TABLE IF NOT EXISTS ai_notes (
    region      TEXT NOT NULL,
    delay       INTEGER NOT NULL,
    field_id    TEXT NOT NULL,
    rating      REAL NOT NULL,                 -- 0 = not a signal (an identifier, a date, a flag) ... 1 = look at it first
    form        TEXT,                          -- the first-look form it suggested (a template), if any
    reason      TEXT,
    by          TEXT,                          -- provider:model
    created_at  TEXT NOT NULL,
    PRIMARY KEY (region, delay, field_id)
);

-- First-look forms written by the template smith. A trial form gets a small number of first looks; it is
-- kept when it finds signals at least as often as the built-in forms, else retired.
CREATE TABLE IF NOT EXISTS ai_templates (
    template    TEXT PRIMARY KEY,              -- with {x} for the data field and optionally {g} for a group
    kind        TEXT NOT NULL,                 -- the kind of data it is for (as in the playbook), or 'any'
    name        TEXT,
    reason      TEXT,
    by          TEXT,
    status      TEXT NOT NULL DEFAULT 'trial', -- trial | kept | retired
    created_at  TEXT NOT NULL,
    decided_at  TEXT
);

-- One row per call of a team member: who was asked, and what came of it.
CREATE TABLE IF NOT EXISTS ai_runs (
    run_id      INTEGER PRIMARY KEY,
    role        TEXT NOT NULL,                 -- scout | smith | coach
    ts          TEXT NOT NULL,
    day         TEXT NOT NULL,
    provider    TEXT,
    model       TEXT,
    ok          INTEGER NOT NULL DEFAULT 0,
    proposed    INTEGER NOT NULL DEFAULT 0,
    accepted    INTEGER NOT NULL DEFAULT 0,
    seconds     REAL,
    note        TEXT
);
CREATE INDEX IF NOT EXISTS idx_ai_runs_day ON ai_runs(day, role);
