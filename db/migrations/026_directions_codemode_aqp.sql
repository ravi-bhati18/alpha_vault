-- 026: my research directions, code mode (docs/codemode.md) and the AQP lab (docs/aqp.md).

-- A direction is a line I type on the Research tab ("low turnover alphas on fundamentals"). While it is
-- active it goes into every research plan, every review and every code-mode session.
CREATE TABLE IF NOT EXISTS research_directions (
    direction_id INTEGER PRIMARY KEY,
    text         TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'active',     -- active | paused | done
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);

ALTER TABLE research_sessions ADD COLUMN direction_id INTEGER;     -- the direction the plan was written under
ALTER TABLE agent_candidates ADD COLUMN code_session INTEGER;      -- the code-mode session that asked for it

-- Code mode: the model works in steps. In each step it writes a small program; the program runs in the
-- sandbox (vault.agent.sandbox) against the vault's read-only research tools and may ask for simulations.
CREATE TABLE IF NOT EXISTS code_sessions (
    session_id   INTEGER PRIMARY KEY,
    goal         TEXT NOT NULL,
    direction_id INTEGER,
    status       TEXT NOT NULL,                      -- requested | running | waiting | done | failed | cancelled
    region       TEXT,
    delay        INTEGER,
    universe     TEXT,
    steps        INTEGER NOT NULL DEFAULT 0,
    sims         INTEGER NOT NULL DEFAULT 0,         -- simulations it queued
    max_steps    INTEGER,
    max_sims     INTEGER,
    summary      TEXT,
    findings_json TEXT,
    error        TEXT,
    planner      TEXT,                               -- provider:model of the last step
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS code_steps (
    step_id      INTEGER PRIMARY KEY,
    session_id   INTEGER NOT NULL,
    n            INTEGER NOT NULL,
    thought      TEXT,
    code         TEXT,
    output       TEXT,                               -- what the program printed, cut to a few thousand characters
    error        TEXT,
    sims_json    TEXT,                               -- [{expr, cand_id | refused}]
    ops          INTEGER,
    ms           INTEGER,
    planner      TEXT,
    created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_code_steps_session ON code_steps(session_id, n);
CREATE INDEX IF NOT EXISTS idx_candidates_code_session ON agent_candidates(code_session) WHERE code_session IS NOT NULL;

-- Tools the model wrote for itself and asked to keep: functions in the sandbox language, loaded into every
-- later session. I can switch one off or delete it on the Code mode tab.
CREATE TABLE IF NOT EXISTS code_tools (
    name         TEXT PRIMARY KEY,
    doc          TEXT,
    source       TEXT NOT NULL,
    enabled      INTEGER NOT NULL DEFAULT 1,
    uses         INTEGER NOT NULL DEFAULT 0,
    session_id   INTEGER,
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);

-- AQP lab: a run looks at my alphas that fit the competition's rules (config: aqp.*) and suggests which to tag.
CREATE TABLE IF NOT EXISTS aqp_runs (
    run_id       INTEGER PRIMARY KEY,
    cycle        TEXT,                               -- competition id, e.g. the month's cycle
    status       TEXT NOT NULL,                      -- running | done | failed
    created_at   TEXT NOT NULL,
    finished_at  TEXT,
    pool         INTEGER,                            -- alphas that fit the rules
    picks_json   TEXT,                               -- [{alpha_id, rank, score, parts, why, description, ...}]
    planner      TEXT,                               -- provider:model, or "rules" when no model answered
    note         TEXT
);

-- Small texts of the labs: the competition's FAQ as I pasted it, the alphas I marked as tagged.
CREATE TABLE IF NOT EXISTS lab_store (
    key          TEXT PRIMARY KEY,
    value        TEXT,
    updated_at   TEXT NOT NULL
);
