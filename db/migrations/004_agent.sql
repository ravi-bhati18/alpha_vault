-- 004_agent: the alpha agent's working memory. Everything the agent simulates is a candidate.

CREATE TABLE agent_ideas (
    idea_id    TEXT PRIMARY KEY,
    source     TEXT NOT NULL,          -- file name the idea came from (core, research, claude_...)
    kind       TEXT NOT NULL,          -- probe | expand | refine
    hypothesis TEXT,
    template   TEXT NOT NULL,
    spec_json  TEXT NOT NULL,
    enabled    INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE agent_candidates (
    cand_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    sig            TEXT NOT NULL UNIQUE,   -- hash of expression + settings: never simulate the same thing twice
    stage          TEXT NOT NULL,          -- probe | expand | refine
    status         TEXT NOT NULL,          -- queued | running | done | failed
    verdict        TEXT,                   -- weak | signal | promising | passing | correlated | checking | check_failed | ready
    idea_id        TEXT,
    arm            TEXT,                   -- region|delay|universe|dataset
    parent_id      INTEGER,
    round          INTEGER NOT NULL DEFAULT 0,
    priority       REAL NOT NULL DEFAULT 0,
    expression     TEXT NOT NULL,
    settings_json  TEXT NOT NULL,
    region         TEXT NOT NULL,
    delay          INTEGER NOT NULL,
    universe       TEXT NOT NULL,
    field_id       TEXT,
    dataset_id     TEXT,
    alpha_id       TEXT,
    sharpe         REAL,
    fitness        REAL,
    turnover       REAL,
    returns        REAL,
    drawdown       REAL,
    margin         REAL,
    score          REAL,                   -- min(sharpe / platform sharpe limit, fitness / platform fitness limit)
    fails          TEXT,                   -- comma separated names of FAIL checks
    warnings       TEXT,
    self_corr      REAL,                   -- local estimate against your submitted alphas (and ready ones)
    self_corr_with TEXT,
    check_tries    INTEGER NOT NULL DEFAULT 0,
    error          TEXT,
    sim_day        TEXT,                   -- quota day the simulation was started
    created_at     TEXT NOT NULL,
    submitted_at   TEXT,
    finished_at    TEXT
);
CREATE INDEX idx_cand_queue ON agent_candidates(status, priority DESC);
CREATE INDEX idx_cand_verdict ON agent_candidates(verdict);
CREATE INDEX idx_cand_day ON agent_candidates(sim_day);
CREATE INDEX idx_cand_field ON agent_candidates(field_id, region, delay, stage);
CREATE INDEX idx_cand_arm ON agent_candidates(arm);
CREATE INDEX idx_cand_alpha ON agent_candidates(alpha_id);

-- Simulations in flight, so a restarted agent can pick them up again.
CREATE TABLE agent_sims (
    location      TEXT PRIMARY KEY,
    cand_ids_json TEXT NOT NULL,
    posted_at     TEXT NOT NULL
);

-- One arm per dataset in a target (region/delay/universe); the planner learns which are fertile.
CREATE TABLE agent_arms (
    arm        TEXT PRIMARY KEY,
    region     TEXT NOT NULL,
    delay      INTEGER NOT NULL,
    universe   TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    pulls      INTEGER NOT NULL DEFAULT 0,   -- simulations finished
    wins       INTEGER NOT NULL DEFAULT 0,   -- simulations with a real signal
    exhausted  INTEGER NOT NULL DEFAULT 0,   -- no unprobed fields left
    updated_at TEXT
);

-- Daily PnL series used for the local self-correlation estimate.
CREATE TABLE alpha_pnl (
    alpha_id   TEXT PRIMARY KEY,
    region     TEXT,
    fetched_at TEXT NOT NULL,
    n          INTEGER NOT NULL,
    data       BLOB
);

CREATE TABLE agent_events (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      TEXT NOT NULL,
    level   TEXT NOT NULL,
    message TEXT NOT NULL
);

-- Control flags, heartbeat and dashboard setting overrides.
CREATE TABLE agent_state (
    key        TEXT PRIMARY KEY,
    value      TEXT,
    updated_at TEXT NOT NULL
);

CREATE INDEX idx_datafields_scope ON datafields(region, delay, universe, dataset_id);
