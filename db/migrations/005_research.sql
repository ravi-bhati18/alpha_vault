-- 005_research: hypothesis-driven research. A session studies one dataset in one target;
-- it holds hypotheses; each hypothesis owns a few candidates; reviews write lessons.

ALTER TABLE agent_candidates ADD COLUMN hyp_id INTEGER;
CREATE INDEX idx_cand_hyp ON agent_candidates(hyp_id);

CREATE TABLE dataset_cards (
    dataset_id TEXT PRIMARY KEY,
    prior      REAL,            -- 1..5: how plausible a return-predicting mechanism is
    mechanism  TEXT,
    horizon    TEXT,
    skip       INTEGER NOT NULL DEFAULT 0,
    reason     TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE field_cards (
    dataset_id TEXT NOT NULL,
    field_id   TEXT NOT NULL,
    kind       TEXT,            -- what sort of quantity it is (level, flow, ratio, estimate, sentiment, count, ...)
    measures   TEXT,
    source     TEXT NOT NULL,   -- llm | rule
    usable     INTEGER NOT NULL DEFAULT 1,
    reason     TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (dataset_id, field_id)
);

CREATE TABLE research_sessions (
    session_id INTEGER PRIMARY KEY AUTOINCREMENT,
    region     TEXT NOT NULL,
    delay      INTEGER NOT NULL,
    universe   TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    status     TEXT NOT NULL,   -- running | done | failed
    round      INTEGER NOT NULL DEFAULT 1,
    why        TEXT,            -- why the agenda picked this dataset
    thesis     TEXT,            -- the researcher's view of the dataset
    summary    TEXT,            -- the reviewer's conclusion
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX idx_sessions_dataset ON research_sessions(dataset_id, region);

CREATE TABLE hypotheses (
    hyp_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id        INTEGER NOT NULL REFERENCES research_sessions(session_id),
    title             TEXT NOT NULL,
    mechanism         TEXT,
    fields_json       TEXT,
    expected_sign     INTEGER,        -- +1 / -1: which way the raw signal should predict returns
    expected_turnover TEXT,
    refute_if         TEXT,
    status            TEXT NOT NULL DEFAULT 'open',   -- open | confirmed | mixed | refuted | suspect
    note              TEXT,
    created_at        TEXT NOT NULL,
    reviewed_at       TEXT
);
CREATE INDEX idx_hyp_session ON hypotheses(session_id);

CREATE TABLE lessons (
    lesson_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    session_id INTEGER,
    dataset_id TEXT,
    category   TEXT,
    region     TEXT,
    tags       TEXT,
    text       TEXT NOT NULL,
    confidence REAL
);
CREATE INDEX idx_lessons_scope ON lessons(category, dataset_id);

CREATE TABLE llm_calls (
    call_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            TEXT NOT NULL,
    day           TEXT NOT NULL,
    purpose       TEXT NOT NULL,     -- triage | plan | review
    model         TEXT,
    ok            INTEGER NOT NULL,
    duration_ms   INTEGER,
    input_tokens  INTEGER,
    output_tokens INTEGER,
    error         TEXT
);
CREATE INDEX idx_llm_day ON llm_calls(day);
