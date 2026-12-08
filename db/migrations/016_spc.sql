-- 016: SPC lab (Systematic Prediction Challenge). Prompts are drafted and tested here; submitting a prompt
-- is done by hand on the platform. Nothing in these tables comes from or goes to the BRAIN API.

CREATE TABLE spc_prompts (
    prompt_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    thesis_id     TEXT UNIQUE,              -- id in knowledge/spc_prompts.yaml, or ai_<n> / own_<n>
    name          TEXT NOT NULL,
    region        TEXT,                     -- Americas | EMEA | APAC (what the prompt aims at)
    sector        TEXT,                     -- one of the 11 sectors, or '' for several
    frequency     TEXT,                     -- Daily | Weekly | Monthly | Quarterly (suggestion)
    text          TEXT NOT NULL,
    source        TEXT NOT NULL,            -- library | ai | own
    status        TEXT NOT NULL DEFAULT 'draft',   -- draft | testing | tested | stable | unstable | failed
    model         TEXT,                     -- model of the last test output
    sample_output TEXT,                     -- last valid output: what goes into "Sample Output"
    report_json   TEXT,
    stability     REAL,                     -- share of instruments the last two valid outputs have in common
    runs          INTEGER NOT NULL DEFAULT 0,
    note          TEXT,
    submitted_at  TEXT,                     -- set by me when I submitted it on the platform
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);

CREATE TABLE spc_runs (
    run_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    prompt_id   INTEGER NOT NULL REFERENCES spc_prompts(prompt_id) ON DELETE CASCADE,
    ts          TEXT NOT NULL,
    source      TEXT NOT NULL,              -- pasted | gemini
    model       TEXT,
    output      TEXT NOT NULL,
    valid       INTEGER NOT NULL,
    report_json TEXT NOT NULL
);
CREATE INDEX idx_spc_runs_prompt ON spc_runs(prompt_id, run_id);
