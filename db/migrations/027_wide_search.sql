-- 027: wide search, a code-mode session that plans a whole batch of simulations (docs/codemode.md).
--
-- The model reads the datasets of the target, picks a few, picks many data fields in them and writes up to
-- a thousand expressions. They are not queued at once: they wait here as a plan, ordered by the model's belief
-- and by diversity, and the engine feeds the simulation queue from it as slots and results come.

ALTER TABLE code_sessions ADD COLUMN mode TEXT;                         -- NULL = a free session | wide
ALTER TABLE code_sessions ADD COLUMN phase TEXT;                        -- wide: plan | approve (waits for my go) | run
ALTER TABLE code_sessions ADD COLUMN picks_json TEXT;                   -- wide: the datasets picked, [{dataset_id, why}]
ALTER TABLE code_sessions ADD COLUMN ask_first INTEGER NOT NULL DEFAULT 0;   -- wide: I look at the plan before it is queued
ALTER TABLE code_sessions ADD COLUMN reviewed INTEGER NOT NULL DEFAULT 0;    -- wide: results that were in when the model last looked
ALTER TABLE code_sessions ADD COLUMN launch_note TEXT;                  -- wide: why the plan is smaller than asked, in the model's words

CREATE TABLE IF NOT EXISTS code_plan (
    plan_id        INTEGER PRIMARY KEY,
    session_id     INTEGER NOT NULL,
    expression     TEXT NOT NULL,
    decay          INTEGER,
    neutralization TEXT,
    key            TEXT NOT NULL,                    -- expression | decay | neutralization: one line per simulation
    belief         REAL NOT NULL DEFAULT 3,          -- 1..5, the model's: how likely this one shows a signal
    family         TEXT,                             -- the construction it belongs to, in the model's words
    why            TEXT,
    dataset_id     TEXT,
    fields         TEXT,                             -- its data fields, comma separated
    status         TEXT NOT NULL DEFAULT 'planned',  -- planned | queued | refused | dropped
    rank           INTEGER,                          -- place in the order of the plan; NULL = not ordered yet
    cand_id        INTEGER,                          -- the simulation, once it is queued
    refused        TEXT,                             -- why the queue's gate did not take it
    defer_day      TEXT,                             -- a daily cap stopped it on this day: it is tried again later
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    UNIQUE (session_id, key)
);
CREATE INDEX IF NOT EXISTS idx_code_plan_next ON code_plan(session_id, status, rank);
CREATE INDEX IF NOT EXISTS idx_code_plan_cand ON code_plan(cand_id) WHERE cand_id IS NOT NULL;
