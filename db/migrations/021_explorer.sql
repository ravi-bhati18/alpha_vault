-- 021: explorer lane, scheduler, quota book and error analyst (docs/agent.md, "Explorer, scheduler and error analyst").

-- Data fields a candidate uses, parsed from its expression once (comma-separated, sorted). The coverage
-- ledger and the error analyst read this instead of parsing every expression again.
ALTER TABLE agent_candidates ADD COLUMN fields TEXT;

-- Why a simulation failed, as a class (resource, fail_silent, lookback, unit ...), set when it fails.
ALTER TABLE agent_candidates ADD COLUMN error_class TEXT;

-- The multi-simulation a candidate ran in (the smallest cand_id of the batch). Batches started in the same
-- second share `submitted_at`; the pace (simulations per slot-hour) and the error analyst (did the whole
-- batch fail, or this alpha?) need to tell them apart.
ALTER TABLE agent_candidates ADD COLUMN batch_id INTEGER;

-- When the per-universe statistics of a field row (Alphas, users, coverage) were really downloaded for
-- this universe. `last_synced_at` also moves when a row is only touched by a copy from another universe,
-- so it cannot tell whether "Alphas = 0" is current. NULL = before this column existed (the row's
-- first_seen_at is then used, and only when the row was downloaded for its own universe).
ALTER TABLE datafields ADD COLUMN stats_synced_at TEXT;

-- Coverage ledger: what the agent has tried on each data field of a region / delay (any universe, any lane).
CREATE TABLE IF NOT EXISTS field_coverage (
    region      TEXT NOT NULL,
    delay       INTEGER NOT NULL,
    field_id    TEXT NOT NULL,
    dataset_id  TEXT,
    family      TEXT,                          -- fields of one dataset that differ only in numbers / period suffix
    queued      INTEGER NOT NULL DEFAULT 0,    -- candidates ever queued that use the field
    done        INTEGER NOT NULL DEFAULT 0,
    failed      INTEGER NOT NULL DEFAULT 0,
    hits        INTEGER NOT NULL DEFAULT 0,    -- finished with |score| at or above explorer.hit_score
    free_done   INTEGER NOT NULL DEFAULT 0,    -- finished simulations the platform did not count
    best_score  REAL,                          -- largest |score| seen, with its sign
    first_at    TEXT,
    last_at     TEXT,
    PRIMARY KEY (region, delay, field_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_field_coverage_dataset ON field_coverage(region, delay, dataset_id);

-- Blocking rules the error analyst learned from failed simulations (a field, a dataset's vector fields,
-- an operator on a dataset, an attribute the platform does not know). Rebuilt from the candidates table.
CREATE TABLE IF NOT EXISTS error_rules (
    kind        TEXT NOT NULL,                 -- field | dataset_vector | op_dataset | attribute
    key         TEXT NOT NULL,                 -- e.g. "GLB|fundamental28|ts_quantile"
    tried       INTEGER NOT NULL DEFAULT 0,
    failed      INTEGER NOT NULL DEFAULT 0,
    error_class TEXT,
    reason      TEXT,
    active      INTEGER NOT NULL DEFAULT 1,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    PRIMARY KEY (kind, key)
) WITHOUT ROWID;

-- The scheduler asks for the best queued free / paid candidate on every loop.
CREATE INDEX IF NOT EXISTS idx_cand_free_queue ON agent_candidates(status, free, priority DESC);
CREATE INDEX IF NOT EXISTS idx_cand_lane_status ON agent_candidates(lane, status);
