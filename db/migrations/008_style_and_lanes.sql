-- 008: your research style (patterns, field records), lanes and the feedback loop.

CREATE TABLE style_patterns (
    template      TEXT PRIMARY KEY,   -- expression with data fields as {x}, {y}, {z}
    family        TEXT NOT NULL,      -- template with numbers blanked
    slots         INTEGER NOT NULL,
    slot_types    TEXT,               -- JSON: MATRIX / VECTOR per slot
    n             INTEGER NOT NULL,   -- alphas in the rate window
    good          INTEGER NOT NULL,   -- of those, at or above style.good_score
    n_all         INTEGER NOT NULL,   -- all alphas with this pattern
    hit           REAL,               -- good / n, shrunk toward the family's rate
    family_hit    REAL,
    mean_score    REAL,
    ops           INTEGER,
    example_alpha TEXT,
    best_sharpe   REAL,
    settings_json TEXT,               -- per region: neutralization and decay you used when it worked
    regions_json  TEXT,
    kinds_json    TEXT,               -- kind of field -> [n, good]
    updated_at    TEXT NOT NULL
);
CREATE INDEX idx_style_patterns_hit ON style_patterns(slots, hit DESC);

CREATE TABLE field_records (
    field_id    TEXT NOT NULL,
    region      TEXT NOT NULL,
    delay       INTEGER NOT NULL,
    dataset_id  TEXT,
    kind        TEXT,
    stem        TEXT,                 -- field id with digits blanked: its name family
    n           INTEGER NOT NULL,
    good        INTEGER NOT NULL,
    n_all       INTEGER NOT NULL,
    submitted   INTEGER NOT NULL,
    best_sharpe REAL,
    mean_score  REAL,
    updated_at  TEXT NOT NULL,
    PRIMARY KEY (field_id, region, delay)
);
CREATE INDEX idx_field_records_stem ON field_records(stem, region, delay);
CREATE INDEX idx_field_records_dataset ON field_records(dataset_id, region, delay);

ALTER TABLE agent_candidates ADD COLUMN lane TEXT;        -- style | research | expand | robust | template
ALTER TABLE agent_candidates ADD COLUMN predicted REAL;   -- scoring model's chance of reaching the bar
ALTER TABLE agent_candidates ADD COLUMN pattern TEXT;     -- style pattern used (style lane)

UPDATE agent_candidates SET lane = CASE
    WHEN stage = 'robust' THEN 'robust'
    WHEN hyp_id IS NOT NULL THEN 'research'
    ELSE 'template' END;
CREATE INDEX idx_cand_lane_day ON agent_candidates(sim_day, lane);

-- Out-of-sample results of alphas you submitted from the agent, applied once to lessons.
CREATE TABLE feedback_applied (
    alpha_id   TEXT PRIMARY KEY,
    os_ratio   REAL,
    applied_at TEXT NOT NULL
);
