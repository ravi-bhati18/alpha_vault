-- SuperAlpha lab: selection expressions (counted with GET /simulations/super-selection), combo
-- expressions, and the super alphas simulated from them.

-- One selection expression for one region / delay / handling. `count` is what the platform said it
-- selects with selection limit 999 (after the 8,000-operator cap); `ids_json` the selected alpha ids.
CREATE TABLE IF NOT EXISTS super_selections (
    sel_id        INTEGER PRIMARY KEY,
    region        TEXT NOT NULL,
    delay         INTEGER NOT NULL,
    handling      TEXT NOT NULL DEFAULT 'POSITIVE',
    expression    TEXT NOT NULL,
    expr_key      TEXT NOT NULL,                -- whitespace-free expression, for de-duplication
    source        TEXT NOT NULL,                -- llm | template | mutation | history | manual
    parent_id     INTEGER,
    rationale     TEXT,
    status        TEXT NOT NULL DEFAULT 'new',  -- new | counted | passed | too_few | too_many | duplicate | error
    count         INTEGER,
    message       TEXT,                         -- platform note, e.g. "Selection limited to 7998 operator count"
    error         TEXT,
    ids_json      TEXT,
    overlap       REAL,                         -- highest Jaccard overlap with an earlier passed selection
    overlap_with  INTEGER,
    priority      REAL NOT NULL DEFAULT 0,
    best_score    REAL,
    best_cand     INTEGER,
    sims          INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT NOT NULL,
    counted_at    TEXT,
    UNIQUE (region, delay, handling, expr_key)
);
CREATE INDEX IF NOT EXISTS idx_supsel_status ON super_selections(status, priority);

-- Combo expressions: how the selected alphas are weighted each day.
CREATE TABLE IF NOT EXISTS super_combos (
    combo_id      INTEGER PRIMARY KEY,
    expression    TEXT NOT NULL,
    expr_key      TEXT NOT NULL UNIQUE,
    source        TEXT NOT NULL,                -- builtin | history | llm | mutation
    rationale     TEXT,
    enabled       INTEGER NOT NULL DEFAULT 1,
    errors        INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT NOT NULL
);

-- Super alphas the lab simulates: one selection x one combo x one settings profile.
CREATE TABLE IF NOT EXISTS super_candidates (
    cand_id       INTEGER PRIMARY KEY,
    sel_id        INTEGER NOT NULL,
    combo_id      INTEGER NOT NULL,
    region        TEXT NOT NULL,
    delay         INTEGER NOT NULL,
    universe      TEXT NOT NULL,
    settings_json TEXT NOT NULL,
    sig           TEXT NOT NULL UNIQUE,
    stage         TEXT NOT NULL,                -- explore | refine | combo
    priority      REAL NOT NULL DEFAULT 0,
    status        TEXT NOT NULL DEFAULT 'queued', -- queued | running | done | failed | cancelled
    sim_day       TEXT,
    submitted_at  TEXT,
    finished_at   TEXT,
    alpha_id      TEXT,
    sharpe        REAL,
    fitness       REAL,
    turnover      REAL,
    returns       REAL,
    drawdown      REAL,
    margin        REAL,
    test_sharpe   REAL,
    selected      INTEGER,                      -- alphas the simulation really combined
    score         REAL,                         -- quality before correlation (1.0 = at the platform limits)
    final_score   REAL,                         -- after the correlation penalty, once checked
    fails         TEXT,
    warnings      TEXT,
    self_corr     REAL,
    prod_corr     REAL,
    check_status  TEXT,                         -- NULL | pending | done | failed
    check_tries   INTEGER NOT NULL DEFAULT 0,
    verdict       TEXT,                         -- weak | good | ready | correlated | check_failed
    error         TEXT,
    retries       INTEGER NOT NULL DEFAULT 0,
    props_status  TEXT,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_supcand_status ON super_candidates(status, priority);
CREATE INDEX IF NOT EXISTS idx_supcand_day ON super_candidates(sim_day);
CREATE INDEX IF NOT EXISTS idx_supcand_score ON super_candidates(final_score);

-- Super simulations in flight, so a restarted agent picks them up again.
CREATE TABLE IF NOT EXISTS super_sims (
    location      TEXT PRIMARY KEY,
    cand_ids_json TEXT NOT NULL,
    posted_at     TEXT NOT NULL
);
