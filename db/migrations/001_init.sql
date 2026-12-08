-- 001_init: core tables. Timestamps are UTC ISO-8601 text. Every entity table keeps the
-- original response (raw_json, or raw_ref = "<raw file>#<index>" for large tables) plus
-- first_seen_at / last_synced_at. All writes are upserts.

CREATE TABLE sync_state (
    job             TEXT PRIMARY KEY,
    status          TEXT NOT NULL,          -- running | done | failed | interrupted
    cursor_json     TEXT,                   -- resume point; NULL when the last run finished
    last_success_at TEXT,
    updated_at      TEXT NOT NULL
);

CREATE TABLE extraction_runs (
    run_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    job           TEXT NOT NULL,
    started_at    TEXT NOT NULL,
    finished_at   TEXT,
    status        TEXT NOT NULL,            -- running | done | failed | interrupted
    requests      INTEGER NOT NULL DEFAULT 0,
    rows_fetched  INTEGER NOT NULL DEFAULT 0,
    rows_upserted INTEGER NOT NULL DEFAULT 0,
    error         TEXT
);
CREATE INDEX idx_runs_job ON extraction_runs(job, started_at);

CREATE TABLE settings_options (
    option          TEXT NOT NULL,
    instrument_type TEXT NOT NULL DEFAULT '',   -- '' when the option is not nested by it
    region          TEXT NOT NULL DEFAULT '',
    value           TEXT NOT NULL DEFAULT '',   -- '' for range / boolean / string options
    label           TEXT,
    kind            TEXT NOT NULL,              -- choice | integer | float | boolean | string
    min_value       TEXT,
    max_value       TEXT,
    default_value   TEXT,
    raw_json        TEXT NOT NULL,
    first_seen_at   TEXT NOT NULL,
    last_synced_at  TEXT NOT NULL,
    PRIMARY KEY (option, instrument_type, region, value)
);

CREATE TABLE operators (
    name           TEXT PRIMARY KEY,
    category       TEXT,
    scope_json     TEXT,
    definition     TEXT,
    description    TEXT,
    documentation  TEXT,
    level          TEXT,
    raw_json       TEXT NOT NULL,
    first_seen_at  TEXT NOT NULL,
    last_synced_at TEXT NOT NULL
);

CREATE TABLE datasets (
    dataset_id           TEXT NOT NULL,
    instrument_type      TEXT NOT NULL,
    region               TEXT NOT NULL,
    delay                INTEGER NOT NULL,
    universe             TEXT NOT NULL,
    name                 TEXT,
    description          TEXT,
    category_id          TEXT,
    category_name        TEXT,
    subcategory_id       TEXT,
    subcategory_name     TEXT,
    coverage             REAL,
    date_coverage        REAL,
    value_score          REAL,
    user_count           INTEGER,
    alpha_count          INTEGER,
    field_count          INTEGER,
    pyramid_multiplier   REAL,
    date_updated         TEXT,
    themes_json          TEXT,
    research_papers_json TEXT,
    raw_json             TEXT NOT NULL,
    first_seen_at        TEXT NOT NULL,
    last_synced_at       TEXT NOT NULL,
    PRIMARY KEY (dataset_id, instrument_type, region, delay, universe)
);

CREATE TABLE datafields (
    field_id           TEXT NOT NULL,
    instrument_type    TEXT NOT NULL,
    region             TEXT NOT NULL,
    delay              INTEGER NOT NULL,
    universe           TEXT NOT NULL,
    dataset_id         TEXT,
    dataset_name       TEXT,
    type               TEXT,
    description        TEXT,
    category_id        TEXT,
    subcategory_id     TEXT,
    coverage           REAL,
    date_coverage      REAL,
    user_count         INTEGER,
    alpha_count        INTEGER,
    pyramid_multiplier REAL,
    date_created       TEXT,
    themes_json        TEXT,
    raw_ref            TEXT,
    first_seen_at      TEXT NOT NULL,
    last_synced_at     TEXT NOT NULL,
    PRIMARY KEY (field_id, instrument_type, region, delay, universe)
);
CREATE INDEX idx_datafields_dataset ON datafields(dataset_id);
CREATE INDEX idx_datafields_type ON datafields(type);

CREATE TABLE alphas (
    alpha_id             TEXT PRIMARY KEY,
    type                 TEXT,
    status               TEXT,
    stage                TEXT,
    grade                TEXT,
    origin               TEXT,
    author               TEXT,
    name                 TEXT,
    category             TEXT,
    color                TEXT,
    favorite             INTEGER,
    hidden               INTEGER,
    tags_json            TEXT,
    classifications_json TEXT,
    date_created         TEXT,
    date_modified        TEXT,
    date_submitted       TEXT,
    -- settings
    instrument_type      TEXT,
    region               TEXT,
    universe             TEXT,
    delay                INTEGER,
    decay                INTEGER,
    neutralization       TEXT,
    truncation           REAL,
    pasteurization       TEXT,
    unit_handling        TEXT,
    nan_handling         TEXT,
    max_trade            TEXT,
    max_position         TEXT,
    language             TEXT,
    visualization        INTEGER,
    test_period          TEXT,
    start_date           TEXT,
    end_date             TEXT,
    simulation_mode      TEXT,
    selection_handling   TEXT,
    selection_limit      INTEGER,
    -- code
    regular_code         TEXT,
    combo_code           TEXT,
    selection_code       TEXT,
    description          TEXT,
    operator_count       INTEGER,
    -- headline stats
    is_sharpe            REAL,
    is_fitness           REAL,
    is_turnover          REAL,
    is_returns           REAL,
    is_drawdown          REAL,
    is_margin            REAL,
    is_pnl               REAL,
    is_book_size         REAL,
    is_long_count        INTEGER,
    is_short_count       INTEGER,
    is_self_correlation  REAL,
    is_prod_correlation  REAL,
    test_sharpe          REAL,
    test_fitness         REAL,
    os_start_date        TEXT,
    os_is_sharpe_ratio   REAL,
    os_pre_close_sharpe_ratio REAL,
    raw_ref              TEXT,
    first_seen_at        TEXT NOT NULL,
    last_synced_at       TEXT NOT NULL
);
CREATE INDEX idx_alphas_status ON alphas(status);
CREATE INDEX idx_alphas_region_delay ON alphas(region, delay);
CREATE INDEX idx_alphas_created ON alphas(date_created);
CREATE INDEX idx_alphas_modified ON alphas(date_modified);
CREATE INDEX idx_alphas_sharpe ON alphas(is_sharpe);
CREATE INDEX idx_alphas_fitness ON alphas(is_fitness);

CREATE TABLE alpha_stats (
    alpha_id     TEXT NOT NULL REFERENCES alphas(alpha_id) ON DELETE CASCADE,
    period       TEXT NOT NULL,     -- IS | TRAIN | TEST
    subset       TEXT NOT NULL,     -- all | glbAmer | glbApac | glbEmea | investabilityConstrained | ...
    pnl          REAL,
    book_size    REAL,
    long_count   INTEGER,
    short_count  INTEGER,
    turnover     REAL,
    returns      REAL,
    drawdown     REAL,
    margin       REAL,
    sharpe       REAL,
    fitness      REAL,
    start_date   TEXT,
    PRIMARY KEY (alpha_id, period, subset)
);

CREATE TABLE alpha_checks (
    alpha_id    TEXT NOT NULL REFERENCES alphas(alpha_id) ON DELETE CASCADE,
    phase       TEXT NOT NULL,      -- IS | OS
    name        TEXT NOT NULL,
    result      TEXT,
    limit_value REAL,
    value       REAL,
    raw_json    TEXT NOT NULL,
    PRIMARY KEY (alpha_id, phase, name)
);
CREATE INDEX idx_alpha_checks_name ON alpha_checks(name, result);

CREATE TABLE diversity_snapshots (
    snapshot_date      TEXT NOT NULL,
    region             TEXT NOT NULL,
    delay              INTEGER NOT NULL,
    data_category_id   TEXT NOT NULL,
    data_category_name TEXT,
    alpha_count        INTEGER,
    diversity_check    TEXT,
    diversity_limit    REAL,
    raw_json           TEXT NOT NULL,
    first_seen_at      TEXT NOT NULL,
    last_synced_at     TEXT NOT NULL,
    PRIMARY KEY (snapshot_date, region, delay, data_category_id)
);
