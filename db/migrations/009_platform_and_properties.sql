-- Platform knowledge (read-only GETs) and alpha properties written by the agent.

-- Learn section pages (GET /tutorials, GET /tutorial-pages/<id>), HTML converted to text.
CREATE TABLE IF NOT EXISTS platform_docs (
    page_id        TEXT PRIMARY KEY,
    tutorial_id    TEXT,
    category       TEXT,
    section        TEXT,                 -- tutorial title, e.g. "Advanced Topics"
    title          TEXT,
    last_modified  TEXT,
    text           TEXT NOT NULL,        -- plain text used by retrieval
    raw_json       TEXT,
    first_seen_at  TEXT NOT NULL,
    last_synced_at TEXT NOT NULL
);

-- Notifications and announcements (GET /users/self/messages).
CREATE TABLE IF NOT EXISTS platform_messages (
    message_id     TEXT PRIMARY KEY,
    type           TEXT,                 -- ANNOUNCEMENT | NOTIFICATION | ...
    title          TEXT,
    text           TEXT,                 -- description as plain text
    date_created   TEXT,
    is_read        INTEGER,
    raw_json       TEXT,
    first_seen_at  TEXT NOT NULL,
    last_synced_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_date ON platform_messages(date_created);

-- Pyramids: multiplier and your alpha count per region x delay x category (one snapshot per day).
CREATE TABLE IF NOT EXISTS pyramids (
    snapshot_date  TEXT NOT NULL,
    region         TEXT NOT NULL,
    delay          INTEGER NOT NULL,
    category_id    TEXT NOT NULL,
    category_name  TEXT,
    multiplier     REAL,
    alpha_count    INTEGER,
    first_seen_at  TEXT NOT NULL,
    last_synced_at TEXT NOT NULL,
    PRIMARY KEY (snapshot_date, region, delay, category_id)
);

-- Consultant leaderboard, daily activity counts and competitions, kept as raw snapshots.
CREATE TABLE IF NOT EXISTS platform_snapshots (
    kind           TEXT NOT NULL,        -- consultant | simulations | submissions | competitions
    snapshot_date  TEXT NOT NULL,
    raw_json       TEXT NOT NULL,
    first_seen_at  TEXT NOT NULL,
    last_synced_at TEXT NOT NULL,
    PRIMARY KEY (kind, snapshot_date)
);

-- Agent candidates: retries of batches that failed as a whole, free simulations, properties.
ALTER TABLE agent_candidates ADD COLUMN retries INTEGER NOT NULL DEFAULT 0;
ALTER TABLE agent_candidates ADD COLUMN batch_cap INTEGER;                -- max multi-simulation size on retry
ALTER TABLE agent_candidates ADD COLUMN free INTEGER NOT NULL DEFAULT 0;  -- only Alphas = 0 fields: not in the quota
ALTER TABLE agent_candidates ADD COLUMN description TEXT;                 -- Idea / Rationale text for the alpha
ALTER TABLE agent_candidates ADD COLUMN props_status TEXT;                -- NULL | pending | done | failed
CREATE INDEX IF NOT EXISTS idx_cand_props ON agent_candidates(props_status);
