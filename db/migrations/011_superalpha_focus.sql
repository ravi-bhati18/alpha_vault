-- SuperAlpha focus: narrow research on one signal to bring its correlation down.

CREATE TABLE IF NOT EXISTS super_focus (
    focus_id      INTEGER PRIMARY KEY,
    seed_cand     INTEGER NOT NULL,            -- super_candidates row the focus started from
    parent_cand   INTEGER NOT NULL,            -- current best; the next round varies this one
    target_corr   REAL NOT NULL,               -- stop when max(self, prod correlation) <= this
    min_keep      REAL NOT NULL,               -- a variant must keep this share of the seed's sharpe
    status        TEXT NOT NULL DEFAULT 'running', -- running | done | stopped
    phase         TEXT NOT NULL DEFAULT 'measure', -- measure | diagnose | waiting
    round         INTEGER NOT NULL DEFAULT 0,
    max_rounds    INTEGER NOT NULL,
    state_json    TEXT,                        -- diagnosis: correlated SuperAlphas, shared components, notes
    note          TEXT,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);

ALTER TABLE super_candidates ADD COLUMN focus_id INTEGER;
ALTER TABLE super_candidates ADD COLUMN focus_round INTEGER;
ALTER TABLE super_candidates ADD COLUMN change_note TEXT;
ALTER TABLE super_candidates ADD COLUMN corr_status TEXT;      -- NULL | pending | done | failed
ALTER TABLE super_candidates ADD COLUMN corr_top_json TEXT;    -- [[alpha_id, correlation], ...] from correlations/self
ALTER TABLE super_selections ADD COLUMN focus_id INTEGER;
CREATE INDEX IF NOT EXISTS idx_supcand_focus ON super_candidates(focus_id, focus_round);
