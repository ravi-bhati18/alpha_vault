-- Self-correlation checks (GET /alphas/<id>/correlations/self), one alpha at a time for the whole agent.
CREATE TABLE IF NOT EXISTS alpha_corr (
    alpha_id      TEXT PRIMARY KEY,
    source        TEXT NOT NULL,              -- manual | focus | agent | lab
    status        TEXT NOT NULL,              -- requested | running | done | failed
    self_max      REAL,                       -- highest correlation with your submitted alphas (SuperAlphas: same-region SuperAlphas)
    top_json      TEXT,                       -- [[alpha_id, correlation], ...] most correlated first
    requested_at  TEXT NOT NULL,
    checked_at    TEXT,
    seconds       REAL                        -- how long BRAIN took
);
CREATE INDEX IF NOT EXISTS idx_alpha_corr_status ON alpha_corr(status, requested_at);
