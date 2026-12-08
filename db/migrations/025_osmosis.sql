-- 025: the Osmosis lab (docs/osmosis.md). Osmosis is my personal combo of submitted alphas: I give points to
-- alphas inside a scope (region x delay), and the platform trades that mix. The lab reads my submitted alphas,
-- measures them, and suggests which alphas get points and how many. It changes nothing on the platform unless
-- I press the apply button of a suggestion and confirm it.

ALTER TABLE alphas ADD COLUMN osmosis_points INTEGER;      -- the alpha's points on the platform, as last read

CREATE TABLE IF NOT EXISTS osmosis_runs (
    run_id         INTEGER PRIMARY KEY,
    kind           TEXT NOT NULL DEFAULT 'suggest',   -- suggest (one scope) | refresh (read my points in every scope)
    region         TEXT,
    delay          INTEGER,
    status         TEXT NOT NULL,                     -- requested | loading | judging | done | failed
    requested_at   TEXT NOT NULL,
    started_at     TEXT,
    measured_at    TEXT,                              -- the numbers are in; the rules have made their allocation
    finished_at    TEXT,
    pool           INTEGER,                           -- submitted alphas in the scope
    measured       INTEGER,                           -- of them: compared with each other (daily PnL read)
    alphas_json    TEXT,                              -- one entry per measured alpha: numbers, idea group, points, why
    rule_json      TEXT,                              -- the allocation by the rules: {alpha_id: points}
    llm_json       TEXT,                              -- what the LLM answered, and who answered
    final_json     TEXT,                              -- the suggestion: {alpha_id: points}; it adds up to the scope's points
    portfolio_json TEXT,                              -- now / rules / suggestion side by side: Sharpe estimate, spread, shares
    summary        TEXT,                              -- one line
    note           TEXT,                              -- why it failed, or what it waits for
    apply_status   TEXT,                              -- NULL | requested | applying | applied | failed
    apply_at       TEXT,
    apply_json     TEXT                               -- what was changed on the platform: before, target, every step
);

CREATE INDEX IF NOT EXISTS idx_osmosis_runs_status ON osmosis_runs(status);
CREATE INDEX IF NOT EXISTS idx_osmosis_runs_scope ON osmosis_runs(region, delay);
CREATE INDEX IF NOT EXISTS idx_alphas_osmosis ON alphas(region, delay) WHERE osmosis_points IS NOT NULL;
