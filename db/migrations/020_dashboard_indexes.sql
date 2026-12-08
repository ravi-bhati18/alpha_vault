-- Dashboard speed. The Research, SuperAlpha and Ideas tabs counted my alphas by scanning the whole (wide) alphas
-- and candidates tables on every visit: 1.5 to 4 seconds a tab. These indexes hold just the columns those counts
-- read, so the same queries are answered from the index.

-- "my alphas by region / delay / universe", "by neutralization", SuperAlpha history
CREATE INDEX IF NOT EXISTS idx_alphas_type_target
    ON alphas(type, region, delay, universe, neutralization, status, is_sharpe);

-- submitted alphas per region
CREATE INDEX IF NOT EXISTS idx_alphas_submitted_region ON alphas(region) WHERE date_submitted IS NOT NULL;

-- alphas with an out-of-sample result (the guard's retention book)
CREATE INDEX IF NOT EXISTS idx_alphas_os ON alphas(alpha_id) WHERE os_is_sharpe_ratio IS NOT NULL;

-- track record per idea (Ideas tab)
CREATE INDEX IF NOT EXISTS idx_cand_idea ON agent_candidates(idea_id, status, verdict, score);
