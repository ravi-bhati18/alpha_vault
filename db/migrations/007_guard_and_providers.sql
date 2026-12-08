-- 007: overfitting guard, lesson evidence counters, more than one LLM provider.

ALTER TABLE agent_candidates ADD COLUMN train_sharpe REAL;    -- first part of the in-sample window
ALTER TABLE agent_candidates ADD COLUMN test_sharpe REAL;     -- held-out last part (the test period setting)
ALTER TABLE agent_candidates ADD COLUMN dsr REAL;             -- deflated-Sharpe probability (multiple-testing haircut)
ALTER TABLE agent_candidates ADD COLUMN exp_retention REAL;   -- expected OS / IS sharpe ratio, from your submitted alphas
ALTER TABLE agent_candidates ADD COLUMN guard_json TEXT;      -- what each guard check found

UPDATE agent_candidates SET
    train_sharpe = (SELECT s.sharpe FROM alpha_stats s WHERE s.alpha_id = agent_candidates.alpha_id
                    AND s.period = 'TRAIN' AND s.subset = 'all'),
    test_sharpe = (SELECT s.sharpe FROM alpha_stats s WHERE s.alpha_id = agent_candidates.alpha_id
                   AND s.period = 'TEST' AND s.subset = 'all')
WHERE alpha_id IS NOT NULL;

ALTER TABLE lessons ADD COLUMN support INTEGER NOT NULL DEFAULT 0;   -- later sessions that agreed
ALTER TABLE lessons ADD COLUMN contra INTEGER NOT NULL DEFAULT 0;    -- later sessions that disagreed
ALTER TABLE lessons ADD COLUMN retired INTEGER NOT NULL DEFAULT 0;   -- contradicted too often: no longer shown

ALTER TABLE llm_calls ADD COLUMN provider TEXT;
ALTER TABLE research_sessions ADD COLUMN planner TEXT;        -- provider that wrote the plan, or 'playbook'
