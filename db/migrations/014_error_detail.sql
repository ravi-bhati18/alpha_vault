-- The full response BRAIN gave for a failed simulation (compact JSON), so "simulation status FAIL" with no
-- message can still be explained.
ALTER TABLE agent_candidates ADD COLUMN error_detail TEXT;
ALTER TABLE super_candidates ADD COLUMN error_detail TEXT;
