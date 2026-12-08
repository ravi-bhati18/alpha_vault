-- 018: region playbooks (knowledge/regions/<REGION>.yaml). Where a simulated candidate stands on its region's
-- gates, read from the simulation's own checks: share of Sharpe / returns kept on the robust universe, the
-- Japan Sharpe, what still blocks, the Power Pool operator and field counts.
ALTER TABLE agent_candidates ADD COLUMN region_json TEXT;
