-- 019: fix candidates are looked up by the candidate they repair (region playbooks), neighbours by their finalist.
CREATE INDEX IF NOT EXISTS idx_cand_parent ON agent_candidates(parent_id);
