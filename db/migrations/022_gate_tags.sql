-- 022: tags for alphas that pass a region's gates (docs/agent.md, "Max trade choice and the ASI_PASS tag").

-- The tags the agent last set on the alpha with PATCH /alphas/<id> (comma-separated). NULL = set before this
-- column existed, or not set yet.
ALTER TABLE agent_candidates ADD COLUMN tags_set TEXT;
