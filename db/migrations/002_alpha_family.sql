-- 002_alpha_family: region-agnostic alphas come as RA_PARENT (with `children` ids) and
-- RA_CHILD (with a `parent` id). Filled by the parser; run `vault reparse submitted` to backfill.

ALTER TABLE alphas ADD COLUMN parent_id TEXT;
ALTER TABLE alphas ADD COLUMN children_json TEXT;
CREATE INDEX idx_alphas_parent ON alphas(parent_id);
