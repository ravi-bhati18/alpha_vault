-- 006: direct lookup of one field in one target. Without it SQLite picks the (region, delay,
-- universe, dataset) index for "this field in this region" and scans tens of thousands of rows
-- per lookup, which made `vault analyze` and agent start-up take minutes.

CREATE INDEX idx_datafields_field ON datafields(field_id, region, delay, universe);
