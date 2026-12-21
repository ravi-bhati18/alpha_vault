-- 028: BRAIN's "Underutilized" flag of a data field.
--
-- GET /data-fields gives `underutilized: true / false` with every field (the Underutilized checkbox of the Data
-- page). The platform's announcement of 2026-12-09: a simulation that uses only underutilized data fields and the
-- PV1 support fields does not count toward the daily limit; the theme announced on 2026-12-20 asks for them.
-- NULL = this row was not downloaded since the flag exists: the next sync of the data fields fills it.

ALTER TABLE datafields ADD COLUMN underutilized INTEGER;

CREATE INDEX IF NOT EXISTS idx_datafields_underutilized ON datafields(region, delay, universe, dataset_id) WHERE underutilized = 1;
