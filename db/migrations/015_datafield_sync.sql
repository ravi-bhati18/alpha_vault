-- 015: fast data-field sync.
--
-- The field list of a dataset is the same in every universe of a region / delay (checked on 1.5M rows:
-- description, type, dataset and creation date never differ). So a dataset is downloaded for ONE universe
-- and the other universes are filled from that download, and a dataset is downloaded again only when its
-- field count or update date changed. These columns remember what was downloaded.

ALTER TABLE datasets ADD COLUMN fields_synced_count INTEGER;     -- field_count when its fields were last synced
ALTER TABLE datasets ADD COLUMN fields_synced_updated TEXT;      -- date_updated at that time
ALTER TABLE datasets ADD COLUMN fields_synced_at TEXT;

-- Coverage, user / alpha counts, pyramid multiplier and themes can differ per universe (coverage does for
-- 9 % of fields). A row filled from another universe says so here; NULL = downloaded for this universe.
ALTER TABLE datafields ADD COLUMN stats_from TEXT;

-- Everything already downloaded counts as synced.
UPDATE datasets SET fields_synced_count = field_count, fields_synced_updated = date_updated, fields_synced_at = last_synced_at
WHERE field_count > 0 AND field_count <= (
    SELECT COUNT(*) FROM datafields f
    WHERE f.region = datasets.region AND f.delay = datasets.delay AND f.universe = datasets.universe
      AND f.dataset_id = datasets.dataset_id AND f.instrument_type = datasets.instrument_type);
