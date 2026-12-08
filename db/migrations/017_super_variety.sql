-- 017: SuperAlpha lab variety. A combo that gave the same result as another combo on the same selection
-- and settings weighs the alphas the same way: it points at that combo here and is not drawn again.
ALTER TABLE super_combos ADD COLUMN twin_of INTEGER;
