-- 003_analysis: what each alpha's expression uses, rebuilt by `vault analyze` (local only).
-- part = regular | combo | selection. Combo/selection candidates are mostly alpha-level
-- properties (self_correlation, ...), not data fields; usage views use part = 'regular'.
--
-- Caution for interpretation: the local alphas table is a selection (newest N, IS sharpe filter,
-- submitted), not every simulation, so averages here are biased toward good alphas.

CREATE TABLE alpha_analysis (
    alpha_id    TEXT PRIMARY KEY REFERENCES alphas(alpha_id) ON DELETE CASCADE,
    parsed_at   TEXT NOT NULL,
    statements  INTEGER,
    n_fields    INTEGER,
    n_operators INTEGER,
    errors      TEXT
);

CREATE TABLE alpha_datafields (
    alpha_id    TEXT NOT NULL REFERENCES alphas(alpha_id) ON DELETE CASCADE,
    part        TEXT NOT NULL,
    field_id    TEXT NOT NULL,
    occurrences INTEGER NOT NULL,
    region      TEXT,
    delay       INTEGER,
    dataset_id  TEXT,          -- NULL until matched against datafields
    field_type  TEXT,
    PRIMARY KEY (alpha_id, part, field_id)
);
CREATE INDEX idx_alpha_datafields_field ON alpha_datafields(field_id, region, delay);
CREATE INDEX idx_alpha_datafields_dataset ON alpha_datafields(dataset_id);

CREATE TABLE alpha_operators (
    alpha_id    TEXT NOT NULL REFERENCES alphas(alpha_id) ON DELETE CASCADE,
    part        TEXT NOT NULL,
    operator    TEXT NOT NULL,
    kind        TEXT NOT NULL,  -- call | infix
    occurrences INTEGER NOT NULL,
    PRIMARY KEY (alpha_id, part, operator)
);
CREATE INDEX idx_alpha_operators_op ON alpha_operators(operator);

CREATE TABLE alpha_params (
    alpha_id    TEXT NOT NULL REFERENCES alphas(alpha_id) ON DELETE CASCADE,
    part        TEXT NOT NULL,
    operator    TEXT NOT NULL,  -- '' when the literal is outside any call
    arg         TEXT NOT NULL,  -- position ("0", "1", ...) or keyword name
    value       TEXT NOT NULL,
    occurrences INTEGER NOT NULL,
    PRIMARY KEY (alpha_id, part, operator, arg, value)
);
CREATE INDEX idx_alpha_params_op ON alpha_params(operator, arg);

-- Per data field and region/delay: how often used and how those alphas performed.
CREATE VIEW v_field_usage AS
SELECT af.field_id, af.region, af.delay, af.dataset_id, af.field_type,
       COUNT(*)                              AS alphas,
       SUM(a.date_submitted IS NOT NULL)     AS submitted,
       ROUND(AVG(a.is_sharpe), 3)            AS avg_is_sharpe,
       MAX(a.is_sharpe)                      AS max_is_sharpe,
       ROUND(AVG(a.is_fitness), 3)           AS avg_is_fitness,
       ROUND(AVG(a.is_turnover), 4)          AS avg_is_turnover,
       MAX(a.date_created)                   AS last_used
FROM alpha_datafields af JOIN alphas a USING (alpha_id)
WHERE af.part = 'regular'
GROUP BY af.field_id, af.region, af.delay;

CREATE VIEW v_dataset_usage AS
SELECT af.dataset_id, af.region, af.delay,
       COUNT(DISTINCT af.alpha_id)                                         AS alphas,
       COUNT(DISTINCT CASE WHEN a.date_submitted IS NOT NULL THEN a.alpha_id END) AS submitted,
       COUNT(DISTINCT af.field_id)                                         AS fields_used,
       ROUND(AVG(a.is_sharpe), 3)                                          AS avg_is_sharpe,
       MAX(a.is_sharpe)                                                    AS max_is_sharpe
FROM alpha_datafields af JOIN alphas a USING (alpha_id)
WHERE af.part = 'regular' AND af.dataset_id IS NOT NULL
GROUP BY af.dataset_id, af.region, af.delay;

CREATE VIEW v_operator_usage AS
SELECT ao.operator, ao.kind,
       EXISTS (SELECT 1 FROM operators o WHERE o.name = ao.operator) AS known,
       COUNT(*)                          AS alphas,
       SUM(a.date_submitted IS NOT NULL) AS submitted,
       ROUND(AVG(a.is_sharpe), 3)        AS avg_is_sharpe,
       ROUND(AVG(a.is_fitness), 3)       AS avg_is_fitness
FROM alpha_operators ao JOIN alphas a USING (alpha_id)
WHERE ao.part = 'regular'
GROUP BY ao.operator, ao.kind;

-- Data fields available in a region/delay that none of the local alphas use there.
CREATE VIEW v_unused_fields AS
SELECT f.field_id, f.region, f.delay, f.dataset_id, f.type,
       MAX(f.coverage)   AS max_coverage,
       MAX(f.user_count) AS max_user_count,
       MAX(f.alpha_count) AS max_alpha_count,
       COUNT(*)          AS universes
FROM datafields f
WHERE NOT EXISTS (SELECT 1 FROM alpha_datafields af
                  WHERE af.field_id = f.field_id AND af.region = f.region AND af.delay = f.delay)
GROUP BY f.field_id, f.region, f.delay;
