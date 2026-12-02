-- Raw telemetry (5-minute machine-level samples)
CREATE TABLE IF NOT EXISTS raw_metrics (
    machine_id   BIGINT      NOT NULL,
    ts           TIMESTAMPTZ NOT NULL,
    cpu_util     DOUBLE PRECISION,   -- CPU usage / machine CPU capacity (0..1+)
    mem_util     DOUBLE PRECISION,   -- canonical memory usage / capacity
    mem_alloc    DOUBLE PRECISION,   -- assigned (requested) memory / capacity
    tasks        INTEGER,
    PRIMARY KEY (machine_id, ts)
);

CREATE TABLE IF NOT EXISTS machines (
    machine_id BIGINT PRIMARY KEY,
    cpu_cap    DOUBLE PRECISION,
    mem_cap    DOUBLE PRECISION,
    platform   TEXT
);

-- Every pipeline execution is versioned so dashboards always read one consistent run
CREATE TABLE IF NOT EXISTS model_runs (
    run_id      BIGSERIAL PRIMARY KEY,
    started_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at TIMESTAMPTZ,
    status      TEXT NOT NULL DEFAULT 'running',
    params      JSONB
);

CREATE TABLE IF NOT EXISTS model_metrics (
    run_id   BIGINT REFERENCES model_runs(run_id) ON DELETE CASCADE,
    task     TEXT NOT NULL,      -- forecast | anomaly
    model    TEXT NOT NULL,
    metric   TEXT NOT NULL,      -- MAE, MAPE, precision, ...
    value    DOUBLE PRECISION,
    PRIMARY KEY (run_id, task, model, metric)
);

-- Pre-computed hourly forecasts (served to dashboard/API)
CREATE TABLE IF NOT EXISTS forecasts (
    run_id     BIGINT REFERENCES model_runs(run_id) ON DELETE CASCADE,
    machine_id BIGINT NOT NULL,
    metric     TEXT NOT NULL,
    ts         TIMESTAMPTZ NOT NULL,
    yhat       DOUBLE PRECISION,
    yhat_lower DOUBLE PRECISION,
    yhat_upper DOUBLE PRECISION,
    model      TEXT NOT NULL,
    PRIMARY KEY (run_id, machine_id, metric, ts)
);

CREATE TABLE IF NOT EXISTS anomalies (
    run_id     BIGINT REFERENCES model_runs(run_id) ON DELETE CASCADE,
    machine_id BIGINT NOT NULL,
    metric     TEXT NOT NULL,
    ts         TIMESTAMPTZ NOT NULL,          -- event start
    ts_end     TIMESTAMPTZ NOT NULL,          -- event end
    value      DOUBLE PRECISION,              -- value at peak score
    score      DOUBLE PRECISION,
    detector   TEXT NOT NULL,
    PRIMARY KEY (run_id, machine_id, metric, ts, detector)
);

CREATE TABLE IF NOT EXISTS capacity_advice (
    run_id              BIGINT REFERENCES model_runs(run_id) ON DELETE CASCADE,
    machine_id          BIGINT NOT NULL,
    cpu_p95_now         DOUBLE PRECISION,
    cpu_p95_forecast    DOUBLE PRECISION,
    growth_per_day      DOUBLE PRECISION,
    days_to_threshold   DOUBLE PRECISION,  -- NULL = not reached in horizon
    mem_alloc_ratio     DOUBLE PRECISION,  -- requested / actually used memory
    recommendation      TEXT NOT NULL,     -- scale_up | watch | rightsize | ok
    reason              TEXT,
    PRIMARY KEY (run_id, machine_id)
);

-- added later: classifier probability next to the rule-based recommendation
ALTER TABLE capacity_advice ADD COLUMN IF NOT EXISTS breach_prob_7d DOUBLE PRECISION;

CREATE OR REPLACE VIEW latest_run AS
SELECT max(run_id) AS run_id FROM model_runs WHERE status = 'success';
