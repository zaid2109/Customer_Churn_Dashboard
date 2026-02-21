-- PostgreSQL init script for Customer Churn Prediction
-- Mounted by docker-compose.yml at /docker-entrypoint-initdb.d/init-db.sql

CREATE TABLE IF NOT EXISTS churn_predictions (
    id BIGSERIAL PRIMARY KEY,
    customer_id TEXT,
    churn_probability DOUBLE PRECISION,
    churn_prediction INTEGER,
    risk_level TEXT,
    request_id TEXT,
    input_payload JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_churn_predictions_customer_id
    ON churn_predictions (customer_id);

CREATE INDEX IF NOT EXISTS idx_churn_predictions_created_at
    ON churn_predictions (created_at);

