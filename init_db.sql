-- Enable UUID extension
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ==================== TENANTS ====================
CREATE TABLE tenants (
    id SERIAL PRIMARY KEY,
    tenant_id UUID UNIQUE DEFAULT uuid_generate_v4(),
    name VARCHAR(100) NOT NULL,
    organization_type VARCHAR(50) NOT NULL, -- 'hospital', 'defense', 'municipality', 'research'
    tier VARCHAR(20) DEFAULT 'standard', -- 'standard', 'premium', 'enterprise'
    status VARCHAR(20) DEFAULT 'active',
    settings JSONB DEFAULT '{}',
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- ==================== USERS ====================
CREATE TABLE users (
    id SERIAL PRIMARY KEY,
    user_id UUID UNIQUE DEFAULT uuid_generate_v4(),
    tenant_id INTEGER NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    email VARCHAR(255) NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    full_name VARCHAR(100) NOT NULL,
    role VARCHAR(30) NOT NULL, -- 'admin', 'researcher', 'reviewer', 'viewer'
    status VARCHAR(20) DEFAULT 'active',
    created_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(tenant_id, email)
);

-- ==================== MODELS REGISTRY ====================
CREATE TABLE model_registry (
    id SERIAL PRIMARY KEY,
    model_id VARCHAR(100) NOT NULL,
    model_version VARCHAR(20) NOT NULL,
    tenant_id INTEGER NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    model_name VARCHAR(100) NOT NULL,
    model_type VARCHAR(50) NOT NULL, -- 'classification', 'detection', 'segmentation', 'nlp'
    description TEXT,
    input_schema JSONB,  -- Expected input format
    output_schema JSONB, -- Expected output format
    endpoint_url VARCHAR(500), -- Where the model is deployed
    is_production BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(model_id, model_version)
);

-- ==================== PREDICTIONS ====================
CREATE TABLE predictions (
    id BIGSERIAL PRIMARY KEY,
    prediction_id UUID UNIQUE DEFAULT uuid_generate_v4(),
    tenant_id INTEGER NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    model_id VARCHAR(100) NOT NULL,
    model_version VARCHAR(20) NOT NULL,
    input_hash VARCHAR(64) NOT NULL,  -- SHA256 of normalized input
    input_data JSONB,  -- Original input (optional, can be large)
    output_data JSONB NOT NULL,
    confidence FLOAT NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
    latency_ms FLOAT NOT NULL,
    status VARCHAR(20) DEFAULT 'success', -- 'success', 'failed', 'timeout'
    error_message TEXT,
    metadata JSONB DEFAULT '{}',
    user_id INTEGER REFERENCES users(id), -- Who requested prediction (if applicable)
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Partition by month for better performance (PostgreSQL 10+)
-- Create indexes for fast queries
CREATE INDEX idx_predictions_model_time ON predictions(model_id, created_at DESC);
CREATE INDEX idx_predictions_tenant_time ON predictions(tenant_id, created_at DESC);
CREATE INDEX idx_predictions_input_hash ON predictions(input_hash);
CREATE INDEX idx_predictions_confidence ON predictions(confidence) WHERE confidence IS NOT NULL;

-- ==================== FEEDBACK ====================
CREATE TABLE feedback (
    id BIGSERIAL PRIMARY KEY,
    feedback_id UUID UNIQUE DEFAULT uuid_generate_v4(),
    tenant_id INTEGER NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    prediction_id BIGINT NOT NULL REFERENCES predictions(id) ON DELETE CASCADE,
    user_id INTEGER NOT NULL REFERENCES users(id),
    feedback_type VARCHAR(30) NOT NULL, -- 'correct', 'incorrect', 'partial', 'needs_review'
    original_output JSONB,  -- Original prediction
    corrected_output JSONB NOT NULL,  -- Human-corrected output
    confidence_score FLOAT CHECK (confidence_score >= 0 AND confidence_score <= 1), -- Human confidence in correction
    notes TEXT,
    reviewed_at TIMESTAMPTZ DEFAULT NOW(),
    processed_for_retraining BOOLEAN DEFAULT FALSE,
    processed_at TIMESTAMPTZ
);

CREATE INDEX idx_feedback_prediction ON feedback(prediction_id);
CREATE INDEX_idx_feedback_processed ON feedback(processed_for_retraining, created_at DESC);
CREATE INDEX idx_feedback_tenant ON feedback(tenant_id, created_at DESC);

-- ==================== RETRAINING JOBS ====================
CREATE TABLE retraining_jobs (
    id SERIAL PRIMARY KEY,
    job_id UUID UNIQUE DEFAULT uuid_generate_v4(),
    tenant_id INTEGER NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    model_id VARCHAR(100) NOT NULL,
    old_version VARCHAR(20) NOT NULL,
    new_version VARCHAR(20),
    status VARCHAR(30) DEFAULT 'pending', -- 'pending', 'running', 'completed', 'failed', 'cancelled'
    samples_count INTEGER, -- Number of feedback samples used
    new_accuracy FLOAT, -- Accuracy after retraining
    triggered_by INTEGER REFERENCES users(id),
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    error_message TEXT,
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- ==================== MODEL PERFORMANCE CACHE ====================
-- Materialized view for fast performance queries
CREATE MATERIALIZED VIEW model_performance_hourly AS
SELECT 
    tenant_id,
    model_id,
    model_version,
    DATE_TRUNC('hour', created_at) as hour,
    COUNT(*) as total_predictions,
    AVG(confidence) as avg_confidence,
    PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms) as p95_latency_ms,
    AVG(CASE 
        WHEN f.id IS NOT NULL AND f.feedback_type = 'correct' THEN 1.0
        WHEN f.id IS NOT NULL AND f.feedback_type = 'incorrect' THEN 0.0
        ELSE NULL 
    END) as accuracy_from_feedback
FROM predictions p
LEFT JOIN feedback f ON p.id = f.prediction_id
GROUP BY tenant_id, model_id, model_version, DATE_TRUNC('hour', created_at);

CREATE UNIQUE INDEX idx_perf_hourly ON model_performance_hourly (tenant_id, model_id, model_version, hour);

-- ==================== FUNCTIONS & TRIGGERS ====================

-- Auto-update updated_at
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ language 'plpgsql';

CREATE TRIGGER update_tenants_updated_at BEFORE UPDATE ON tenants
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

-- Auto-refresh materialized view periodically (use pg_cron or external scheduler)
CREATE OR REPLACE FUNCTION refresh_performance_view()
RETURNS void AS $$
BEGIN
    REFRESH MATERIALIZED VIEW CONCURRENTLY model_performance_hourly;
END;
$$ LANGUAGE plpgsql;

-- Function to calculate input hash
CREATE OR REPLACE FUNCTION calculate_input_hash(input_data JSONB)
RETURNS VARCHAR(64) AS $$
BEGIN
    RETURN ENCODE(DIGEST(input_data::TEXT, 'sha256'), 'hex');
END;
$$ LANGUAGE plpgsql IMMUTABLE;

-- Trigger to auto-calculate input_hash if not provided
CREATE OR REPLACE FUNCTION auto_calculate_hash()
RETURNS TRIGGER AS $$
BEGIN
    IF NEW.input_hash IS NULL AND NEW.input_data IS NOT NULL THEN
        NEW.input_hash = calculate_input_hash(NEW.input_data);
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER predictions_hash_trigger
    BEFORE INSERT ON predictions
    FOR EACH ROW
    EXECUTE FUNCTION auto_calculate_hash();