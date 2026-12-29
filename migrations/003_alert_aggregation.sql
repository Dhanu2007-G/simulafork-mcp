-- Forward-only migration 003: alert aggregation columns and deduplication index.

ALTER TABLE alerts ADD COLUMN count INTEGER NOT NULL DEFAULT 1;
ALTER TABLE alerts ADD COLUMN first_seen TEXT;
ALTER TABLE alerts ADD COLUMN last_seen TEXT;
ALTER TABLE alerts ADD COLUMN dedup_key TEXT;

UPDATE alerts
SET first_seen = COALESCE(first_seen, created_at),
    last_seen = COALESCE(last_seen, created_at),
    dedup_key = COALESCE(dedup_key, corr_key || '|' || kind);

CREATE INDEX IF NOT EXISTS idx_alerts_dedup_last_seen ON alerts(dedup_key, last_seen);
