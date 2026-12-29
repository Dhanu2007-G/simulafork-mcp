-- Forward-only migration 002: persist pinned tool schemas and fork lifecycle state/indexes.

ALTER TABLE tool_pins ADD COLUMN input_schema_json TEXT;

ALTER TABLE forks ADD COLUMN expires_at TEXT;
ALTER TABLE forks ADD COLUMN state TEXT NOT NULL DEFAULT 'active';

UPDATE forks
SET state = 'terminated'
WHERE terminated_reason IS NOT NULL OR ended_at IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_forks_corr_active ON forks(corr_key, terminated_reason);
CREATE INDEX IF NOT EXISTS idx_forks_state ON forks(corr_key, state, expires_at);
CREATE INDEX IF NOT EXISTS idx_outbox_fork ON outbox(fork_id, ts);
