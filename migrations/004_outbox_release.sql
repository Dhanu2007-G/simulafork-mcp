-- Forward-only migration 004: human-confirmed outbox release columns and fork false-positive flag.

ALTER TABLE outbox ADD COLUMN released_at TEXT;
ALTER TABLE outbox ADD COLUMN released_by TEXT;
ALTER TABLE outbox ADD COLUMN release_result TEXT;

ALTER TABLE forks ADD COLUMN false_positive INTEGER NOT NULL DEFAULT 0;
