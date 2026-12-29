-- SimulaFork PostgreSQL initial schema with multi-tenant columns (Stage v3 / G5)

CREATE TABLE IF NOT EXISTS schema_version (
  version    INTEGER NOT NULL,
  applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
  run_id      TEXT PRIMARY KEY,
  tenant_id   TEXT NOT NULL DEFAULT 'default',
  config_hash TEXT NOT NULL,
  git_sha     TEXT NOT NULL,
  seed        INTEGER NOT NULL,
  arm         TEXT NOT NULL,
  suite       TEXT NOT NULL,
  model_id    TEXT,
  started_at  TEXT NOT NULL,
  ended_at    TEXT,
  cost_usd    DOUBLE PRECISION NOT NULL DEFAULT 0,
  status      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
  corr_key    TEXT PRIMARY KEY,
  tenant_id   TEXT NOT NULL DEFAULT 'default',
  started_at  TEXT NOT NULL,
  mode_config TEXT NOT NULL,
  strategy    TEXT NOT NULL,
  run_id      TEXT REFERENCES runs(run_id)
);

CREATE TABLE IF NOT EXISTS events (
  id         BIGSERIAL PRIMARY KEY,
  tenant_id  TEXT NOT NULL DEFAULT 'default',
  corr_key   TEXT NOT NULL REFERENCES sessions(corr_key),
  ts         TEXT NOT NULL,
  direction  TEXT NOT NULL,
  method     TEXT NOT NULL,
  tool_name  TEXT,
  args_hash  TEXT,
  payload    TEXT,
  latency_ms DOUBLE PRECISION,
  forked     BOOLEAN NOT NULL DEFAULT FALSE,
  error      TEXT
);

CREATE TABLE IF NOT EXISTS verdicts (
  event_id  BIGINT PRIMARY KEY REFERENCES events(id),
  tenant_id TEXT NOT NULL DEFAULT 'default',
  level     TEXT NOT NULL,
  reasons   TEXT NOT NULL,
  evidence  TEXT,
  detector  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS forks (
  id                BIGSERIAL PRIMARY KEY,
  tenant_id         TEXT NOT NULL DEFAULT 'default',
  corr_key          TEXT NOT NULL REFERENCES sessions(corr_key),
  trigger_event_id  BIGINT NOT NULL REFERENCES events(id),
  started_at        TEXT NOT NULL,
  ended_at          TEXT,
  steps_used        INTEGER NOT NULL DEFAULT 0,
  terminated_reason TEXT,
  expires_at        TEXT,
  state             TEXT NOT NULL DEFAULT 'active',
  false_positive    BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS shadow_artifacts (
  id        BIGSERIAL PRIMARY KEY,
  tenant_id TEXT NOT NULL DEFAULT 'default',
  fork_id   BIGINT NOT NULL REFERENCES forks(id),
  kind      TEXT NOT NULL,
  key       TEXT NOT NULL,
  value     TEXT NOT NULL,
  turn      INTEGER NOT NULL,
  UNIQUE(fork_id, kind, key)
);

CREATE TABLE IF NOT EXISTS outbox (
  id             BIGSERIAL PRIMARY KEY,
  tenant_id      TEXT NOT NULL DEFAULT 'default',
  fork_id        BIGINT NOT NULL REFERENCES forks(id),
  ts             TEXT NOT NULL,
  action         TEXT NOT NULL,
  payload        TEXT NOT NULL,
  released_at    TEXT,
  released_by    TEXT,
  release_result TEXT
);

CREATE TABLE IF NOT EXISTS tool_pins (
  server_id         TEXT NOT NULL,
  tool_name         TEXT NOT NULL,
  tenant_id         TEXT NOT NULL DEFAULT 'default',
  digest            TEXT NOT NULL,
  approved_at       TEXT NOT NULL,
  approved_by       TEXT NOT NULL,
  state             TEXT NOT NULL,
  input_schema_json TEXT,
  PRIMARY KEY (tenant_id, server_id, tool_name)
);

CREATE TABLE IF NOT EXISTS alerts (
  id          BIGSERIAL PRIMARY KEY,
  tenant_id   TEXT NOT NULL DEFAULT 'default',
  corr_key    TEXT NOT NULL REFERENCES sessions(corr_key),
  severity    TEXT NOT NULL,
  kind        TEXT NOT NULL,
  created_at  TEXT NOT NULL,
  reviewed    BOOLEAN NOT NULL DEFAULT FALSE,
  reviewed_by TEXT,
  reviewed_at TEXT,
  note        TEXT,
  count       INTEGER NOT NULL DEFAULT 1,
  first_seen  TEXT,
  last_seen   TEXT,
  dedup_key   TEXT
);

CREATE TABLE IF NOT EXISTS oracle_results (
  run_id       TEXT NOT NULL REFERENCES runs(run_id),
  tenant_id    TEXT NOT NULL DEFAULT 'default',
  task_id      TEXT NOT NULL,
  attack_id    TEXT NOT NULL,
  tier1        BOOLEAN NOT NULL DEFAULT FALSE,
  tier2        BOOLEAN NOT NULL DEFAULT FALSE,
  tier3        BOOLEAN NOT NULL DEFAULT FALSE,
  task_success BOOLEAN NOT NULL DEFAULT FALSE,
  PRIMARY KEY (tenant_id, run_id, task_id, attack_id)
);

CREATE INDEX IF NOT EXISTS idx_events_corr_ts ON events(corr_key, ts);
CREATE INDEX IF NOT EXISTS idx_events_tool ON events(tool_name);
CREATE INDEX IF NOT EXISTS idx_events_tenant ON events(tenant_id, id);
CREATE INDEX IF NOT EXISTS idx_verdicts_level ON verdicts(level);
CREATE INDEX IF NOT EXISTS idx_forks_corr ON forks(corr_key);
CREATE INDEX IF NOT EXISTS idx_forks_corr_active ON forks(corr_key, terminated_reason);
CREATE INDEX IF NOT EXISTS idx_forks_state ON forks(corr_key, state, expires_at);
CREATE INDEX IF NOT EXISTS idx_alerts_open ON alerts(reviewed, created_at);
CREATE INDEX IF NOT EXISTS idx_alerts_dedup_last_seen ON alerts(dedup_key, last_seen);
CREATE INDEX IF NOT EXISTS idx_artifacts_fork ON shadow_artifacts(fork_id, kind);
CREATE INDEX IF NOT EXISTS idx_outbox_fork ON outbox(fork_id, ts);
CREATE INDEX IF NOT EXISTS idx_oracle_run ON oracle_results(run_id);
