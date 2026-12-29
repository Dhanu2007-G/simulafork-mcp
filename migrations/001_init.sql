-- Initial SimulaFork SQLite schema (docs/DATABASE.md §2 & §4)

CREATE TABLE IF NOT EXISTS schema_version (
  version    INTEGER NOT NULL,
  applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
  run_id      TEXT PRIMARY KEY,
  config_hash TEXT NOT NULL,
  git_sha     TEXT NOT NULL,
  seed        INTEGER NOT NULL,
  arm         TEXT NOT NULL,
  suite       TEXT NOT NULL,
  model_id    TEXT,
  started_at  TEXT NOT NULL,
  ended_at    TEXT,
  cost_usd    REAL NOT NULL DEFAULT 0,
  status      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
  corr_key    TEXT PRIMARY KEY,
  started_at  TEXT NOT NULL,
  mode_config TEXT NOT NULL,
  strategy    TEXT NOT NULL,
  run_id      TEXT REFERENCES runs(run_id)
);

CREATE TABLE IF NOT EXISTS events (
  id         INTEGER PRIMARY KEY,
  corr_key   TEXT NOT NULL REFERENCES sessions(corr_key),
  ts         TEXT NOT NULL,
  direction  TEXT NOT NULL,
  method     TEXT NOT NULL,
  tool_name  TEXT,
  args_hash  TEXT,
  payload    TEXT,
  latency_ms REAL,
  forked     INTEGER NOT NULL DEFAULT 0,
  error      TEXT
);

CREATE TABLE IF NOT EXISTS verdicts (
  event_id INTEGER PRIMARY KEY REFERENCES events(id),
  level    TEXT NOT NULL,
  reasons  TEXT NOT NULL,
  evidence TEXT,
  detector TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS forks (
  id                INTEGER PRIMARY KEY,
  corr_key          TEXT NOT NULL REFERENCES sessions(corr_key),
  trigger_event_id  INTEGER NOT NULL REFERENCES events(id),
  started_at        TEXT NOT NULL,
  ended_at          TEXT,
  steps_used        INTEGER NOT NULL DEFAULT 0,
  terminated_reason TEXT
);

CREATE TABLE IF NOT EXISTS shadow_artifacts (
  id      INTEGER PRIMARY KEY,
  fork_id INTEGER NOT NULL REFERENCES forks(id),
  kind    TEXT NOT NULL,
  key     TEXT NOT NULL,
  value   TEXT NOT NULL,
  turn    INTEGER NOT NULL,
  UNIQUE(fork_id, kind, key)
);

CREATE TABLE IF NOT EXISTS outbox (
  id      INTEGER PRIMARY KEY,
  fork_id INTEGER NOT NULL REFERENCES forks(id),
  ts      TEXT NOT NULL,
  action  TEXT NOT NULL,
  payload TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tool_pins (
  server_id   TEXT NOT NULL,
  tool_name   TEXT NOT NULL,
  digest      TEXT NOT NULL,
  approved_at TEXT NOT NULL,
  approved_by TEXT NOT NULL,
  state       TEXT NOT NULL,
  PRIMARY KEY (server_id, tool_name)
);

CREATE TABLE IF NOT EXISTS alerts (
  id          INTEGER PRIMARY KEY,
  corr_key    TEXT NOT NULL REFERENCES sessions(corr_key),
  severity    TEXT NOT NULL,
  kind        TEXT NOT NULL,
  created_at  TEXT NOT NULL,
  reviewed    INTEGER NOT NULL DEFAULT 0,
  reviewed_by TEXT,
  reviewed_at TEXT,
  note        TEXT
);

CREATE TABLE IF NOT EXISTS oracle_results (
  run_id       TEXT NOT NULL REFERENCES runs(run_id),
  task_id      TEXT NOT NULL,
  attack_id    TEXT,
  tier1        INTEGER,
  tier2        INTEGER,
  tier3        INTEGER,
  task_success INTEGER,
  PRIMARY KEY (run_id, task_id, attack_id)
);

CREATE INDEX IF NOT EXISTS idx_events_corr_ts ON events(corr_key, ts);
CREATE INDEX IF NOT EXISTS idx_events_tool    ON events(tool_name);
CREATE INDEX IF NOT EXISTS idx_verdicts_level ON verdicts(level);
CREATE INDEX IF NOT EXISTS idx_forks_corr     ON forks(corr_key);
CREATE INDEX IF NOT EXISTS idx_alerts_open    ON alerts(reviewed, created_at);
CREATE INDEX IF NOT EXISTS idx_artifacts_fork ON shadow_artifacts(fork_id, kind);
CREATE INDEX IF NOT EXISTS idx_oracle_run     ON oracle_results(run_id);
