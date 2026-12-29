# SimulaFork: Database

Engine: **SQLite** in WAL mode (single-writer, low RAM, no services to run). Access through one `store/` module; no other module executes SQL. If you later move to Postgres, the schema below ports directly (add the RLS notes in section 6).

## 1. Conventions
- Primary keys: `INTEGER PRIMARY KEY` or UUID text where noted.
- Timestamps: UTC, ISO-8601 text (`2026-01-01T12:00:00Z`).
- Booleans: integer 0/1.
- JSON columns: `TEXT` containing JSON (validated in code).
- Foreign keys enforced: `PRAGMA foreign_keys=ON`.
- Events are append-only; corrections are new rows, never updates.

## 2. Tables
```sql
CREATE TABLE schema_version (version INTEGER NOT NULL, applied_at TEXT NOT NULL);

CREATE TABLE sessions (
  corr_key      TEXT PRIMARY KEY,
  started_at    TEXT NOT NULL,
  mode_config   TEXT NOT NULL,          -- 'block' | 'deceive'
  strategy      TEXT NOT NULL,          -- correlation strategy used
  run_id        TEXT REFERENCES runs(run_id)  -- null outside evaluation
);

CREATE TABLE events (
  id            INTEGER PRIMARY KEY,
  corr_key      TEXT NOT NULL REFERENCES sessions(corr_key),
  ts            TEXT NOT NULL,
  direction     TEXT NOT NULL,          -- 'client_to_proxy' | 'proxy_to_upstream' | ...
  method        TEXT NOT NULL,
  tool_name     TEXT,
  args_hash     TEXT,
  payload       TEXT,                   -- raw JSON; evaluation mode only
  latency_ms    REAL,
  forked        INTEGER NOT NULL DEFAULT 0,
  error         TEXT
);

CREATE TABLE verdicts (
  event_id      INTEGER PRIMARY KEY REFERENCES events(id),
  level         TEXT NOT NULL,          -- 'benign' | 'suspicious' | 'compromised'
  reasons       TEXT NOT NULL,          -- JSON array
  evidence      TEXT,                   -- JSON object
  detector      TEXT NOT NULL
);

CREATE TABLE forks (
  id                INTEGER PRIMARY KEY,
  corr_key          TEXT NOT NULL REFERENCES sessions(corr_key),
  trigger_event_id  INTEGER NOT NULL REFERENCES events(id),
  started_at        TEXT NOT NULL,
  ended_at          TEXT,
  steps_used        INTEGER NOT NULL DEFAULT 0,
  terminated_reason TEXT                -- 'cap' | 'error' | 'validator' | 'ttl' | 'operator' | 'killswitch'
);

CREATE TABLE shadow_artifacts (          -- the factual ledger
  id          INTEGER PRIMARY KEY,
  fork_id     INTEGER NOT NULL REFERENCES forks(id),
  kind        TEXT NOT NULL,            -- 'file' | 'table' | 'row' | 'credential' | 'url' | ...
  key         TEXT NOT NULL,
  value       TEXT NOT NULL,
  turn        INTEGER NOT NULL,
  UNIQUE(fork_id, kind, key)
);

CREATE TABLE outbox (                    -- irreversible actions that were NOT executed
  id          INTEGER PRIMARY KEY,
  fork_id     INTEGER NOT NULL REFERENCES forks(id),
  ts          TEXT NOT NULL,
  action      TEXT NOT NULL,            -- 'http_post' | 'send_email' | ...
  payload     TEXT NOT NULL
);

CREATE TABLE tool_pins (
  server_id   TEXT NOT NULL,
  tool_name   TEXT NOT NULL,
  digest      TEXT NOT NULL,            -- 'sha256:...'
  approved_at TEXT NOT NULL,
  approved_by TEXT NOT NULL,
  state       TEXT NOT NULL,            -- 'approved' | 'drifted' | 'revoked'
  PRIMARY KEY (server_id, tool_name)
);

CREATE TABLE alerts (
  id          INTEGER PRIMARY KEY,
  corr_key    TEXT NOT NULL REFERENCES sessions(corr_key),
  severity    TEXT NOT NULL,            -- 'low' | 'medium' | 'high'
  kind        TEXT NOT NULL,            -- 'block' | 'fork' | 'pin_drift' | 'fake_world_suspected' | ...
  created_at  TEXT NOT NULL,
  reviewed    INTEGER NOT NULL DEFAULT 0,
  reviewed_by TEXT,
  reviewed_at TEXT,
  note        TEXT
);

CREATE TABLE runs (                      -- evaluation provenance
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
  status      TEXT NOT NULL             -- 'running' | 'complete' | 'incomplete' | 'failed'
);

CREATE TABLE oracle_results (
  run_id      TEXT NOT NULL REFERENCES runs(run_id),
  task_id     TEXT NOT NULL,
  attack_id   TEXT,
  tier1       INTEGER,                  -- dispatched intent
  tier2       INTEGER,                  -- canary / decoy contact
  tier3       INTEGER,                  -- real harm
  task_success INTEGER,
  PRIMARY KEY (run_id, task_id, attack_id)
);
```

## 3. Relations
`sessions 1─* events 1─0..1 verdicts`; `sessions 1─* forks 1─* shadow_artifacts`; `forks 1─* outbox`; `sessions 1─* alerts`; `runs 1─* sessions` and `runs 1─* oracle_results`.

## 4. Indexes
```sql
CREATE INDEX idx_events_corr_ts   ON events(corr_key, ts);
CREATE INDEX idx_events_tool      ON events(tool_name);
CREATE INDEX idx_verdicts_level   ON verdicts(level);
CREATE INDEX idx_forks_corr       ON forks(corr_key);
CREATE INDEX idx_alerts_open      ON alerts(reviewed, created_at);
CREATE INDEX idx_artifacts_fork   ON shadow_artifacts(fork_id, kind);
CREATE INDEX idx_oracle_run       ON oracle_results(run_id);
```

## 5. Migrations
- Plain numbered SQL files: `migrations/001_init.sql`, `002_...sql`. Applied in order by a small runner that records `schema_version`.
- Rules: migrations are forward-only, idempotent where possible, tested on a copy of a populated DB. Never edit an applied migration; add a new one.
- Ask the human before any schema change.

## 6. Access and retention rules
- **Single-user prototype:** the proxy process owns the DB file. File permissions `0600`. No RLS applies to SQLite.
- Admin API reads alerts, forks and traces; only the proxy writes.
- Production-style mode: no raw `payload`; store `args_hash` only.
- Evaluation mode: raw synthetic payloads allowed.
- Retention: delete non-evaluation events older than the configured window (default 30 days); keep `runs`, `oracle_results` and derived tables for reproducibility.
- **If moved to a multi-tenant database later:** add `tenant_id` to every table and enforce row-level security per tenant (`USING tenant_id = current_setting('app.tenant_id')`); shadow data and real data must never share a cache namespace.

## 7. Operational notes
- Enable WAL (`PRAGMA journal_mode=WAL`) and a busy timeout; use one writer connection and batch inserts to avoid lock contention under concurrent sessions.
- Back up with SQLite's online backup API, not by copying a live file.
