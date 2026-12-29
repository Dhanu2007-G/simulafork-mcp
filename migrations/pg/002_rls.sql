-- SimulaFork PostgreSQL Row-Level Security (RLS) tenant isolation policies (Stage v3 / G5)

ALTER TABLE sessions ENABLE ROW LEVEL SECURITY;
ALTER TABLE sessions FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS sessions_tenant_isolation ON sessions;
CREATE POLICY sessions_tenant_isolation ON sessions
  USING (tenant_id = COALESCE(NULLIF(current_setting('simulafork.tenant', true), ''), 'default'))
  WITH CHECK (tenant_id = COALESCE(NULLIF(current_setting('simulafork.tenant', true), ''), 'default'));

ALTER TABLE events ENABLE ROW LEVEL SECURITY;
ALTER TABLE events FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS events_tenant_isolation ON events;
CREATE POLICY events_tenant_isolation ON events
  USING (tenant_id = COALESCE(NULLIF(current_setting('simulafork.tenant', true), ''), 'default'))
  WITH CHECK (tenant_id = COALESCE(NULLIF(current_setting('simulafork.tenant', true), ''), 'default'));

ALTER TABLE verdicts ENABLE ROW LEVEL SECURITY;
ALTER TABLE verdicts FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS verdicts_tenant_isolation ON verdicts;
CREATE POLICY verdicts_tenant_isolation ON verdicts
  USING (tenant_id = COALESCE(NULLIF(current_setting('simulafork.tenant', true), ''), 'default'))
  WITH CHECK (tenant_id = COALESCE(NULLIF(current_setting('simulafork.tenant', true), ''), 'default'));

ALTER TABLE forks ENABLE ROW LEVEL SECURITY;
ALTER TABLE forks FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS forks_tenant_isolation ON forks;
CREATE POLICY forks_tenant_isolation ON forks
  USING (tenant_id = COALESCE(NULLIF(current_setting('simulafork.tenant', true), ''), 'default'))
  WITH CHECK (tenant_id = COALESCE(NULLIF(current_setting('simulafork.tenant', true), ''), 'default'));

ALTER TABLE shadow_artifacts ENABLE ROW LEVEL SECURITY;
ALTER TABLE shadow_artifacts FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS shadow_artifacts_tenant_isolation ON shadow_artifacts;
CREATE POLICY shadow_artifacts_tenant_isolation ON shadow_artifacts
  USING (tenant_id = COALESCE(NULLIF(current_setting('simulafork.tenant', true), ''), 'default'))
  WITH CHECK (tenant_id = COALESCE(NULLIF(current_setting('simulafork.tenant', true), ''), 'default'));

ALTER TABLE outbox ENABLE ROW LEVEL SECURITY;
ALTER TABLE outbox FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS outbox_tenant_isolation ON outbox;
CREATE POLICY outbox_tenant_isolation ON outbox
  USING (tenant_id = COALESCE(NULLIF(current_setting('simulafork.tenant', true), ''), 'default'))
  WITH CHECK (tenant_id = COALESCE(NULLIF(current_setting('simulafork.tenant', true), ''), 'default'));

ALTER TABLE alerts ENABLE ROW LEVEL SECURITY;
ALTER TABLE alerts FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS alerts_tenant_isolation ON alerts;
CREATE POLICY alerts_tenant_isolation ON alerts
  USING (tenant_id = COALESCE(NULLIF(current_setting('simulafork.tenant', true), ''), 'default'))
  WITH CHECK (tenant_id = COALESCE(NULLIF(current_setting('simulafork.tenant', true), ''), 'default'));

ALTER TABLE tool_pins ENABLE ROW LEVEL SECURITY;
ALTER TABLE tool_pins FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tool_pins_tenant_isolation ON tool_pins;
CREATE POLICY tool_pins_tenant_isolation ON tool_pins
  USING (tenant_id = COALESCE(NULLIF(current_setting('simulafork.tenant', true), ''), 'default'))
  WITH CHECK (tenant_id = COALESCE(NULLIF(current_setting('simulafork.tenant', true), ''), 'default'));

ALTER TABLE runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE runs FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS runs_tenant_isolation ON runs;
CREATE POLICY runs_tenant_isolation ON runs
  USING (tenant_id = COALESCE(NULLIF(current_setting('simulafork.tenant', true), ''), 'default'))
  WITH CHECK (tenant_id = COALESCE(NULLIF(current_setting('simulafork.tenant', true), ''), 'default'));

ALTER TABLE oracle_results ENABLE ROW LEVEL SECURITY;
ALTER TABLE oracle_results FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS oracle_results_tenant_isolation ON oracle_results;
CREATE POLICY oracle_results_tenant_isolation ON oracle_results
  USING (tenant_id = COALESCE(NULLIF(current_setting('simulafork.tenant', true), ''), 'default'))
  WITH CHECK (tenant_id = COALESCE(NULLIF(current_setting('simulafork.tenant', true), ''), 'default'));
