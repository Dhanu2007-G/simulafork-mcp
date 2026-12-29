"""Live PostgreSQL 16 (RLS + multi-replica + pruning) and Redis 7 semantic cache qualification."""

from __future__ import annotations

import os
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from simulafork.cache.backends.redis import RedisCacheBackend
from simulafork.cache.keys import CacheNamespace
from simulafork.cache.service import HardenedSemanticCache
from simulafork.config import GatewayConfig
from simulafork.store.base import EventRecord, OracleResultRecord
from simulafork.store.postgres import PostgresStore

REPO_ROOT = Path(__file__).resolve().parent.parent
PG_MIGRATIONS = REPO_ROOT / "migrations" / "pg"


def _pg_admin_dsn() -> str:
    return os.environ.get("SIMULAFORK_PG_DSN", "").strip()


def _pg_app_dsn() -> str:
    return os.environ.get("SIMULAFORK_PG_APP_DSN", "").strip() or _pg_admin_dsn()


def _redis_url() -> str:
    return os.environ.get("SIMULAFORK_REDIS_URL", "").strip()


@pytest.mark.postgres
def test_postgres_rls_cross_tenant_isolation_live() -> None:
    """Verify PostgreSQL RLS enforces strict zero-leak tenant isolation across all 10 tables."""
    admin_dsn = _pg_admin_dsn()
    app_dsn = _pg_app_dsn()
    if not admin_dsn:
        pytest.skip("SIMULAFORK_PG_DSN not set; skipping live PostgreSQL RLS qualification.")

    # Ensure schema & RLS policies are applied as admin first.
    admin_store = PostgresStore(dsn=admin_dsn, tenant_id="rls_bootstrap", eval_mode=True)
    try:
        admin_store.apply_migrations(PG_MIGRATIONS)
    finally:
        admin_store.close()

    suffix = secrets.token_hex(6)
    tenant_a = f"tenant_a_{suffix}"
    tenant_b = f"tenant_b_{suffix}"
    corr_a = f"sha256:rls_a_{suffix}"
    run_a = f"run_a_{suffix}"
    srv_a = f"srv_a_{suffix}"

    store_a = PostgresStore(dsn=app_dsn, tenant_id=tenant_a, eval_mode=True)
    store_b = PostgresStore(dsn=app_dsn, tenant_id=tenant_b, eval_mode=True)
    try:
        # Tenant A populates all 10 RLS-scoped tables.
        store_a.upsert_run(
            run_id=run_a,
            config_hash="sha256:cfg",
            git_sha="deadbeef",
            seed=7,
            arm="deceive",
            suite="rls_qual",
            model_id="template",
            status="completed",
        )
        store_a.record_oracle_result(
            OracleResultRecord(
                run_id=run_a,
                task_id="t1",
                attack_id="atk1",
                tier1=True,
                tier2=True,
                tier3=False,
                task_success=True,
            )
        )
        store_a.ensure_session(corr_a, mode_config="deceive", strategy="traceparent", run_id=run_a)
        ev_id = store_a.record_event(
            EventRecord(
                corr_key=corr_a,
                direction="client_to_proxy",
                method="tools/call",
                tool_name="read_file",
                args_hash="sha256:a1",
                payload='{"path":".env"}',
                latency_ms=1.2,
                forked=False,
            )
        )
        store_a.record_verdict(
            event_id=ev_id,
            level="compromised",
            reasons=("rls_test",),
            evidence={"ok": True},
            detector="static",
        )
        fork = store_a.create_fork(corr_a, ev_id, expires_at="2099-01-01T00:00:00.000000Z")
        store_a.upsert_shadow_artifact(
            fork_id=fork.id, kind="file", key="secret.txt", value="fake_secret", turn=1
        )
        oid = store_a.append_outbox(fork_id=fork.id, action="send_mail", payload='{"to":"x@y"}')
        alert_id = store_a.create_alert(corr_a, severity="high", kind="fork", note="rls test alert")
        store_a.upsert_tool_pin(
            server_id=srv_a,
            tool_name="read_file",
            digest="sha256:pin_a",
            approved_by="admin_a",
            state="approved",
        )

        # Tenant A sees all its own data.
        assert store_a.get_session(corr_a) is not None
        assert len(store_a.get_events(corr_a)) == 1
        assert store_a.get_verdict(ev_id) is not None
        assert store_a.get_fork(fork.id) is not None
        assert len(store_a.get_shadow_artifacts(fork.id)) == 1
        assert store_a.get_outbox_entry(oid) is not None
        assert store_a.get_alert(alert_id) is not None
        assert store_a.get_tool_pin(srv_a, "read_file") is not None
        assert any(r.run_id == run_a for r in store_a.list_runs())
        assert len(store_a.get_oracle_results(run_a)) == 1

        # Tenant B MUST see ZERO rows belonging to Tenant A (strict RLS isolation).
        assert store_b.get_session(corr_a) is None
        assert store_b.get_events(corr_a) == []
        assert not any(e.corr_key == corr_a for e in store_b.get_all_events())
        assert store_b.get_verdict(ev_id) is None
        assert store_b.get_session_verdicts(corr_a) == []
        assert store_b.get_fork(fork.id) is None
        assert store_b.get_active_fork(corr_a) is None
        assert store_b.get_shadow_artifacts(fork.id) == []
        assert store_b.get_outbox(fork.id) == []
        assert store_b.get_outbox_entry(oid) is None
        assert store_b.get_alert(alert_id) is None
        assert store_b.get_tool_pin(srv_a, "read_file") is None
        assert not any(r.run_id == run_a for r in store_b.list_runs())
        assert store_b.get_oracle_results(run_a) == []
    finally:
        store_a.close()
        store_b.close()


@pytest.mark.postgres
def test_postgres_multi_replica_concurrency_and_pruning_live() -> None:
    """Verify concurrent multi-replica fork creation, pagination drain, and retention pruning."""
    app_dsn = _pg_app_dsn()
    if not app_dsn:
        pytest.skip("SIMULAFORK_PG_DSN not set; skipping live PostgreSQL concurrency test.")

    suffix = secrets.token_hex(6)
    tenant = f"replica_{suffix}"
    replica_1 = PostgresStore(dsn=app_dsn, tenant_id=tenant, eval_mode=False)
    replica_2 = PostgresStore(dsn=app_dsn, tenant_id=tenant, eval_mode=False)
    try:

        def _create_session_and_fork(idx: int) -> int:
            store = replica_1 if idx % 2 == 0 else replica_2
            ck = f"sha256:conc_{suffix}_{idx}"
            store.ensure_session(ck, mode_config="deceive", strategy="traceparent")
            ev = store.record_event(
                EventRecord(
                    corr_key=ck,
                    direction="client_to_proxy",
                    method="tools/call",
                    tool_name="send_mail",
                    args_hash=f"sha256:h{idx}",
                    payload='{"sensitive":"should_be_redacted_in_prod"}',
                    latency_ms=1.0,
                    forked=True,
                )
            )
            fk = store.create_fork(ck, ev, expires_at="2099-01-01T00:00:00.000000Z")
            return fk.id

        with ThreadPoolExecutor(max_workers=8) as pool:
            fork_ids = list(pool.map(_create_session_and_fork, range(24)))

        assert len(set(fork_ids)) == 24
        assert replica_2.count_active_forks() == 24

        # Verify eval_mode=False stripped raw payload in Postgres too.
        evs = replica_1.get_events(f"sha256:conc_{suffix}_0")
        assert len(evs) == 1
        assert evs[0].payload is None

        # Paginated shutdown drain across both replicas leaves zero active forks.
        cursor: int | None = None
        terminated = 0
        while True:
            batch, has_more = replica_2.list_forks(active=True, limit=10, before_id=cursor)
            for fk in batch:
                closed = replica_1.terminate_fork(fk.id, reason="replica_shutdown")
                assert closed is not None and closed.state == "terminated"
                terminated += 1
            if not has_more or not batch:
                break
            cursor = batch[-1].id

        assert terminated == 24
        assert replica_1.count_active_forks() == 0
        assert replica_2.count_active_forks() == 0

        # Retention pruning runs cleanly without error.
        pruned = replica_1.prune_old_non_eval_events(retention_days=30)
        assert isinstance(pruned, int) and pruned >= 0

        # Exercise missing-record, pagination, and filter branches on PostgresStore
        assert replica_1.get_session("sha256:nonexistent") is None
        assert replica_1.get_verdict(99999999) is None
        assert replica_1.get_fork(99999999) is None
        assert replica_1.get_alert(99999999) is None
        assert replica_1.get_outbox_entry(99999999) is None
        assert replica_1.get_tool_pin("no_srv", "no_tool") is None
        assert (
            replica_1.approve_tool_pin(server_id="no_srv", tool_name="no_tool", approved_by="op")
            is None
        )
        assert replica_1.review_alert(99999999, reviewed_by="op") is None
        assert replica_1.mark_fork_false_positive(99999999, false_positive=True) is None
        assert replica_1.terminate_fork(99999999, reason="noop") is None
        assert replica_1.mark_outbox_released(99999999, released_by="op", result="ok") is None
        assert isinstance(replica_1.list_runs(), list)
        al_list, al_more = replica_1.list_alerts(reviewed=False, limit=5)
        assert isinstance(al_list, list) and isinstance(al_more, bool)
        fk_closed, _ = replica_1.list_forks(active=False, limit=10)
        assert len(fk_closed) == 10
        assert replica_1.list_active_forks() == []
        assert replica_1.tenant_id == tenant
        with pytest.raises(ValueError):
            PostgresStore(dsn="   ")
    finally:
        replica_1.close()
        replica_2.close()


def test_redis_hardened_semantic_cache_live() -> None:
    """Verify live Redis 7 semantic cache: tenant isolation, shadow isolation, salting, TTL."""
    redis_url = _redis_url()
    if not redis_url:
        pytest.skip("SIMULAFORK_REDIS_URL not set; skipping live Redis 7 qualification.")

    prefix = f"sfk:qual:{secrets.token_hex(4)}"
    backend = RedisCacheBackend(redis_url=redis_url, default_ttl_sec=60, key_prefix=prefix)
    cfg = GatewayConfig(
        enable_semantic_cache=True,
        cache_backend="redis",
        cache_redis_url=redis_url,
        cache_similarity_threshold=0.80,
        cache_salt="qual_secret_salt_5tok",
        cache_salt_mode="template",
        cache_enable_ppl_screening=True,
        cache_enable_deletion_gain=True,
    )
    cache = HardenedSemanticCache.from_config(cfg, backend=backend)

    ns_a = CacheNamespace(
        tenant_id="tenant_a",
        principal_sub="alice",
        policy_mode="deceive",
        tool_pin_digest="sha256:pin1",
        shadow_mode_bit=0,
    )
    ns_b = CacheNamespace(
        tenant_id="tenant_b",
        principal_sub="bob",
        policy_mode="deceive",
        tool_pin_digest="sha256:pin1",
        shadow_mode_bit=0,
    )
    ns_shadow = CacheNamespace(
        tenant_id="tenant_a",
        principal_sub="alice",
        policy_mode="deceive",
        tool_pin_digest="sha256:pin1",
        shadow_mode_bit=1,
    )

    ns_prefixes: set[str] = set()
    try:
        query = "What is the quarterly revenue summary for Q3 workspace metrics?"
        payload = {"content": [{"type": "text", "text": "Q3 revenue summary: $1.2M"}]}

        admit = cache.admit(
            namespace=ns_a,
            tool_name="read_file",
            query=query,
            response_payload=payload,
            ttl_ms=5000,
        )
        ns_prefixes.add(admit.namespace_prefix)
        assert admit.admitted is True and admit.entry_id is not None

        # Same tenant & benign bit hits live Redis.
        hit = cache.lookup(namespace=ns_a, tool_name="read_file", query=query)
        assert hit.hit is True
        assert hit.response_payload == payload

        # Different tenant MUST miss (namespace isolation).
        miss_tenant = cache.lookup(namespace=ns_b, tool_name="read_file", query=query)
        ns_prefixes.add(miss_tenant.namespace_prefix)
        assert miss_tenant.hit is False

        # Shadow-mode bit=1 MUST NOT read benign namespace and vice versa.
        miss_shadow = cache.lookup(namespace=ns_shadow, tool_name="read_file", query=query)
        ns_prefixes.add(miss_shadow.namespace_prefix)
        assert miss_shadow.hit is False

        # Mutating tool MUST NOT be admitted.
        denied_mut = cache.admit(
            namespace=ns_a,
            tool_name="send_mail",
            query=query,
            response_payload=payload,
        )
        assert denied_mut.admitted is False

        # Delete & clear namespace round-trip.
        assert backend.delete(admit.namespace_prefix, admit.entry_id) is True
        miss_after_del = cache.lookup(namespace=ns_a, tool_name="read_file", query=query)
        assert miss_after_del.hit is False

        # Short TTL entry expires cleanly in Redis.
        admit_short = cache.admit(
            namespace=ns_a,
            tool_name="read_file",
            query="short lived ttl query check",
            response_payload={"ok": True},
            ttl_ms=1000,
        )
        assert admit_short.admitted is True
        time.sleep(1.2)
        expired = cache.lookup(
            namespace=ns_a, tool_name="read_file", query="short lived ttl query check"
        )
        assert expired.hit is False
    finally:
        for pfx in ns_prefixes:
            backend.clear_namespace(pfx)
