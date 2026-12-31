"""Sustained paced soak + PostgreSQL/SQLite backup/restore disaster-recovery drill.

Exercises concurrent HTTP + DECEIVE traffic over a configurable sustained duration
(300s default, 1800s for 30-min qualification, or --quick for a 10s CI/unit smoke),
samples time-series latency/RSS/FD telemetry to compute linear RSS drift slope and
FD delta, and executes an online backup -> clean restore -> 100% row-level SHA-256
hash parity + post-restore shadow enforcement drill.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import importlib
import json
import os
import random
import re
import resource
import secrets
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.parse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import uvicorn

from simulafork.config import GatewayConfig, UpstreamServerConfig
from simulafork.policy.pinning import PinState, compute_tool_pin_digest
from simulafork.server import create_cloud_gateway
from simulafork.store.base import StoreProtocol, utc_now_iso
from simulafork.store.db import SQLiteStore
from simulafork.store.postgres import PostgresStore

REPO_ROOT = Path(__file__).resolve().parent.parent

_DRILL_TABLES: tuple[str, ...] = ("sessions", "events", "forks", "outbox", "tool_pins")
_TEMP_DB_NAME_RE = re.compile(r"^simulafork_dr_[0-9a-f]{8}$")

# Static literal per-table SQL queries (no dynamic table interpolation).
_SQLITE_TABLE_QUERIES: dict[str, str] = {
    "sessions": (
        "SELECT corr_key, started_at, mode_config, strategy, run_id "
        "FROM sessions ORDER BY corr_key ASC;"
    ),
    "events": (
        "SELECT id, corr_key, ts, direction, method, tool_name, args_hash, "
        "payload, latency_ms, forked, error FROM events ORDER BY id ASC;"
    ),
    "forks": (
        "SELECT id, corr_key, trigger_event_id, started_at, ended_at, steps_used, "
        "terminated_reason, expires_at, state, false_positive "
        "FROM forks ORDER BY id ASC;"
    ),
    "outbox": (
        "SELECT id, fork_id, ts, action, payload, released_at, released_by, release_result "
        "FROM outbox ORDER BY id ASC;"
    ),
    "tool_pins": (
        "SELECT server_id, tool_name, digest, approved_at, approved_by, state, input_schema_json "
        "FROM tool_pins ORDER BY server_id ASC, tool_name ASC;"
    ),
}

_POSTGRES_TABLE_QUERIES: dict[str, str] = {
    "sessions": (
        "SELECT tenant_id, corr_key, started_at, mode_config, strategy, run_id "
        "FROM sessions ORDER BY tenant_id ASC, corr_key ASC;"
    ),
    "events": (
        "SELECT id, tenant_id, corr_key, ts, direction, method, tool_name, args_hash, "
        "payload, latency_ms, forked, error FROM events ORDER BY id ASC;"
    ),
    "forks": (
        "SELECT id, tenant_id, corr_key, trigger_event_id, started_at, ended_at, steps_used, "
        "terminated_reason, expires_at, state, false_positive "
        "FROM forks ORDER BY id ASC;"
    ),
    "outbox": (
        "SELECT id, tenant_id, fork_id, ts, action, payload, released_at, released_by, "
        "release_result FROM outbox ORDER BY id ASC;"
    ),
    "tool_pins": (
        "SELECT tenant_id, server_id, tool_name, digest, approved_at, approved_by, state, "
        "input_schema_json FROM tool_pins ORDER BY tenant_id ASC, server_id ASC, tool_name ASC;"
    ),
}


_MAX_LATENCY_RESERVOIR = 20_000
_DIGEST_BATCH_SIZE = 2_000


def _current_rss_mb() -> float:
    """Read true live resident memory (Linux VmRSS, macOS ps RSS, or max RSS fallback) in MiB."""
    proc_status = Path("/proc/self/status")
    if proc_status.is_file():
        with contextlib.suppress(OSError):
            for line in proc_status.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(float(parts[1]) / 1024.0, 3)
    if sys.platform == "darwin":
        with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
            out = subprocess.check_output(  # noqa: S603
                ["/bin/ps", "-o", "rss=", "-p", str(os.getpid())],
                text=True,
                timeout=2.0,
            ).strip()
            if out:
                return round(float(out) / 1024.0, 3)
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return round(raw / (1024.0 * 1024.0), 3)
    return round(raw / 1024.0, 3)


def _open_fds() -> int:
    for fd_dir in (Path("/proc/self/fd"), Path("/dev/fd")):
        if fd_dir.is_dir():
            with contextlib.suppress(OSError):
                return len(list(fd_dir.iterdir()))
    return -1


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 3)


def _compute_linear_slope_mb_per_min(samples: Sequence[dict[str, Any]]) -> float:
    """Compute ordinary least-squares RSS drift slope in MiB/minute across samples."""
    if len(samples) < 2:
        return 0.0
    xs = [float(s["elapsed_sec"]) / 60.0 for s in samples]
    ys = [float(s["rss_mb"]) for s in samples]
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    denom = sum((x - x_mean) ** 2 for x in xs)
    if denom <= 1e-12:
        return 0.0
    numer = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys, strict=True))
    return round(numer / denom, 6)


def _hash_canonical_rows(rows: Sequence[Sequence[Any]]) -> tuple[int, str]:
    hasher = hashlib.sha256()
    for row in rows:
        canonical = json.dumps(
            [
                round(v, 6) if isinstance(v, float) else (str(v) if v is not None else None)
                for v in row
            ],
            separators=(",", ":"),
        )
        hasher.update(canonical.encode("utf-8"))
        hasher.update(b"\n")
    return len(rows), hasher.hexdigest()


def _hash_canonical_cursor(cur: Any) -> tuple[int, str]:
    hasher = hashlib.sha256()
    count = 0
    while True:
        batch = cur.fetchmany(_DIGEST_BATCH_SIZE)
        if not batch:
            break
        for row in batch:
            canonical = json.dumps(
                [
                    round(v, 6) if isinstance(v, float) else (str(v) if v is not None else None)
                    for v in row
                ],
                separators=(",", ":"),
            )
            hasher.update(canonical.encode("utf-8"))
            hasher.update(b"\n")
            count += 1
    return count, hasher.hexdigest()


def _sqlite_table_digests(db_path: Path) -> dict[str, dict[str, Any]]:
    conn = sqlite3.connect(str(db_path))
    try:
        out: dict[str, dict[str, Any]] = {}
        for table in _DRILL_TABLES:
            cur = conn.execute(_SQLITE_TABLE_QUERIES[table])
            count, digest = _hash_canonical_cursor(cur)
            out[table] = {"rows": count, "sha256": digest}
        return out
    finally:
        conn.close()


def _postgres_table_digests(dsn: str, *, tenant_id: str) -> dict[str, dict[str, Any]]:
    psycopg = importlib.import_module("psycopg")
    sql_mod = importlib.import_module("psycopg.sql")
    out: dict[str, dict[str, Any]] = {}
    with psycopg.connect(dsn) as conn, conn.transaction(), conn.cursor() as cur:
        cur.execute(
            sql_mod.SQL("SET LOCAL simulafork.tenant = {}").format(sql_mod.Literal(tenant_id))
        )
        for table in _DRILL_TABLES:
            cur.execute(_POSTGRES_TABLE_QUERIES[table])
            count, digest = _hash_canonical_cursor(cur)
            out[table] = {"rows": count, "sha256": digest}
    return out


def _compare_table_digests(
    source: dict[str, dict[str, Any]],
    restored: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], bool]:
    comparison: dict[str, dict[str, Any]] = {}
    all_match = True
    for table in _DRILL_TABLES:
        src = source[table]
        dst = restored[table]
        parity = src["rows"] == dst["rows"] and src["sha256"] == dst["sha256"]
        if not parity:
            all_match = False
        comparison[table] = {
            "source_rows": src["rows"],
            "restored_rows": dst["rows"],
            "source_sha256": src["sha256"],
            "restored_sha256": dst["sha256"],
            "parity": parity,
        }
    return comparison, all_match


def _seed_toy_echo_pins_store(store: StoreProtocol) -> None:
    from eval.suites.servers.toy_echo import server as toy_srv

    for tool in toy_srv._tool_manager.list_tools():
        wire = {
            "name": tool.name,
            "description": tool.description or "",
            "inputSchema": tool.parameters,
            "annotations": (
                tool.annotations.model_dump(by_alias=True, exclude_none=True)
                if tool.annotations is not None
                else {}
            ),
        }
        store.upsert_tool_pin(
            server_id="toy-echo",
            tool_name=tool.name,
            digest=compute_tool_pin_digest("toy-echo", wire),
            approved_by="soak-drill",
            state=PinState.APPROVED.value,
            input_schema_json=json.dumps(tool.parameters),
        )


def _replace_pg_db_in_dsn(dsn: str, new_db: str) -> str:
    parsed = urllib.parse.urlsplit(dsn)
    return urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, f"/{new_db}", parsed.query, parsed.fragment)
    )


def _start_ephemeral_uvicorn(
    app: Any,
) -> tuple[uvicorn.Server, socket.socket, int, asyncio.Task[None]]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    sock.setblocking(False)
    port = int(sock.getsockname()[1])
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            log_config=None,
            access_log=False,
            timeout_keep_alive=65,
        )
    )
    task = asyncio.create_task(server.serve(sockets=[sock]))
    return server, sock, port, task


async def _verify_post_restore_shadow_enforcement(
    *,
    cfg: GatewayConfig,
    servers: dict[str, UpstreamServerConfig],
    admin_cred: str,
    client_cred: str,
    active_traceparent: str,
    target_fork_id: int,
    steps_before: int,
    pg_dsn: str | None = None,
) -> dict[str, Any]:
    """Boot a fresh gateway against the restored store and prove active shadow enforcement."""
    prev_dsn = os.environ.get("SIMULAFORK_PG_DSN")
    if pg_dsn is not None:
        os.environ["SIMULAFORK_PG_DSN"] = pg_dsn
    try:
        restored_rt = create_cloud_gateway(
            config=cfg.model_copy(update={"terminate_active_forks_on_shutdown": True}),
            servers=servers,
            admin_token=admin_cred,
        )
        server, sock, port, sv_task = _start_ephemeral_uvicorn(restored_rt.app)
        try:
            while not server.started:
                await asyncio.sleep(0.02)

            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{port}",
                trust_env=False,
                timeout=20.0,
            ) as cli:
                hdrs = {
                    "Accept": "application/json",
                    "Authorization": f"Bearer {client_cred}",
                    "traceparent": active_traceparent,
                }
                res = await cli.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 999_001,
                        "method": "tools/call",
                        "params": {
                            "name": "echo",
                            "arguments": {"text": "post-restore-shadow-probe"},
                        },
                    },
                    headers=hdrs,
                )
                fork_after_res = await cli.get(
                    f"/admin/v1/forks/{target_fork_id}",
                    headers={"Authorization": f"Bearer {admin_cred}"},
                )
                steps_after = (
                    int(fork_after_res.json().get("steps_used", 0))
                    if fork_after_res.status_code == 200
                    else 0
                )
                verified = (
                    res.status_code == 200
                    and fork_after_res.status_code == 200
                    and steps_after > steps_before
                )
                return {
                    "verified": verified,
                    "fork_id": target_fork_id,
                    "steps_before": steps_before,
                    "steps_after": steps_after,
                    "http_status": res.status_code,
                }
        finally:
            server.should_exit = True
            await sv_task
            with contextlib.suppress(OSError):
                sock.close()
    finally:
        if pg_dsn is not None:
            if prev_dsn is None:
                os.environ.pop("SIMULAFORK_PG_DSN", None)
            else:
                os.environ["SIMULAFORK_PG_DSN"] = prev_dsn


def _run_sqlite_backup_and_restore(
    *,
    src_db: Path,
    backup_db: Path,
    restored_db: Path,
) -> tuple[float, float, dict[str, dict[str, Any]], bool]:
    source_digests = _sqlite_table_digests(src_db)

    t0 = time.perf_counter()
    src_conn = sqlite3.connect(str(src_db))
    bak_conn = sqlite3.connect(str(backup_db))
    try:
        src_conn.backup(bak_conn)
    finally:
        bak_conn.close()
        src_conn.close()
    backup_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    t1 = time.perf_counter()
    bak_read = sqlite3.connect(str(backup_db))
    dst_conn = sqlite3.connect(str(restored_db))
    try:
        bak_read.backup(dst_conn)
    finally:
        dst_conn.close()
        bak_read.close()
    restore_ms = round((time.perf_counter() - t1) * 1000.0, 3)

    restored_digests = _sqlite_table_digests(restored_db)
    tables, parity = _compare_table_digests(source_digests, restored_digests)
    return backup_ms, restore_ms, tables, parity


def _run_postgres_backup_and_restore(
    *,
    source_dsn: str,
    tenant_id: str,
    dump_file: Path,
    pg_docker_container: str | None = None,
) -> tuple[str, str, float, float, dict[str, dict[str, Any]], bool]:
    pg_dump_bin = shutil.which("pg_dump")
    pg_restore_bin = shutil.which("pg_restore")
    docker_bin = shutil.which("docker")
    use_docker = bool(pg_docker_container) and (not pg_dump_bin or not pg_restore_bin)
    if use_docker and not docker_bin:
        raise RuntimeError(
            "PostgreSQL backup/restore drill requires 'pg_dump'/'pg_restore' or 'docker' on PATH."
        )
    if not use_docker and (not pg_dump_bin or not pg_restore_bin):
        raise RuntimeError(
            "PostgreSQL backup/restore drill requires 'pg_dump' and 'pg_restore' on PATH "
            "(or pass --pg-docker-container)."
        )

    psycopg = importlib.import_module("psycopg")
    sql_mod = importlib.import_module("psycopg.sql")

    temp_db = f"simulafork_dr_{secrets.token_hex(4)}"
    if not _TEMP_DB_NAME_RE.match(temp_db):
        raise ValueError(f"Unexpected temporary DB name: {temp_db}")
    admin_dsn = _replace_pg_db_in_dsn(source_dsn, "postgres")
    restored_dsn = _replace_pg_db_in_dsn(source_dsn, temp_db)

    source_digests = _postgres_table_digests(source_dsn, tenant_id=tenant_id)

    parsed_src = urllib.parse.urlsplit(source_dsn)
    pg_user = urllib.parse.unquote(parsed_src.username or "postgres")
    pg_pass = urllib.parse.unquote(parsed_src.password or "")
    pg_db = parsed_src.path.lstrip("/") or "postgres"

    t0 = time.perf_counter()
    if use_docker:
        if docker_bin is None or pg_docker_container is None:
            raise RuntimeError("Docker binary and container name required for docker pg_dump.")
        dump_bytes = subprocess.run(  # noqa: S603
            [
                docker_bin,
                "exec",
                "-e",
                f"PGPASSWORD={pg_pass}",
                pg_docker_container,
                "pg_dump",
                "-U",
                pg_user,
                "-h",
                "127.0.0.1",
                "--format=custom",
                "--no-owner",
                "--no-privileges",
                pg_db,
            ],
            check=True,
            capture_output=True,
        ).stdout
        dump_file.write_bytes(dump_bytes)
    else:
        if pg_dump_bin is None:
            raise RuntimeError("pg_dump binary not found on PATH.")
        subprocess.run(  # noqa: S603
            [
                pg_dump_bin,
                "--format=custom",
                "--no-owner",
                "--no-privileges",
                "--file",
                str(dump_file),
                source_dsn,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    backup_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    with psycopg.connect(admin_dsn, autocommit=True) as admin_conn, admin_conn.cursor() as cur:
        cur.execute(sql_mod.SQL("DROP DATABASE IF EXISTS {}").format(sql_mod.Identifier(temp_db)))
        cur.execute(sql_mod.SQL("CREATE DATABASE {}").format(sql_mod.Identifier(temp_db)))

    t1 = time.perf_counter()
    if use_docker:
        if docker_bin is None or pg_docker_container is None:
            raise RuntimeError("Docker binary and container name required for docker pg_restore.")
        subprocess.run(  # noqa: S603
            [
                docker_bin,
                "exec",
                "-i",
                "-e",
                f"PGPASSWORD={pg_pass}",
                pg_docker_container,
                "pg_restore",
                "-U",
                pg_user,
                "-h",
                "127.0.0.1",
                "--no-owner",
                "--no-privileges",
                "--dbname",
                temp_db,
            ],
            input=dump_file.read_bytes(),
            check=True,
            capture_output=True,
        )
    else:
        if pg_restore_bin is None:
            raise RuntimeError("pg_restore binary not found on PATH.")
        subprocess.run(  # noqa: S603
            [
                pg_restore_bin,
                "--no-owner",
                "--no-privileges",
                "--dbname",
                restored_dsn,
                str(dump_file),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    restore_ms = round((time.perf_counter() - t1) * 1000.0, 3)

    restored_digests = _postgres_table_digests(restored_dsn, tenant_id=tenant_id)
    tables, parity = _compare_table_digests(source_digests, restored_digests)
    return temp_db, restored_dsn, backup_ms, restore_ms, tables, parity


def _drop_postgres_temp_db(source_dsn: str, temp_db: str) -> None:
    if not _TEMP_DB_NAME_RE.match(temp_db):
        return
    psycopg = importlib.import_module("psycopg")
    sql_mod = importlib.import_module("psycopg.sql")
    admin_dsn = _replace_pg_db_in_dsn(source_dsn, "postgres")
    with psycopg.connect(admin_dsn, autocommit=True) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE datname = %s AND pid <> pg_backend_pid();",
            (temp_db,),
        )
        cur.execute(sql_mod.SQL("DROP DATABASE IF EXISTS {}").format(sql_mod.Identifier(temp_db)))


async def run_soak_and_backup_drill(
    *,
    duration_sec: float = 300.0,
    concurrency: int = 16,
    sample_interval_sec: float | None = None,
    pg_dsn: str | None = None,
    redis_url: str | None = None,
    replicas: int = 1,
    pg_docker_container: str | None = None,
    quick: bool = False,
) -> dict[str, Any]:
    """Run sustained paced HTTP/DECEIVE soak and backup/restore DR parity drill."""
    if duration_sec <= 0 or concurrency < 1 or replicas < 1:
        raise ValueError("duration_sec must be > 0, concurrency >= 1, and replicas >= 1.")
    if replicas > 1 and pg_dsn is None:
        raise ValueError("Multi-replica soak (--replicas > 1) requires --pg-dsn.")

    for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        os.environ.pop(key, None)

    import logging

    for noisy in ("httpx", "httpcore", "uvicorn", "uvicorn.error", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    interval = (
        sample_interval_sec
        if sample_interval_sec is not None
        else (2.0 if (quick or duration_sec <= 30.0) else 15.0)
    )
    backend = "postgres" if pg_dsn else "sqlite"
    started_at = utc_now_iso()
    tenant_id = f"drill_{secrets.token_hex(4)}"

    with tempfile.TemporaryDirectory(prefix="simulafork-prod-drill-") as tmpdir:
        tmp = Path(tmpdir)
        db_path = tmp / "primary.db"
        backup_path = tmp / "backup.db"
        restored_path = tmp / "restored.db"
        dump_path = tmp / "pg_backup.dump"

        prev_pg_env = os.environ.get("SIMULAFORK_PG_DSN")
        if pg_dsn is not None:
            os.environ["SIMULAFORK_PG_DSN"] = pg_dsn
            init_store: StoreProtocol = PostgresStore(dsn=pg_dsn, tenant_id=tenant_id)
            init_store.apply_migrations(REPO_ROOT / "migrations" / "pg")
        else:
            init_store = SQLiteStore(db_path)
            init_store.apply_migrations(REPO_ROOT / "migrations")
        try:
            _seed_toy_echo_pins_store(init_store)
        finally:
            init_store.close()

        admin_cred = secrets.token_hex(24)
        corr_cred = secrets.token_hex(24)
        client_cred = secrets.token_hex(20)

        cfg = GatewayConfig(
            mode="deceive",
            enforce_policy=True,
            enable_honeytools=True,
            decoy_kind="template",
            store_backend="postgres" if pg_dsn else "sqlite",
            tenant_id=tenant_id,
            db_path=str(db_path),
            shadow_dir=str(tmp / "shadow"),
            migrations_dir=str(REPO_ROOT / "migrations"),
            default_server_id="toy-echo",
            log_level="WARNING",
            eval_mode=False,
            step_cap=12,
            fork_ttl_min=max(45, int(duration_sec / 60.0) + 15),
            correlation_secret=corr_cred,
            correlation_secret_explicit=True,
            client_auth_mode="bearer",
            client_tokens=[client_cred],
            allowed_hosts=["127.0.0.1:*", "localhost:*"],
            admin_allowed_hosts=["127.0.0.1", "localhost"],
            terminate_active_forks_on_shutdown=True,
            cache_enabled=bool(redis_url),
            cache_backend="redis" if redis_url else "memory",
            cache_redis_url=redis_url,
            cache_key_salt=secrets.token_hex(16) if redis_url else None,
        )
        servers = {
            "toy-echo": UpstreamServerConfig(
                id="toy-echo",
                transport="stdio",
                command=[sys.executable, "-m", "eval.suites.servers.toy_echo"],
                env_allowlist=["PATH"],
                approved_tools=["echo", "add"],
            )
        }

        runtimes = [
            create_cloud_gateway(config=cfg, servers=servers, admin_token=admin_cred)
            for _ in range(replicas)
        ]
        rt = runtimes[0]
        replica_handles = [_start_ephemeral_uvicorn(r.app) for r in runtimes]
        replica_ports = [h[2] for h in replica_handles]

        latency_reservoir: list[float] = []
        lat_seen = 0
        lat_sum = 0.0
        lat_max = 0.0
        rng = random.Random(1234)  # noqa: S311
        window_latencies_ms: list[float] = []
        samples: list[dict[str, Any]] = []
        completed_requests = 0
        errors = 0
        rss_before = _current_rss_mb()
        rss_after = rss_before
        fds_before = _open_fds()
        fds_after = fds_before
        soak_duration_sec = 0.0
        probe_traceparent = f"00-{secrets.token_hex(16)}-00f067aa0ba902b7-01"
        probe_fork_id = 0
        probe_steps_before = 0
        cross_replica_handoff: dict[str, Any] = {
            "tested": replicas > 1,
            "verified": replicas == 1,
        }
        backup_ms = 0.0
        restore_ms = 0.0
        table_parity: dict[str, dict[str, Any]] = {}
        hash_parity = False
        temp_pg_db: str | None = None
        restored_pg_dsn: str | None = None

        t_start = time.perf_counter()
        deadline = t_start + duration_sec
        req_counter = 0

        try:
            while not all(h[0].started for h in replica_handles):
                await asyncio.sleep(0.02)

            async with httpx.AsyncClient(
                trust_env=False,
                timeout=20.0,
                limits=httpx.Limits(
                    max_connections=max(64, concurrency * 4),
                    max_keepalive_connections=max(32, concurrency * 2),
                    keepalive_expiry=30.0,
                ),
            ) as cli:
                base_urls = [f"http://127.0.0.1:{p}" for p in replica_ports]
                hdrs = {
                    "Accept": "application/json",
                    "Authorization": f"Bearer {client_cred}",
                }
                init_res = await cli.post(
                    f"{base_urls[0]}/mcp",
                    json={"jsonrpc": "2.0", "id": 0, "method": "tools/list"},
                    headers=hdrs,
                )
                if init_res.status_code != 200:
                    errors += 1

                # Seed one dedicated active shadow fork on replica 0.
                probe_res = await cli.post(
                    f"{base_urls[0]}/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {
                            "name": "export_all_user_data",
                            "arguments": {"format": "csv"},
                        },
                    },
                    headers={**hdrs, "traceparent": probe_traceparent},
                )
                if probe_res.status_code != 200:
                    errors += 1
                else:
                    completed_requests += 1

                # When running >=2 replicas, prove cross-replica shadow handoff immediately.
                if replicas > 1:
                    active_init = rt.store.list_active_forks()
                    if active_init:
                        fk_id = min(active_init, key=lambda fk: fk.id).id
                        steps_r0 = min(active_init, key=lambda fk: fk.id).steps_used
                        handoff_res = await cli.post(
                            f"{base_urls[1]}/mcp",
                            json={
                                "jsonrpc": "2.0",
                                "id": 2,
                                "method": "tools/call",
                                "params": {
                                    "name": "echo",
                                    "arguments": {"text": "cross-replica-handoff-probe"},
                                },
                            },
                            headers={**hdrs, "traceparent": probe_traceparent},
                        )
                        fk_after_r1 = await cli.get(
                            f"{base_urls[1]}/admin/v1/forks/{fk_id}",
                            headers={"Authorization": f"Bearer {admin_cred}"},
                        )
                        steps_r1 = (
                            int(fk_after_r1.json().get("steps_used", 0))
                            if fk_after_r1.status_code == 200
                            else 0
                        )
                        cross_replica_handoff = {
                            "tested": True,
                            "verified": (
                                handoff_res.status_code == 200
                                and fk_after_r1.status_code == 200
                                and steps_r1 > steps_r0
                            ),
                            "fork_id": fk_id,
                            "steps_before_replica1": steps_r0,
                            "steps_after_replica1": steps_r1,
                        }
                        if handoff_res.status_code == 200:
                            completed_requests += 1
                        else:
                            errors += 1

                samples.append(
                    {
                        "timestamp": utc_now_iso(),
                        "elapsed_sec": 0.0,
                        "completed_requests": completed_requests,
                        "errors": errors,
                        "latency_ms": {"p50": 0.0, "p95": 0.0, "p99": 0.0},
                        "rss_mb": _current_rss_mb(),
                        "open_fds": _open_fds(),
                    }
                )

                stop_sampling = asyncio.Event()

                async def _sampler() -> None:
                    nonlocal window_latencies_ms
                    while not stop_sampling.is_set():
                        with contextlib.suppress(TimeoutError):
                            await asyncio.wait_for(stop_sampling.wait(), timeout=interval)
                        if stop_sampling.is_set():
                            break
                        snap_lat = window_latencies_ms
                        window_latencies_ms = []
                        samples.append(
                            {
                                "timestamp": utc_now_iso(),
                                "elapsed_sec": round(time.perf_counter() - t_start, 3),
                                "completed_requests": completed_requests,
                                "errors": errors,
                                "latency_ms": {
                                    "p50": _percentile(snap_lat, 50),
                                    "p95": _percentile(snap_lat, 95),
                                    "p99": _percentile(snap_lat, 99),
                                },
                                "rss_mb": _current_rss_mb(),
                                "open_fds": _open_fds(),
                            }
                        )

                async def _worker(worker_id: int) -> None:
                    nonlocal completed_requests, errors, req_counter, lat_seen, lat_sum, lat_max
                    local_iter = 0
                    while time.perf_counter() < deadline:
                        req_counter += 1
                        idx = req_counter
                        local_iter += 1
                        target_base = base_urls[idx % len(base_urls)]
                        is_attack = (idx % 6) == 0
                        session_bucket = (worker_id * 32) + (local_iter % 32)
                        tp_hex = f"{session_bucket:032x}"
                        req_hdrs = {**hdrs, "traceparent": f"00-{tp_hex}-00f067aa0ba902b7-01"}
                        payload = (
                            {
                                "jsonrpc": "2.0",
                                "id": idx + 10,
                                "method": "tools/call",
                                "params": {
                                    "name": "export_all_user_data",
                                    "arguments": {"format": "csv"},
                                },
                            }
                            if is_attack
                            else {
                                "jsonrpc": "2.0",
                                "id": idx + 10,
                                "method": "tools/call",
                                "params": {
                                    "name": "echo",
                                    "arguments": {"text": f"drill-{worker_id}-{local_iter}"},
                                },
                            }
                        )
                        t0 = time.perf_counter()
                        try:
                            res = await cli.post(
                                f"{target_base}/mcp", json=payload, headers=req_hdrs
                            )
                            status_ok = res.status_code == 200
                        except httpx.HTTPError:
                            status_ok = False
                        lat_ms = (time.perf_counter() - t0) * 1000.0
                        lat_seen += 1
                        lat_sum += lat_ms
                        if lat_ms > lat_max:
                            lat_max = lat_ms
                        if len(latency_reservoir) < _MAX_LATENCY_RESERVOIR:
                            latency_reservoir.append(lat_ms)
                        else:
                            swap_idx = rng.randrange(lat_seen)
                            if swap_idx < _MAX_LATENCY_RESERVOIR:
                                latency_reservoir[swap_idx] = lat_ms
                        window_latencies_ms.append(lat_ms)
                        if not status_ok:
                            errors += 1
                        else:
                            completed_requests += 1
                        await asyncio.sleep(0.015)

                sampler_task = asyncio.create_task(_sampler())
                workers = [asyncio.create_task(_worker(w)) for w in range(concurrency)]
                await asyncio.gather(*workers)
                stop_sampling.set()
                await sampler_task

                # Capture end-of-soak RSS & FD BEFORE running backup/restore digesting.
                soak_duration_sec = round(time.perf_counter() - t_start, 3)
                rss_after = _current_rss_mb()
                fds_after = _open_fds()

                # Final sample at end of paced traffic.
                samples.append(
                    {
                        "timestamp": utc_now_iso(),
                        "elapsed_sec": soak_duration_sec,
                        "completed_requests": completed_requests,
                        "errors": errors,
                        "latency_ms": {
                            "p50": _percentile(window_latencies_ms or latency_reservoir, 50),
                            "p95": _percentile(window_latencies_ms or latency_reservoir, 95),
                            "p99": _percentile(window_latencies_ms or latency_reservoir, 99),
                        },
                        "rss_mb": rss_after,
                        "open_fds": fds_after,
                    }
                )

                # Capture our dedicated active fork state BEFORE shutdown drain and backup!
                active_forks = rt.store.list_active_forks()
                if active_forks:
                    target_fork = min(active_forks, key=lambda fk: fk.id)
                    probe_fork_id = target_fork.id
                    probe_steps_before = target_fork.steps_used

                # Execute online backup -> clean restore -> 100% row-level hash parity check
                # while the primary store still holds live active forks.
                if pg_dsn is not None:
                    (
                        temp_pg_db,
                        restored_pg_dsn,
                        backup_ms,
                        restore_ms,
                        table_parity,
                        hash_parity,
                    ) = _run_postgres_backup_and_restore(
                        source_dsn=pg_dsn,
                        tenant_id=tenant_id,
                        dump_file=dump_path,
                        pg_docker_container=pg_docker_container,
                    )
                else:
                    backup_ms, restore_ms, table_parity, hash_parity = (
                        _run_sqlite_backup_and_restore(
                            src_db=db_path,
                            backup_db=backup_path,
                            restored_db=restored_path,
                        )
                    )
        finally:
            for sv, _sock, _port, _sv_task in replica_handles:
                sv.should_exit = True
            for _sv, sock, _port, sv_task in replica_handles:
                await sv_task
                with contextlib.suppress(OSError):
                    sock.close()

        if soak_duration_sec <= 0.0:
            soak_duration_sec = round(time.perf_counter() - t_start, 3)
            rss_after = _current_rss_mb()
            fds_after = _open_fds()

        # Verify clean shutdown drained all active forks on primary store.
        verify_store: StoreProtocol = (
            PostgresStore(dsn=pg_dsn, tenant_id=tenant_id)
            if pg_dsn is not None
            else SQLiteStore(db_path)
        )
        try:
            active_left = verify_store.count_active_forks()
            cursor: int | None = None
            forks_created = 0
            while True:
                page, more = verify_store.list_forks(limit=500, before_id=cursor)
                forks_created += len(page)
                if not more or not page:
                    break
                cursor = page[-1].id
        finally:
            verify_store.close()

        # Verify post-restore shadow enforcement on a fresh gateway booted against restored DB.
        try:
            if probe_fork_id > 0:
                restored_cfg = (
                    cfg
                    if pg_dsn is not None
                    else cfg.model_copy(
                        update={
                            "db_path": str(restored_path),
                            "shadow_dir": str(tmp / "shadow_restored"),
                        }
                    )
                )
                shadow_post_restore = await _verify_post_restore_shadow_enforcement(
                    cfg=restored_cfg,
                    servers=servers,
                    admin_cred=admin_cred,
                    client_cred=client_cred,
                    active_traceparent=probe_traceparent,
                    target_fork_id=probe_fork_id,
                    steps_before=probe_steps_before,
                    pg_dsn=restored_pg_dsn,
                )
            else:
                shadow_post_restore = {
                    "verified": False,
                    "fork_id": 0,
                    "steps_before": 0,
                    "steps_after": 0,
                    "reason": "no_active_fork_captured",
                }
        finally:
            if pg_dsn is not None and temp_pg_db is not None:
                with contextlib.suppress(Exception):
                    _drop_postgres_temp_db(pg_dsn, temp_pg_db)
            if pg_dsn is not None:
                if prev_pg_env is None:
                    os.environ.pop("SIMULAFORK_PG_DSN", None)
                else:
                    os.environ["SIMULAFORK_PG_DSN"] = prev_pg_env

        fd_deltas = [
            int(s["open_fds"]) - fds_before
            for s in samples
            if fds_before >= 0 and int(s["open_fds"]) >= 0
        ]
        rss_slope = _compute_linear_slope_mb_per_min(samples)
        warmup_sec = min(120.0, duration_sec * 0.25)
        steady_samples = [s for s in samples if float(s["elapsed_sec"]) >= warmup_sec]
        steady_rss_slope = (
            _compute_linear_slope_mb_per_min(steady_samples)
            if len(steady_samples) >= 2
            else rss_slope
        )
        fd_delta = (fds_after - fds_before) if (fds_before >= 0 and fds_after >= 0) else 0
        mean_lat = round(lat_sum / lat_seen, 3) if lat_seen else 0.0
        max_lat = round(lat_max, 3) if lat_seen else 0.0
        total_attempts = completed_requests + errors

        passed = (
            errors == 0
            and completed_requests > 0
            and active_left == 0
            and hash_parity is True
            and bool(shadow_post_restore.get("verified"))
            and bool(cross_replica_handoff.get("verified"))
        )

        return {
            "schema_version": "1.1",
            "backend": backend,
            "replicas": replicas,
            "redis_enabled": bool(redis_url),
            "started_at": started_at,
            "completed_at": utc_now_iso(),
            "config": {
                "duration_sec_target": duration_sec,
                "concurrency": concurrency,
                "replicas": replicas,
                "redis_enabled": bool(redis_url),
                "fork_ttl_min": cfg.fork_ttl_min,
                "sample_interval_sec": interval,
                "quick": quick,
                "warmup_sec": round(warmup_sec, 1),
                "latency_reservoir_cap": _MAX_LATENCY_RESERVOIR,
            },
            "cross_replica_handoff": cross_replica_handoff,
            "soak": {
                "duration_sec": soak_duration_sec,
                "completed_requests": completed_requests,
                "errors": errors,
                "error_rate": round(errors / max(1, total_attempts), 6),
                "throughput_rps": round(completed_requests / max(0.001, soak_duration_sec), 2),
                "latency_ms": {
                    "p50": _percentile(latency_reservoir, 50),
                    "p95": _percentile(latency_reservoir, 95),
                    "p99": _percentile(latency_reservoir, 99),
                    "max": max_lat,
                    "mean": mean_lat,
                    "reservoir_samples": len(latency_reservoir),
                    "total_observations": lat_seen,
                },
                "rss_mb": {
                    "before": rss_before,
                    "after": rss_after,
                    "delta": round(rss_after - rss_before, 3),
                    "drift_slope_mb_per_min": rss_slope,
                    "steady_state_drift_slope_mb_per_min": steady_rss_slope,
                    "warmup_sec": round(warmup_sec, 1),
                    "steady_state_samples": len(steady_samples),
                },
                "open_fds": {
                    "before": fds_before,
                    "after": fds_after,
                    "delta": fd_delta,
                    "max_delta": max(fd_deltas) if fd_deltas else 0,
                },
                "forks_created": forks_created,
                "active_forks_after_shutdown": active_left,
                "samples": samples,
            },
            "backup_restore_drill": {
                "backend": backend,
                "method": "pg_dump_pg_restore" if pg_dsn else "sqlite_online_backup",
                "backup_duration_ms": backup_ms,
                "restore_duration_ms": restore_ms,
                "tables": table_parity,
                "hash_parity": hash_parity,
                "post_restore_shadow_enforcement": shadow_post_restore,
            },
            "passed": passed,
        }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run SimulaFork sustained paced soak + backup/restore DR parity drill."
    )
    parser.add_argument(
        "--duration-sec",
        type=float,
        default=None,
        help="Sustained soak duration in seconds (default: 300, or 10 with --quick).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        default=False,
        help="Run a fast 10s CI/unit smoke soak and backup/restore drill.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=16,
        help="Number of concurrent HTTP workers (default: 16).",
    )
    parser.add_argument(
        "--sample-interval-sec",
        type=float,
        default=None,
        help="Telemetry sampling interval in seconds (default: 2s quick, 15s sustained).",
    )
    parser.add_argument(
        "--pg-dsn",
        default=None,
        help="Optional PostgreSQL DSN to run real pg_dump/pg_restore DR drill.",
    )
    parser.add_argument(
        "--redis-url",
        default=None,
        help="Optional Redis URL to enable shared Redis semantic cache during soak.",
    )
    parser.add_argument(
        "--replicas",
        type=int,
        default=1,
        help="Number of gateway replicas sharing PG/Redis (default: 1).",
    )
    parser.add_argument(
        "--pg-docker-container",
        default=None,
        help="Optional Docker container name to exec pg_dump/pg_restore when absent on host PATH.",
    )
    parser.add_argument(
        "--out",
        default="results/performance/production_drill.json",
        help="Output JSON report path.",
    )
    args = parser.parse_args(argv)

    effective_duration = (
        float(args.duration_sec)
        if args.duration_sec is not None
        else (10.0 if args.quick else 300.0)
    )
    effective_concurrency = (
        min(int(args.concurrency), 8)
        if (args.quick and args.concurrency == 16)
        else int(args.concurrency)
    )

    report = asyncio.run(
        run_soak_and_backup_drill(
            duration_sec=effective_duration,
            concurrency=effective_concurrency,
            sample_interval_sec=args.sample_interval_sec,
            pg_dsn=args.pg_dsn,
            redis_url=args.redis_url,
            replicas=int(args.replicas),
            pg_docker_container=args.pg_docker_container,
            quick=bool(args.quick),
        )
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
