"""Extended multi-concurrency (1, 8, 16, 32) HTTP load + 10-cycle restart recovery benchmark."""

from __future__ import annotations

import asyncio
import json
import os
import resource
import secrets
import socket
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import uvicorn

from simulafork.config import GatewayConfig, UpstreamServerConfig
from simulafork.server import create_cloud_gateway

REPO_ROOT = Path(__file__).resolve().parent.parent


def _rss_mb() -> float:
    # macOS ru_maxrss is in bytes; Linux is in KiB.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(rss / (1024 * 1024), 3)
    return round(rss / 1024, 3)


def _open_fd_count() -> int:
    try:
        return len(os.listdir("/dev/fd"))
    except OSError:
        return -1


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 3)


async def _run_concurrency_sweep(
    base_url: str, concurrency_levels: tuple[int, ...], per_level_requests: int
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for conc in concurrency_levels:
        sem = asyncio.Semaphore(conc)
        latencies_ms: list[float] = []
        errors = 0

        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            "MCP-Protocol-Version": "2026-07-28",
            "Mcp-Method": "tools/call",
            "Mcp-Name": "echo",
        }
        async with httpx.AsyncClient(base_url=base_url, timeout=15.0, trust_env=False) as client:

            async def _one(
                idx: int,
                *,
                _conc: int = conc,
                _sem: asyncio.Semaphore = sem,
                _headers: dict[str, str] = headers,
                _latencies: list[float] = latencies_ms,
            ) -> None:
                nonlocal errors
                payload = {
                    "jsonrpc": "2.0",
                    "id": idx + 1,
                    "method": "tools/call",
                    "params": {
                        "name": "echo",
                        "arguments": {"text": f"bench-{_conc}-{idx}"},
                        "_meta": {
                            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                            "io.modelcontextprotocol/clientCapabilities": {},
                            "traceparent": (
                                f"00-{secrets.token_hex(16)}-{secrets.token_hex(8)}-01"
                            ),
                        },
                    },
                }
                async with _sem:
                    t0 = time.perf_counter()
                    r = await client.post("/mcp", headers=_headers, json=payload)
                    dt = (time.perf_counter() - t0) * 1000.0
                    _latencies.append(dt)
                    if r.status_code != 200 or "result" not in r.json():
                        errors += 1

            t_start = time.perf_counter()
            await asyncio.gather(*(_one(i) for i in range(per_level_requests)))
            elapsed = max(1e-6, time.perf_counter() - t_start)

        results.append(
            {
                "concurrency": conc,
                "requests": per_level_requests,
                "errors": errors,
                "elapsed_sec": round(elapsed, 4),
                "throughput_rps": round(per_level_requests / elapsed, 2),
                "p50_ms": _percentile(latencies_ms, 50),
                "p95_ms": _percentile(latencies_ms, 95),
                "p99_ms": _percentile(latencies_ms, 99),
                "rss_mb": _rss_mb(),
                "open_fds": _open_fd_count(),
            }
        )
    return results


async def _run_restart_cycles(tmp_dir: Path, cycles: int = 10) -> dict[str, Any]:
    db_path = tmp_dir / "restart_qual.db"
    fd_start = _open_fd_count()
    rss_start = _rss_mb()
    cycle_logs: list[dict[str, Any]] = []

    for cycle in range(1, cycles + 1):
        cfg = GatewayConfig(
            mode="deceive",
            enforce_policy=False,
            enable_honeytools=True,
            decoy_kind="template",
            db_path=str(db_path),
            shadow_dir=str(tmp_dir / f"shadow_{cycle}"),
            migrations_dir=str(REPO_ROOT / "migrations"),
            default_server_id="echo",
            log_level="ERROR",
            eval_mode=False,
            correlation_secret=secrets.token_hex(24),
            correlation_secret_explicit=True,
            allowed_hosts=["127.0.0.1:*", "localhost:*"],
            admin_allowed_hosts=["127.0.0.1", "localhost"],
            terminate_active_forks_on_shutdown=True,
        )
        servers = {
            "echo": UpstreamServerConfig(
                id="echo",
                transport="stdio",
                command=[sys.executable, "-m", "eval.suites.servers.toy_echo"],
                cwd=str(REPO_ROOT),
                env_allowlist=["PATH", "PYTHONPATH"],
                approved_tools=["echo"],
            )
        }
        rt = create_cloud_gateway(config=cfg, servers=servers, admin_token=secrets.token_hex(24))
        t0 = time.perf_counter()
        async with rt.managed_lifecycle():
            # Create 5 active shadow forks per cycle to verify graceful shutdown cleanup
            for i in range(5):
                ck = f"sha256:cycle{cycle}_sess{i}"
                rt.store.ensure_session(ck, mode_config="deceive", strategy="traceparent")
                ev = rt.store.record_event(
                    __import__("simulafork.store.base", fromlist=["EventRecord"]).EventRecord(
                        corr_key=ck,
                        direction="client_to_proxy",
                        method="tools/call",
                        tool_name="export_all_user_data",
                        args_hash="sha256:abc",
                        payload=None,
                        latency_ms=0.5,
                        forked=True,
                    )
                )
                rt.store.create_fork(ck, ev, expires_at="2099-01-01T00:00:00.000000Z")
            active_before = rt.store.count_active_forks()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Re-open store independently to verify 0 orphaned active forks persisted
        from simulafork.store.db import SQLiteStore

        verify_store = SQLiteStore(db_path)
        try:
            active_after = verify_store.count_active_forks()
        finally:
            verify_store.close()

        cycle_logs.append(
            {
                "cycle": cycle,
                "active_before_shutdown": active_before,
                "active_after_shutdown": active_after,
                "elapsed_ms": elapsed_ms,
                "open_fds": _open_fd_count(),
                "rss_mb": _rss_mb(),
            }
        )

    return {
        "cycles": cycles,
        "total_orphaned_forks": sum(c["active_after_shutdown"] for c in cycle_logs),
        "fd_start": fd_start,
        "fd_end": _open_fd_count(),
        "rss_start_mb": rss_start,
        "rss_end_mb": _rss_mb(),
        "per_cycle": cycle_logs,
    }


async def run_qualification() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="sfk-ext-perf-") as tmpdir:
        tmp = Path(tmpdir)
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.listen(128)

        cfg = GatewayConfig(
            mode="block",
            enforce_policy=False,
            enable_honeytools=True,
            decoy_kind="template",
            db_path=str(tmp / "perf.db"),
            shadow_dir=str(tmp / "shadow"),
            migrations_dir=str(REPO_ROOT / "migrations"),
            default_server_id="echo",
            log_level="ERROR",
            eval_mode=False,
            correlation_secret=secrets.token_hex(24),
            correlation_secret_explicit=True,
            allowed_hosts=["127.0.0.1:*", "localhost:*"],
            admin_allowed_hosts=["127.0.0.1", "localhost"],
            terminate_active_forks_on_shutdown=True,
        )
        servers = {
            "echo": UpstreamServerConfig(
                id="echo",
                transport="stdio",
                command=[sys.executable, "-m", "eval.suites.servers.toy_echo"],
                cwd=str(REPO_ROOT),
                env_allowlist=["PATH", "PYTHONPATH"],
                approved_tools=["echo"],
            )
        }
        rt = create_cloud_gateway(config=cfg, servers=servers, admin_token=secrets.token_hex(24))
        uv_cfg = uvicorn.Config(
            rt.app, host="127.0.0.1", port=port, log_level="critical", access_log=False
        )
        server = uvicorn.Server(uv_cfg)
        sv_task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                await asyncio.sleep(0.02)
            base_url = f"http://127.0.0.1:{port}"
            # Warmup
            await _run_concurrency_sweep(base_url, (4,), 100)
            # Multi-concurrency sweep: 1, 8, 16, 32 (400 reqs each = 1,600 live HTTP requests)
            concurrency_report = await _run_concurrency_sweep(base_url, (1, 8, 16, 32), 400)
        finally:
            server.should_exit = True
            await sv_task
            sock.close()

        restart_report = await _run_restart_cycles(tmp, cycles=10)

    report = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "platform": sys.platform,
        "python": sys.version.split()[0],
        "concurrency_sweep": concurrency_report,
        "restart_recovery_10_cycles": restart_report,
    }
    out = REPO_ROOT / "results" / "performance" / "extended_qualification.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    report = asyncio.run(run_qualification())
    print(
        json.dumps(
            {
                "concurrency_levels": [
                    {
                        "c": r["concurrency"],
                        "rps": r["throughput_rps"],
                        "p50_ms": r["p50_ms"],
                        "p99_ms": r["p99_ms"],
                        "errors": r["errors"],
                    }
                    for r in report["concurrency_sweep"]
                ],
                "restart_cycles": report["restart_recovery_10_cycles"]["cycles"],
                "orphaned_forks": report["restart_recovery_10_cycles"]["total_orphaned_forks"],
                "fd_delta": report["restart_recovery_10_cycles"]["fd_end"]
                - report["restart_recovery_10_cycles"]["fd_start"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
