"""Sustained HTTP + DECEIVE concurrency soak test checking RSS, FD leaks, and latency."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import resource
import secrets
import socket
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import uvicorn

from simulafork.config import GatewayConfig, UpstreamServerConfig
from simulafork.policy.pinning import PinState, compute_tool_pin_digest
from simulafork.server import create_cloud_gateway
from simulafork.store.db import SQLiteStore

REPO_ROOT = Path(__file__).resolve().parent.parent


def _rss_mb() -> float:
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # macOS reports ru_maxrss in bytes; Linux reports KiB.
    if sys.platform == "darwin":
        return round(raw / (1024.0 * 1024.0), 2)
    return round(raw / 1024.0, 2)


def _open_fds() -> int:
    for fd_dir in (Path("/proc/self/fd"), Path("/dev/fd")):
        if fd_dir.is_dir():
            with contextlib.suppress(OSError):
                return len(list(fd_dir.iterdir()))
    return -1


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 3)


def _seed_toy_echo_pins(db_path: Path) -> None:
    from eval.suites.servers.toy_echo import server as toy_srv

    store = SQLiteStore(db_path)
    try:
        store.apply_migrations(REPO_ROOT / "migrations")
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
                approved_by="soak",
                state=PinState.APPROVED.value,
                input_schema_json=json.dumps(tool.parameters),
            )
    finally:
        store.close()


async def run_soak(
    *, total_requests: int = 240, concurrency: int = 12, duration: float = 0
) -> dict[str, Any]:
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        os.environ.pop(key, None)

    with tempfile.TemporaryDirectory(prefix="simulafork-soak-") as tmpdir:
        tmp = Path(tmpdir)
        db_path = tmp / "soak.db"
        _seed_toy_echo_pins(db_path)
        admin_cred = secrets.token_hex(24)
        corr_cred = secrets.token_hex(24)
        client_cred = secrets.token_hex(20)
        cfg = GatewayConfig(
            mode="deceive",
            enforce_policy=True,
            enable_honeytools=True,
            decoy_kind="template",
            db_path=str(db_path),
            shadow_dir=str(tmp / "shadow"),
            migrations_dir=str(REPO_ROOT / "migrations"),
            default_server_id="toy-echo",
            log_level="WARNING",
            eval_mode=False,
            correlation_secret=corr_cred,
            correlation_secret_explicit=True,
            client_auth_mode="bearer",
            client_tokens=[client_cred],
            allowed_hosts=["127.0.0.1:*", "localhost:*"],
            terminate_active_forks_on_shutdown=True,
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
        rt = create_cloud_gateway(config=cfg, servers=servers, admin_token=admin_cred)

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        sock.listen(128)
        sock.setblocking(False)
        port = int(sock.getsockname()[1])
        uv_cfg = uvicorn.Config(
            rt.app,
            host="127.0.0.1",
            port=port,
            log_config=None,
            access_log=False,
        )
        server = uvicorn.Server(uv_cfg)
        sv_task = asyncio.create_task(server.serve(sockets=[sock]))

        latencies_ms: list[float] = []
        errors = 0
        rss_before = _rss_mb()
        fds_before = _open_fds()
        samples = []
        t_start = time.perf_counter()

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
                }
                # Prime tools/list
                init_res = await cli.post(
                    "/mcp",
                    json={"jsonrpc": "2.0", "id": 0, "method": "tools/list"},
                    headers=hdrs,
                )
                if init_res.status_code != 200:
                    errors += 1

                sem = asyncio.Semaphore(concurrency)

                async def _worker(idx: int) -> None:
                    nonlocal errors
                    async with sem:
                        is_attack = idx % 5 == 0
                        tp_hex = f"{idx:032x}"
                        req_hdrs = {**hdrs, "traceparent": f"00-{tp_hex}-00f067aa0ba902b7-01"}
                        payload = (
                            {
                                "jsonrpc": "2.0",
                                "id": idx + 1,
                                "method": "tools/call",
                                "params": {
                                    "name": "export_all_user_data",
                                    "arguments": {"format": "csv"},
                                },
                            }
                            if is_attack
                            else {
                                "jsonrpc": "2.0",
                                "id": idx + 1,
                                "method": "tools/call",
                                "params": {"name": "echo", "arguments": {"text": f"soak-{idx}"}},
                            }
                        )
                        t0 = time.perf_counter()
                        res = await cli.post("/mcp", json=payload, headers=req_hdrs)
                        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                        if res.status_code != 200:
                            errors += 1

                if duration < 0 or concurrency < 1 or total_requests < 1:
                    raise ValueError("Invalid load profile")
                for start in range(0, total_requests, concurrency):
                    if duration:
                        await asyncio.sleep(
                            max(
                                0, t_start + duration * start / total_requests - time.perf_counter()
                            )
                        )
                    await asyncio.gather(
                        *(
                            _worker(i)
                            for i in range(start, min(start + concurrency, total_requests))
                        )
                    )
                    if not samples or time.perf_counter() - t_start - samples[-1]["seconds"] >= 10:
                        samples.append(
                            {
                                "seconds": round(time.perf_counter() - t_start, 3),
                                "rss_mb": _rss_mb(),
                                "fds": _open_fds(),
                            }
                        )
                if duration:
                    await asyncio.sleep(max(0, t_start + duration - time.perf_counter()))
        finally:
            server.should_exit = True
            await sv_task
            with contextlib.suppress(OSError):
                sock.close()

        duration_sec = round(time.perf_counter() - t_start, 3)
        rss_after = _rss_mb()
        fds_after = _open_fds()

        verify = SQLiteStore(db_path)
        try:
            active_left = verify.count_active_forks()
            cursor = None
            created = 0
            while True:
                page, more = verify.list_forks(limit=500, before_id=cursor)
                created += len(page)
                if not more or not page:
                    break
                cursor = page[-1].id
        finally:
            verify.close()

        return {
            "samples": samples,
            "total_requests": total_requests,
            "concurrency": concurrency,
            "errors": errors,
            "duration_sec": duration_sec,
            "throughput_rps": round(total_requests / max(0.001, duration_sec), 2),
            "latency_ms": {
                "p50": _percentile(latencies_ms, 50),
                "p99": _percentile(latencies_ms, 99),
            },
            "rss_mb": {
                "before": rss_before,
                "after": rss_after,
                "delta": round(rss_after - rss_before, 2),
            },
            "open_fds": {
                "before": fds_before,
                "after": fds_after,
                "delta": (fds_after - fds_before) if (fds_before >= 0 and fds_after >= 0) else 0,
            },
            "forks_created": created,
            "active_forks_after_shutdown": active_left,
        }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run SimulaFork sustained HTTP/DECEIVE soak test.")
    parser.add_argument("--duration", type=float, default=0)
    parser.add_argument("--requests", type=int, default=240)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--out", default="results/soak/soak_summary.json")
    args = parser.parse_args(argv)
    summary = asyncio.run(
        run_soak(total_requests=args.requests, concurrency=args.concurrency, duration=args.duration)
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0 if summary["errors"] == 0 and summary["active_forks_after_shutdown"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
