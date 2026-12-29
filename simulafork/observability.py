"""Thread-safe Prometheus text-format metrics registry (zero secrets or high-cardinality labels)."""

from __future__ import annotations

import threading
from collections import defaultdict

_DURATION_BUCKETS: tuple[float, ...] = (
    0.001,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
)


def _esc(val: str) -> str:
    return val.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class MetricsRegistry:
    """In-process Prometheus exposition metrics collector for SimulaFork."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: dict[tuple[str, str, str], int] = defaultdict(int)
        self._duration_buckets: dict[tuple[str, float], int] = defaultdict(int)
        self._duration_sum: dict[str, float] = defaultdict(float)
        self._duration_count: dict[str, int] = defaultdict(int)
        self._upstream_errors: dict[tuple[str, str], int] = defaultdict(int)
        self._alerts: dict[tuple[str, str], int] = defaultdict(int)
        self._fake_world_suspected: dict[str, int] = defaultdict(int)
        self._ifc_handles_sealed: dict[str, int] = defaultdict(int)
        self._ifc_violations: dict[str, int] = defaultdict(int)
        self._active_forks: int = 0

    def observe_request(
        self,
        *,
        mode: str,
        verdict: str,
        action: str,
        duration_sec: float,
    ) -> None:
        d = max(0.0, float(duration_sec))
        with self._lock:
            self._requests[(mode, verdict, action)] += 1
            self._duration_sum[mode] += d
            self._duration_count[mode] += 1
            for bound in _DURATION_BUCKETS:
                if d <= bound:
                    self._duration_buckets[(mode, bound)] += 1

    def observe_upstream_error(self, *, server_id: str, code: str) -> None:
        with self._lock:
            self._upstream_errors[(server_id, code)] += 1

    def observe_alert(self, *, kind: str, severity: str) -> None:
        with self._lock:
            self._alerts[(kind, severity)] += 1

    def observe_fake_world_suspected(self, *, detector: str = "suspicion") -> None:
        with self._lock:
            self._fake_world_suspected[detector] += 1

    def observe_ifc_handle_sealed(self, *, kind: str, count: int = 1) -> None:
        with self._lock:
            self._ifc_handles_sealed[kind] += max(0, int(count))

    def observe_ifc_violation(self, *, reason: str) -> None:
        with self._lock:
            self._ifc_violations[reason] += 1

    def set_active_forks(self, count: int) -> None:
        with self._lock:
            self._active_forks = max(0, int(count))

    def render_prometheus(self, *, active_forks: int | None = None) -> str:
        with self._lock:
            forks_val = self._active_forks if active_forks is None else max(0, int(active_forks))
            lines: list[str] = [
                "# HELP simulafork_requests_total Total MCP requests processed by gateway.",
                "# TYPE simulafork_requests_total counter",
            ]
            for (mode, verdict, action), count in sorted(self._requests.items()):
                lines.append(
                    f'simulafork_requests_total{{mode="{_esc(mode)}",'
                    f'verdict="{_esc(verdict)}",action="{_esc(action)}"}} {count}'
                )

            lines.extend(
                [
                    "# HELP simulafork_request_duration_seconds Gateway request handling latency.",
                    "# TYPE simulafork_request_duration_seconds histogram",
                ]
            )
            for mode in sorted(self._duration_count.keys()):
                for bound in _DURATION_BUCKETS:
                    b_count = self._duration_buckets.get((mode, bound), 0)
                    lines.append(
                        f'simulafork_request_duration_seconds_bucket{{mode="{_esc(mode)}",'
                        f'le="{bound}"}} {b_count}'
                    )
                total_cnt = self._duration_count[mode]
                total_sum = self._duration_sum[mode]
                lines.append(
                    f'simulafork_request_duration_seconds_bucket{{mode="{_esc(mode)}",'
                    f'le="+Inf"}} {total_cnt}'
                )
                lines.append(
                    f'simulafork_request_duration_seconds_sum{{mode="{_esc(mode)}"}} '
                    f"{total_sum:.6f}"
                )
                lines.append(
                    f'simulafork_request_duration_seconds_count{{mode="{_esc(mode)}"}} {total_cnt}'
                )

            lines.extend(
                [
                    "# HELP simulafork_active_forks Currently active DECEIVE shadow forks.",
                    "# TYPE simulafork_active_forks gauge",
                    f"simulafork_active_forks {forks_val}",
                    "# HELP simulafork_upstream_errors_total Total upstream errors/timeouts.",
                    "# TYPE simulafork_upstream_errors_total counter",
                ]
            )
            for (srv, code), count in sorted(self._upstream_errors.items()):
                lines.append(
                    f'simulafork_upstream_errors_total{{server_id="{_esc(srv)}",'
                    f'code="{_esc(code)}"}} {count}'
                )

            lines.extend(
                [
                    "# HELP simulafork_alerts_total Total security alerts raised.",
                    "# TYPE simulafork_alerts_total counter",
                ]
            )
            for (kind, sev), count in sorted(self._alerts.items()):
                lines.append(
                    f'simulafork_alerts_total{{kind="{_esc(kind)}",severity="{_esc(sev)}"}} {count}'
                )

            lines.extend(
                [
                    "# HELP simulafork_fake_world_suspected_total "
                    "Total events where overt fake-world/decoy probing was detected.",
                    "# TYPE simulafork_fake_world_suspected_total counter",
                ]
            )
            for detector, count in sorted(self._fake_world_suspected.items()):
                lines.append(
                    f'simulafork_fake_world_suspected_total{{detector="{_esc(detector)}"}} {count}'
                )
            if self._ifc_handles_sealed or self._ifc_violations:
                lines.extend(
                    [
                        "# HELP simulafork_ifc_handles_sealed_total "
                        "Total opaque handles sealed at the MCP proxy boundary.",
                        "# TYPE simulafork_ifc_handles_sealed_total counter",
                    ]
                )
                for kind, count in sorted(self._ifc_handles_sealed.items()):
                    lines.append(
                        f'simulafork_ifc_handles_sealed_total{{kind="{_esc(kind)}"}} {count}'
                    )
                lines.extend(
                    [
                        "# HELP simulafork_ifc_violations_total "
                        "Total IFC taint/exfiltration violations caught at the proxy boundary.",
                        "# TYPE simulafork_ifc_violations_total counter",
                    ]
                )
                for reason, count in sorted(self._ifc_violations.items()):
                    lines.append(
                        f'simulafork_ifc_violations_total{{reason="{_esc(reason)}"}} {count}'
                    )
            return "\n".join(lines) + "\n"
