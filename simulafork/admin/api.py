"""Admin HTTP API and operator review UI built on Starlette (docs/API.md §2)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import html
import inspect
import json
import logging
import secrets
import time
import urllib.parse
import uuid
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import (
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from simulafork import __version__
from simulafork.admin.rbac import (
    AdminRole,
    AuthenticatedPrincipal,
    CsrfTokenManager,
    RoleAuthenticator,
    has_permission,
)
from simulafork.admin.replay import build_fork_replay
from simulafork.admin.ui import (
    render_fork_replay_studio,
    render_fork_trace_page,
    render_login_page,
    render_review_dashboard,
    render_session_detail_page,
)
from simulafork.config import GatewayConfig, ModeName
from simulafork.modes.controller import RuntimeModeState
from simulafork.shadow.transaction import BufferedCall, ShadowTransactionManager
from simulafork.store.base import (
    AlertRecord,
    EventRecord,
    ForkRecord,
    OutboxRecord,
    ShadowArtifactRecord,
    StoreProtocol,
    ToolPinRow,
    utc_now_iso,
)

ReleaseExecutor = Callable[[OutboxRecord], str | Awaitable[str]]

_ALLOWED_BIND_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
_CSRF_COOKIE_NAME = "sfk_csrf"
_SESSION_COOKIE_NAME = "sfk_session"
_SESSION_TTL_SEC = 3600
_UI_SECURITY_HEADERS: dict[str, str] = {
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'unsafe-inline'; "
        "form-action 'self'; frame-ancestors 'none'; base-uri 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}
_API_SECURITY_HEADERS: dict[str, str] = {
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'; base-uri 'none'",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}
_MUTATING_HTTP_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_DEMO_GUARDED_PREFIXES = ("/admin", "/api", "/replay")


def _demo_readonly_response() -> JSONResponse:
    return JSONResponse(
        {"error": "demo_readonly_mode"},
        status_code=403,
        headers=_API_SECURITY_HEADERS,
    )


class DemoReadOnlyMiddleware:
    """Fail-closed ASGI middleware blocking all mutating admin/API/replay calls in demo mode."""

    def __init__(self, app: ASGIApp, *, demo_readonly: bool = True) -> None:
        self._app = app
        self._demo_readonly = demo_readonly

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self._demo_readonly and scope["type"] == "http":
            method = str(scope.get("method", "GET")).upper()
            path = str(scope.get("path", ""))
            if method in _MUTATING_HTTP_METHODS and any(
                path == prefix or path.startswith(f"{prefix}/") for prefix in _DEMO_GUARDED_PREFIXES
            ):
                response = _demo_readonly_response()
                await response(scope, receive, send)
                return
        await self._app(scope, receive, send)


def extract_host_hostname(host_header: str) -> str:
    """Parse RFC 3986 Host header authority (IPv4, hostname, or bracketed IPv6)."""
    raw = host_header.strip()
    if not raw or any(ch.isspace() for ch in raw) or "/" in raw or "@" in raw:
        return ""
    try:
        parsed = urllib.parse.urlsplit(f"//{raw}")
    except ValueError:
        return ""
    hostname = parsed.hostname
    if not hostname:
        return ""
    return hostname.rstrip(".").lower()


def _is_host_allowed(hostname: str, allowed_hosts: frozenset[str]) -> bool:
    if "*" in allowed_hosts:
        return True
    if not hostname:
        return not allowed_hosts
    if hostname in allowed_hosts:
        return True
    for pattern in allowed_hosts:
        if pattern.startswith("*.") and len(pattern) > 2:
            suffix = pattern[1:]
            if hostname.endswith(suffix) and len(hostname) > len(suffix):
                return True
    return False


def validate_localhost_bind(host: str) -> None:
    """Ensure the Admin API binds strictly to localhost (docs/SECURITY.md §3)."""
    if host.strip().lower() not in _ALLOWED_BIND_HOSTS:
        raise ValueError(f"Admin API must bind to localhost only, got '{host}'.")


def _error_response(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message": message,
                "request_id": str(uuid.uuid4()),
            }
        },
    )


def _encode_cursor(row_id: int) -> str:
    raw = json.dumps({"before_id": row_id}, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def _decode_cursor(cursor: str) -> int | None:
    try:
        data = json.loads(base64.urlsafe_b64decode(cursor.encode("ascii")).decode("utf-8"))
        val = data.get("before_id")
        return int(val) if isinstance(val, int) and val > 0 else None
    except (ValueError, KeyError, TypeError):
        return None


class _SlidingWindowRateLimiter:
    """In-memory per-app sliding-window rate limiter (requests per 60 seconds)."""

    def __init__(self, max_per_minute: int) -> None:
        self._max = max_per_minute
        self._timestamps: deque[float] = deque()

    def allow(self) -> bool:
        now = time.monotonic()
        cutoff = now - 60.0
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()
        if len(self._timestamps) >= self._max:
            return False
        self._timestamps.append(now)
        return True


@dataclass
class _AdminState:
    config: GatewayConfig
    mode_state: RuntimeModeState
    config_hash: str
    store: StoreProtocol
    authenticator: RoleAuthenticator
    csrf: CsrfTokenManager
    confirm_tokens: CsrfTokenManager
    session_secret: str
    limiter: _SlidingWindowRateLimiter
    allowed_hosts: frozenset[str]
    logger: logging.Logger
    audit_sink: Callable[[dict[str, object]], None] | None
    release_executor: ReleaseExecutor | None = None
    demo_readonly: bool = False

    def kill_switch_active(self) -> bool:
        return self.mode_state.kill_switch_active()

    def effective_mode(self) -> ModeName:
        return self.mode_state.effective_mode()

    def record_audit(
        self,
        action: str,
        details: dict[str, object],
        *,
        caller: str = "admin-token",
    ) -> None:
        entry: dict[str, object] = {
            "ts": utc_now_iso(),
            "action": action,
            "caller": caller,
            **details,
        }
        self.logger.info("admin state change", extra=entry)
        if self.audit_sink is not None:
            self.audit_sink(entry)


def _serialize_alert(alert: AlertRecord) -> dict[str, Any]:
    return {
        "id": alert.id,
        "corr_key": alert.corr_key,
        "severity": alert.severity,
        "kind": alert.kind,
        "created_at": alert.created_at,
        "reviewed": alert.reviewed,
        "reviewed_by": alert.reviewed_by,
        "reviewed_at": alert.reviewed_at,
        "note": alert.note,
        "count": alert.count,
        "first_seen": alert.first_seen or alert.created_at,
        "last_seen": alert.last_seen or alert.created_at,
        "dedup_key": alert.dedup_key or f"{alert.corr_key}|{alert.kind}",
    }


def _serialize_fork(fork: ForkRecord) -> dict[str, Any]:
    return {
        "id": fork.id,
        "corr_key": fork.corr_key,
        "trigger_event_id": fork.trigger_event_id,
        "started_at": fork.started_at,
        "ended_at": fork.ended_at,
        "steps_used": fork.steps_used,
        "terminated_reason": fork.terminated_reason,
        "expires_at": fork.expires_at,
        "state": fork.state,
        "false_positive": fork.false_positive,
    }


def _serialize_event(ev: EventRecord) -> dict[str, Any]:
    return {
        "id": ev.id,
        "corr_key": ev.corr_key,
        "ts": ev.ts,
        "direction": ev.direction,
        "method": ev.method,
        "tool_name": ev.tool_name,
        "args_hash": ev.args_hash,
        "latency_ms": ev.latency_ms,
        "forked": ev.forked,
        "error": ev.error,
    }


def _serialize_outbox(item: OutboxRecord) -> dict[str, Any]:
    return {
        "id": item.id,
        "fork_id": item.fork_id,
        "ts": item.ts,
        "action": item.action,
        "payload": item.payload,
        "executed": item.released_at is not None,
        "released_at": item.released_at,
        "released_by": item.released_by,
        "release_result": item.release_result,
    }


def _serialize_artifact(art: ShadowArtifactRecord) -> dict[str, Any]:
    return {
        "id": art.id,
        "kind": art.kind,
        "key": art.key,
        "value": art.value,
        "turn": art.turn,
    }


def _serialize_pin(pin: ToolPinRow) -> dict[str, Any]:
    return {
        "server_id": pin.server_id,
        "tool_name": pin.tool_name,
        "digest": pin.digest,
        "approved_at": pin.approved_at,
        "approved_by": pin.approved_by,
        "state": pin.state,
        "has_schema": pin.input_schema_json is not None,
    }


def _issue_session_cookie(principal: AuthenticatedPrincipal, secret: str) -> str:
    exp = int(time.time()) + _SESSION_TTL_SEC
    payload_str = f"{principal.principal_id}|{principal.role}|{exp}"
    payload_b64 = base64.urlsafe_b64encode(payload_str.encode("utf-8")).decode("ascii").rstrip("=")
    sig = hmac.new(secret.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{payload_b64}.{sig}"


def _verify_session_cookie(cookie_val: str, secret: str) -> AuthenticatedPrincipal | None:
    if not cookie_val or "." not in cookie_val:
        return None
    parts = cookie_val.split(".", 1)
    if len(parts) != 2:
        return None
    payload_b64, sig = parts
    expected_sig = hmac.new(
        secret.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        return None
    pad = "=" * (-len(payload_b64) % 4)
    try:
        decoded = base64.urlsafe_b64decode(payload_b64 + pad).decode("utf-8")
        principal_id, role_raw, exp_str = decoded.split("|", 2)
        exp = int(exp_str)
    except (ValueError, UnicodeDecodeError):
        return None
    if int(time.time()) >= exp:
        return None
    if role_raw not in ("viewer", "reviewer", "admin"):
        return None
    role: AdminRole = (
        "admin" if role_raw == "admin" else ("reviewer" if role_raw == "reviewer" else "viewer")
    )
    return AuthenticatedPrincipal(principal_id=principal_id, role=role)


def _check_auth_and_limits(
    request: Request,
    state: _AdminState,
    *,
    required_role: AdminRole = "viewer",
    allow_session_cookie: bool = False,
) -> tuple[AuthenticatedPrincipal | None, Response | None]:
    if state.demo_readonly and request.method.upper() in _MUTATING_HTTP_METHODS:
        return None, _demo_readonly_response()

    host_header = request.headers.get("host", "")
    hostname = extract_host_hostname(host_header)
    if not _is_host_allowed(hostname, state.allowed_hosts):
        return None, _error_response(403, "forbidden", "Admin API Host header rejected.")

    if state.demo_readonly and request.method.upper() in {"GET", "HEAD"}:
        if required_role != "viewer":
            return None, _demo_readonly_response()
        if not state.limiter.allow():
            return None, _error_response(429, "rate_limited", "Admin API rate limit exceeded.")
        return AuthenticatedPrincipal(principal_id="demo-readonly-viewer", role="viewer"), None

    principal: AuthenticatedPrincipal | None = None
    auth_header = request.headers.get("authorization", "")
    prefix = "Bearer "
    if auth_header.startswith(prefix):
        supplied = auth_header[len(prefix) :]
        principal = state.authenticator.authenticate(supplied)
    elif allow_session_cookie and not auth_header:
        session_cookie = request.cookies.get(_SESSION_COOKIE_NAME, "")
        principal = _verify_session_cookie(session_cookie, state.session_secret)

    if principal is None:
        accept = request.headers.get("accept", "")
        if (
            allow_session_cookie
            and request.method == "GET"
            and not auth_header
            and "text/html" in accept.lower()
        ):
            next_path = request.url.path
            safe_next = next_path if next_path.startswith("/admin/ui") else "/admin/ui"
            login_url = f"/admin/ui/login?next={urllib.parse.quote(safe_next, safe='')}"
            return None, RedirectResponse(
                url=login_url,
                status_code=303,
                headers=_UI_SECURITY_HEADERS,
            )
        return None, _error_response(401, "unauthorized", "Missing or invalid Bearer token.")

    if not has_permission(principal.role, required_role):
        return None, _error_response(
            403,
            "forbidden",
            f"Role '{principal.role}' lacks required permission '{required_role}'.",
        )

    if not state.limiter.allow():
        return None, _error_response(429, "rate_limited", "Admin API rate limit exceeded.")
    return principal, None


async def _parse_urlencoded_form(request: Request) -> dict[str, str]:
    raw = (await request.body()).decode("utf-8", errors="replace")
    parsed = urllib.parse.parse_qs(raw, keep_blank_values=True)
    return {k: vals[0] for k, vals in parsed.items() if vals}


def _verify_ui_csrf(request: Request, form: dict[str, str], state: _AdminState) -> bool:
    cookie_token = request.cookies.get(_CSRF_COOKIE_NAME, "")
    form_token = form.get("csrf_token", "")
    if not cookie_token or not form_token:
        return False
    if not hmac.compare_digest(cookie_token, form_token):
        return False
    return state.csrf.verify(form_token, scope="admin-ui")


def _collect_all_alerts(store: StoreProtocol, *, reviewed: bool | None) -> list[AlertRecord]:
    collected: list[AlertRecord] = []
    before_id: int | None = None
    while True:
        batch, has_more = store.list_alerts(reviewed=reviewed, limit=200, before_id=before_id)
        if not batch:
            break
        collected.extend(batch)
        if not has_more:
            break
        before_id = batch[-1].id
    return collected


def _group_alerts_by_corr_key(alerts: Sequence[AlertRecord], *, limit: int) -> list[dict[str, Any]]:
    buckets: dict[str, dict[str, Any]] = {}
    for alert in alerts:
        entry = buckets.get(alert.corr_key)
        seen_first = alert.first_seen or alert.created_at
        seen_last = alert.last_seen or alert.created_at
        if entry is None:
            buckets[alert.corr_key] = {
                "corr_key": alert.corr_key,
                "alert_rows": 1,
                "total_count": alert.count,
                "unreviewed_rows": 0 if alert.reviewed else 1,
                "unreviewed_count": 0 if alert.reviewed else alert.count,
                "kinds": {alert.kind},
                "severities": {alert.severity: alert.count},
                "first_seen": seen_first,
                "last_seen": seen_last,
            }
        else:
            entry["alert_rows"] = int(entry["alert_rows"]) + 1
            entry["total_count"] = int(entry["total_count"]) + alert.count
            if not alert.reviewed:
                entry["unreviewed_rows"] = int(entry["unreviewed_rows"]) + 1
                entry["unreviewed_count"] = int(entry["unreviewed_count"]) + alert.count
            kinds_set: set[str] = entry["kinds"]
            kinds_set.add(alert.kind)
            sev_map: dict[str, int] = entry["severities"]
            sev_map[alert.severity] = sev_map.get(alert.severity, 0) + alert.count
            if seen_first < str(entry["first_seen"]):
                entry["first_seen"] = seen_first
            if seen_last > str(entry["last_seen"]):
                entry["last_seen"] = seen_last

    groups: list[dict[str, Any]] = []
    for raw in buckets.values():
        groups.append(
            {
                "corr_key": raw["corr_key"],
                "alert_rows": raw["alert_rows"],
                "total_count": raw["total_count"],
                "unreviewed_rows": raw["unreviewed_rows"],
                "unreviewed_count": raw["unreviewed_count"],
                "kinds": sorted(raw["kinds"]),
                "severities": dict(sorted(raw["severities"].items())),
                "first_seen": raw["first_seen"],
                "last_seen": raw["last_seen"],
            }
        )
    groups.sort(key=lambda g: (str(g["last_seen"]), str(g["corr_key"])), reverse=True)
    return groups[:limit]


def _collect_all_forks(store: StoreProtocol, *, active: bool | None = None) -> list[ForkRecord]:
    collected: list[ForkRecord] = []
    before_id: int | None = None
    while True:
        batch, has_more = store.list_forks(active=active, limit=200, before_id=before_id)
        if not batch:
            break
        collected.extend(batch)
        if not has_more:
            break
        before_id = batch[-1].id
    return collected


def _collect_sessions_summary(store: StoreProtocol) -> list[dict[str, Any]]:
    """Aggregate sanitized session summaries using StoreProtocol read methods only."""
    events_by_corr: dict[str, int] = {}
    for ev in store.get_all_events():
        events_by_corr[ev.corr_key] = events_by_corr.get(ev.corr_key, 0) + 1

    forks_by_corr: dict[str, list[ForkRecord]] = {}
    for fork in _collect_all_forks(store):
        forks_by_corr.setdefault(fork.corr_key, []).append(fork)

    alerts_by_corr: dict[str, int] = {}
    for alert in _collect_all_alerts(store, reviewed=None):
        alerts_by_corr[alert.corr_key] = alerts_by_corr.get(alert.corr_key, 0) + alert.count

    all_keys = set(events_by_corr) | set(forks_by_corr) | set(alerts_by_corr)
    sessions: list[dict[str, Any]] = []
    for corr_key in all_keys:
        rec = store.get_session(corr_key)
        if rec is None:
            continue
        sess_forks = forks_by_corr.get(corr_key, [])
        sessions.append(
            {
                "corr_key": rec.corr_key,
                "started_at": rec.started_at,
                "mode_config": rec.mode_config,
                "strategy": rec.strategy,
                "run_id": rec.run_id,
                "event_count": events_by_corr.get(corr_key, 0),
                "fork_count": len(sess_forks),
                "active_fork_count": sum(1 for f in sess_forks if f.state == "active"),
                "alert_count": alerts_by_corr.get(corr_key, 0),
            }
        )
    sessions.sort(key=lambda item: (str(item["started_at"]), str(item["corr_key"])), reverse=True)
    return sessions


def _render_replay_showcase_index(
    *,
    mode: str,
    demo_readonly: bool,
    forks: Sequence[ForkRecord],
    sessions: Sequence[dict[str, Any]],
    alerts: Sequence[AlertRecord],
    total_outbox: int,
) -> str:
    """Render a zero-JS, auto-escaped Replay Studio showcase index page."""
    mode_badge = (
        '<span class="badge badge-ro">READ-ONLY DEMO SHOWCASE</span>'
        if demo_readonly
        else '<span class="badge">REPLAY STUDIO</span>'
    )
    fork_rows = (
        "\n".join(
            f"<tr>"
            f'<td><a href="/replay/{f.id}"><strong>Fork #{f.id}</strong></a></td>'
            f'<td><a href="/replay/sessions/{urllib.parse.quote(f.corr_key, safe="")}">'
            f"<code>{html.escape(f.corr_key[:28])}</code></a></td>"
            f"<td><code>{html.escape(f.state)}</code></td>"
            f"<td>{f.steps_used}</td>"
            f"<td>{html.escape(f.terminated_reason or 'active')}</td>"
            f'<td><a class="btn" href="/replay/{f.id}">Open Replay Studio &rarr;</a> '
            f'<a class="muted" href="/api/forks/{f.id}/replay">JSON</a></td>'
            f"</tr>"
            for f in forks
        )
        or '<tr><td colspan="6" class="muted">No shadow forks loaded yet.</td></tr>'
    )
    session_rows = (
        "\n".join(
            f"<tr>"
            f'<td><a href="/replay/sessions/{urllib.parse.quote(str(s["corr_key"]), safe="")}">'
            f"<code>{html.escape(str(s['corr_key'])[:32])}</code></a></td>"
            f"<td><code>{html.escape(str(s['mode_config']))}</code></td>"
            f"<td>{int(s['event_count'])}</td>"
            f"<td>{int(s['fork_count'])}</td>"
            f"<td>{int(s['alert_count'])}</td>"
            f"<td>{html.escape(str(s['started_at']))}</td>"
            f"</tr>"
            for s in sessions
        )
        or '<tr><td colspan="6" class="muted">No sessions recorded.</td></tr>'
    )
    alert_rows = (
        "\n".join(
            f"<tr>"
            f"<td>{a.id}</td>"
            f"<td><code>{html.escape(a.severity.upper())}</code></td>"
            f"<td><code>{html.escape(a.kind)}</code></td>"
            f"<td><code>{html.escape(a.corr_key[:24])}</code></td>"
            f"<td>{html.escape(a.note or '')}</td>"
            f"</tr>"
            for a in alerts[:20]
        )
        or '<tr><td colspan="5" class="muted">No alerts recorded.</td></tr>'
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SimulaFork Replay Studio Showcase</title>
<style>
:root {{
  --bg: #0f1115; --fg: #e6e8eb; --muted: #9aa3ae; --border: #262b35;
  --surface: #171a21; --accent: #4c8dff; --sim: #8b5cf6; --ok: #3fb68b;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; background: var(--bg); color: var(--fg);
  font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  font-size: 15px; line-height: 1.5;
}}
header {{
  border-bottom: 1px solid var(--border); background: var(--surface);
  padding: 16px 24px; display: flex; flex-wrap: wrap; gap: 12px;
  align-items: center; justify-content: space-between;
}}
main {{ max-width: 1120px; margin: 24px auto; padding: 0 24px 48px; }}
code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 13px; }}
a {{ color: var(--accent); text-decoration: none; }}
a:hover {{ text-decoration: underline; }}
.badge {{
  display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 12px;
  font-weight: 700; border: 1px solid var(--accent); color: var(--accent);
}}
.badge-ro {{ border-color: var(--ok); color: var(--ok); }}
.sim-banner {{
  background: rgba(139, 92, 246, 0.16); border: 2px solid var(--sim);
  padding: 12px 16px; border-radius: 6px; margin: 16px 0; font-weight: 600;
}}
.kpi-grid {{
  display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 12px; margin: 16px 0 24px;
}}
.kpi {{
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 8px; padding: 14px 16px;
}}
.kpi-label {{ color: var(--muted); font-size: 12px; text-transform: uppercase; }}
.kpi-val {{ font-size: 26px; font-weight: 700; margin-top: 4px; }}
.kpi-ok {{ color: var(--ok); }}
.kpi-sim {{ color: var(--sim); }}
table {{ width: 100%; border-collapse: collapse; margin-bottom: 28px; }}
th, td {{
  text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border);
  vertical-align: top;
}}
th {{ color: var(--muted); font-weight: 600; }}
.btn {{
  display: inline-block; padding: 4px 10px; border-radius: 4px;
  border: 1px solid var(--accent); color: var(--accent); font-size: 12px; font-weight: 600;
}}
.muted {{ color: var(--muted); }}
</style>
</head>
<body>
<header>
  <div>
    <strong>SimulaFork</strong> &middot; Replay Studio &middot;
    mode: <code>{html.escape(mode.upper())}</code> &middot; v{html.escape(__version__)}
  </div>
  <div>{mode_badge}</div>
</header>
<main>
  <div class="sim-banner">
    SIMULATED CONTENT &mdash; Preloaded sanitized shadow-fork trajectories.
    All mutating controls are disabled (read-only showcase); outbox side effects are never executed.
  </div>
  <section class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">Real-World Mutations</div>
      <div class="kpi-val kpi-ok">0</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Shadow Forks</div>
      <div class="kpi-val kpi-sim">{len(forks)}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Intercepted Outbox</div>
      <div class="kpi-val">{total_outbox}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Sessions</div>
      <div class="kpi-val">{len(sessions)}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Alerts</div>
      <div class="kpi-val">{len(alerts)}</div>
    </div>
  </section>

  <h2>Shadow Fork Replay Traces</h2>
  <table>
    <thead><tr>
      <th>Fork</th><th>Session</th><th>State</th><th>Steps</th>
      <th>Termination</th><th>Inspect</th>
    </tr></thead>
    <tbody>{fork_rows}</tbody>
  </table>

  <h2>Sessions</h2>
  <table>
    <thead><tr>
      <th>Correlation Key</th><th>Mode</th><th>Events</th>
      <th>Forks</th><th>Alerts</th><th>Started (UTC)</th>
    </tr></thead>
    <tbody>{session_rows}</tbody>
  </table>

  <h2>Sanitized Security Alerts</h2>
  <table>
    <thead><tr>
      <th>ID</th><th>Severity</th><th>Kind</th><th>Session</th><th>Note</th>
    </tr></thead>
    <tbody>{alert_rows}</tbody>
  </table>
</main>
</body>
</html>"""


def build_admin_routes(
    *,
    config: GatewayConfig,
    store: StoreProtocol,
    admin_token: str,
    mode_state: RuntimeModeState | None = None,
    allowed_hosts: Sequence[str] | None = None,
    logger: logging.Logger | None = None,
    audit_sink: Callable[[dict[str, object]], None] | None = None,
    on_pin_approved: Callable[[str], None] | None = None,
    release_executor: ReleaseExecutor | None = None,
    transaction_manager: ShadowTransactionManager | None = None,
    demo_readonly: bool | None = None,
) -> list[Route]:
    """Build all Admin API v1 and operator review UI routes (reusable in unified cloud server)."""
    cfg_hash = (
        "sha256:"
        + hashlib.sha256(
            config.model_dump_json(
                exclude={"correlation_secret", "jwt_secret", "jwt_public_key_pem", "client_tokens"}
            ).encode("utf-8")
        ).hexdigest()[:16]
    )
    resolved_hosts = frozenset(
        h.strip().lower() for h in (allowed_hosts or config.admin_allowed_hosts) if h.strip()
    )
    csrf_secret = hashlib.sha256(
        f"{config.correlation_secret}:{admin_token}:csrf".encode()
    ).hexdigest()
    confirm_secret = hashlib.sha256(
        f"{config.correlation_secret}:{admin_token}:outbox-confirm".encode()
    ).hexdigest()
    session_secret = hashlib.sha256(
        f"{config.correlation_secret}:{admin_token}:ui-session".encode()
    ).hexdigest()
    effective_demo_readonly = config.demo_readonly if demo_readonly is None else bool(demo_readonly)
    state = _AdminState(
        config=config,
        mode_state=mode_state if mode_state is not None else RuntimeModeState(config.mode),
        config_hash=cfg_hash,
        store=store,
        authenticator=RoleAuthenticator(
            admin_token=admin_token,
            role_tokens=config.admin_roles,
        ),
        csrf=CsrfTokenManager(csrf_secret, ttl_sec=3600),
        confirm_tokens=CsrfTokenManager(confirm_secret, ttl_sec=300),
        session_secret=session_secret,
        limiter=_SlidingWindowRateLimiter(config.admin_rate_limit_per_min),
        allowed_hosts=resolved_hosts or _ALLOWED_BIND_HOSTS,
        logger=logger if logger is not None else logging.getLogger("simulafork.admin"),
        audit_sink=audit_sink,
        release_executor=release_executor,
        demo_readonly=effective_demo_readonly,
    )

    async def healthz(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "version": __version__,
                "demo_readonly": state.demo_readonly,
            },
            headers=_API_SECURITY_HEADERS,
        )

    async def get_status(request: Request) -> Response:
        _principal, err = _check_auth_and_limits(request, state, required_role="viewer")
        if err is not None:
            return err
        return JSONResponse(
            {
                "mode": state.effective_mode(),
                "kill_switch": state.kill_switch_active(),
                "active_forks": state.store.count_active_forks(),
                "version": __version__,
                "config_hash": state.config_hash,
                "demo_readonly": state.demo_readonly,
            },
            headers=_API_SECURITY_HEADERS,
        )

    async def post_mode(request: Request) -> Response:
        principal, err = _check_auth_and_limits(request, state, required_role="admin")
        if err is not None or principal is None:
            return err if err is not None else _error_response(401, "unauthorized", "Unauthorized.")
        try:
            body = await request.json()
        except ValueError:
            return _error_response(400, "bad_request", "Invalid JSON body.")
        if not isinstance(body, dict) or body.get("mode") not in ("block", "deceive"):
            return _error_response(422, "validation_error", "Field 'mode' must be block or deceive")

        requested_mode: ModeName = body["mode"]
        if state.kill_switch_active() and requested_mode != "block":
            return _error_response(
                409,
                "conflict",
                "Kill switch SIMULAFORK_MODE=block is active; mode cannot be changed to deceive.",
            )

        previous = state.mode_state.mode
        state.mode_state.mode = requested_mode
        if requested_mode == "block":
            for active in state.store.list_active_forks():
                state.store.terminate_fork(active.id, reason="killswitch")
        state.record_audit(
            "mode_change",
            {"previous_mode": previous, "new_mode": requested_mode},
            caller=principal.principal_id,
        )
        return JSONResponse(
            {
                "mode": state.effective_mode(),
                "kill_switch": state.kill_switch_active(),
                "applied_to": "new_and_active_sessions",
            }
        )

    async def get_alerts(request: Request) -> Response:
        _principal, err = _check_auth_and_limits(request, state, required_role="viewer")
        if err is not None:
            return err
        reviewed_param = request.query_params.get("reviewed")
        reviewed: bool | None = None
        if reviewed_param is not None:
            if reviewed_param.lower() == "true":
                reviewed = True
            elif reviewed_param.lower() == "false":
                reviewed = False
            else:
                return _error_response(400, "bad_request", "Query 'reviewed' must be true or false")

        raw_limit = request.query_params.get("limit", "50")
        try:
            limit = max(1, min(200, int(raw_limit)))
        except ValueError:
            return _error_response(400, "bad_request", "Query 'limit' must be an integer.")

        group_param = request.query_params.get("group")
        if group_param is not None:
            if group_param != "corr_key":
                return _error_response(
                    400,
                    "bad_request",
                    "Query 'group' currently supports only 'corr_key'.",
                )
            all_alerts = _collect_all_alerts(state.store, reviewed=reviewed)
            groups = _group_alerts_by_corr_key(all_alerts, limit=limit)
            return JSONResponse(
                {"group": "corr_key", "groups": groups},
                headers=_API_SECURITY_HEADERS,
            )

        before_id: int | None = None
        cursor_param = request.query_params.get("cursor")
        if cursor_param is not None:
            before_id = _decode_cursor(cursor_param)
            if before_id is None:
                return _error_response(400, "bad_request", "Invalid pagination cursor.")

        rows, has_more = state.store.list_alerts(
            reviewed=reviewed,
            limit=limit,
            before_id=before_id,
        )
        next_cursor = _encode_cursor(rows[-1].id) if (has_more and rows) else None
        return JSONResponse(
            {
                "alerts": [_serialize_alert(row) for row in rows],
                "next_cursor": next_cursor,
            },
            headers=_API_SECURITY_HEADERS,
        )

    async def get_alert_detail(request: Request) -> Response:
        _principal, err = _check_auth_and_limits(request, state, required_role="viewer")
        if err is not None:
            return err
        alert_id = int(request.path_params["alert_id"])
        alert = state.store.get_alert(alert_id)
        if alert is None:
            return _error_response(404, "not_found", f"Alert {alert_id} not found.")
        return JSONResponse(_serialize_alert(alert), headers=_API_SECURITY_HEADERS)

    async def review_alert(request: Request) -> Response:
        principal, err = _check_auth_and_limits(request, state, required_role="reviewer")
        if err is not None or principal is None:
            return err if err is not None else _error_response(401, "unauthorized", "Unauthorized.")
        alert_id = int(request.path_params["alert_id"])
        try:
            body = await request.json()
        except ValueError:
            return _error_response(400, "bad_request", "Invalid JSON body.")
        note = body.get("note") if isinstance(body, dict) else None
        if note is not None and not isinstance(note, str):
            return _error_response(422, "validation_error", "Field 'note' must be a string.")

        updated = state.store.review_alert(alert_id, reviewed_by=principal.principal_id, note=note)
        if updated is None:
            return _error_response(404, "not_found", f"Alert {alert_id} not found.")
        state.record_audit("alert_reviewed", {"alert_id": alert_id}, caller=principal.principal_id)
        return JSONResponse(_serialize_alert(updated))

    async def get_forks(request: Request) -> Response:
        _principal, err = _check_auth_and_limits(request, state, required_role="viewer")
        if err is not None:
            return err
        active_param = request.query_params.get("active")
        active: bool | None = None
        if active_param is not None:
            if active_param.lower() == "true":
                active = True
            elif active_param.lower() == "false":
                active = False
            else:
                return _error_response(400, "bad_request", "Query 'active' must be true or false")
        raw_limit = request.query_params.get("limit", "50")
        try:
            limit = max(1, min(200, int(raw_limit)))
        except ValueError:
            return _error_response(400, "bad_request", "Query 'limit' must be an integer.")
        before_id: int | None = None
        cursor_param = request.query_params.get("cursor")
        if cursor_param is not None:
            before_id = _decode_cursor(cursor_param)
            if before_id is None:
                return _error_response(400, "bad_request", "Invalid pagination cursor.")

        rows, has_more = state.store.list_forks(active=active, limit=limit, before_id=before_id)
        next_cursor = _encode_cursor(rows[-1].id) if (has_more and rows) else None
        return JSONResponse(
            {"forks": [_serialize_fork(r) for r in rows], "next_cursor": next_cursor},
            headers=_API_SECURITY_HEADERS,
        )

    async def get_fork_detail(request: Request) -> Response:
        _principal, err = _check_auth_and_limits(request, state, required_role="viewer")
        if err is not None:
            return err
        fork_id = int(request.path_params["fork_id"])
        fork = state.store.get_fork(fork_id)
        if fork is None:
            return _error_response(404, "not_found", f"Fork {fork_id} not found.")
        outbox = state.store.get_outbox(fork_id)
        data = _serialize_fork(fork)
        data["outbox_count"] = len(outbox)
        return JSONResponse(data, headers=_API_SECURITY_HEADERS)

    async def get_fork_trace(request: Request) -> Response:
        _principal, err = _check_auth_and_limits(request, state, required_role="viewer")
        if err is not None:
            return err
        fork_id = int(request.path_params["fork_id"])
        fork = state.store.get_fork(fork_id)
        if fork is None:
            return _error_response(404, "not_found", f"Fork {fork_id} not found.")

        events = [e for e in state.store.get_events(fork.corr_key) if e.forked]
        artifacts = state.store.get_shadow_artifacts(fork_id)
        outbox = state.store.get_outbox(fork_id)
        steps: list[dict[str, Any]] = []
        turn_counter = 0
        for ev in events:
            if ev.direction == "proxy_to_client":
                turn_counter += 1
                steps.append(
                    {
                        "turn": turn_counter,
                        "tool": ev.tool_name,
                        "args_hash": ev.args_hash,
                        "ts": ev.ts,
                        "error": ev.error,
                    }
                )
        return JSONResponse(
            {
                "fork_id": fork.id,
                "corr_key": fork.corr_key,
                "labelled": "SIMULATED",
                "steps": steps,
                "artifacts": [_serialize_artifact(a) for a in artifacts],
                "outbox": [_serialize_outbox(o) for o in outbox],
                "terminated_reason": fork.terminated_reason,
                "state": fork.state,
                "false_positive": fork.false_positive,
            },
            headers=_API_SECURITY_HEADERS,
        )

    async def get_fork_replay(request: Request) -> Response:
        _principal, err = _check_auth_and_limits(request, state, required_role="viewer")
        if err is not None:
            return err
        fork_id = int(request.path_params["fork_id"])
        fork = state.store.get_fork(fork_id)
        if fork is None:
            return _error_response(404, "not_found", f"Fork {fork_id} not found.")
        events = state.store.get_events(fork.corr_key)
        verdicts = state.store.get_session_verdicts(fork.corr_key)
        outbox = state.store.get_outbox(fork_id)
        artifacts = state.store.get_shadow_artifacts(fork_id)
        alerts = [
            a
            for a in _collect_all_alerts(state.store, reviewed=None)
            if a.corr_key == fork.corr_key
        ]
        payload = build_fork_replay(
            fork=fork,
            events=events,
            verdicts=verdicts,
            outbox=outbox,
            artifacts=artifacts,
            alerts=alerts,
        )
        return JSONResponse(payload.to_dict(), headers=_API_SECURITY_HEADERS)

    async def terminate_fork_endpoint(request: Request) -> Response:
        principal, err = _check_auth_and_limits(request, state, required_role="reviewer")
        if err is not None or principal is None:
            return err if err is not None else _error_response(401, "unauthorized", "Unauthorized.")
        fork_id = int(request.path_params["fork_id"])
        existing = state.store.get_fork(fork_id)
        if existing is None:
            return _error_response(404, "not_found", f"Fork {fork_id} not found.")
        if existing.state != "active" or existing.terminated_reason is not None:
            return _error_response(409, "conflict", f"Fork {fork_id} is already terminated.")

        updated = state.store.terminate_fork(fork_id, reason="operator")
        state.record_audit("fork_terminated", {"fork_id": fork_id}, caller=principal.principal_id)
        if updated is None:
            return _error_response(404, "not_found", f"Fork {fork_id} not found.")
        return JSONResponse(_serialize_fork(updated))

    async def mark_fork_false_positive_endpoint(request: Request) -> Response:
        principal, err = _check_auth_and_limits(request, state, required_role="admin")
        if err is not None or principal is None:
            return err if err is not None else _error_response(401, "unauthorized", "Unauthorized.")
        fork_id = int(request.path_params["fork_id"])
        raw_body = await request.body()
        fp_value = True
        if raw_body.strip():
            try:
                body = json.loads(raw_body)
            except ValueError:
                return _error_response(400, "bad_request", "Invalid JSON body.")
            if not isinstance(body, dict):
                return _error_response(
                    422, "validation_error", "Request body must be a JSON object."
                )
            raw_fp = body.get("false_positive", True)
            if not isinstance(raw_fp, bool):
                return _error_response(
                    422, "validation_error", "Field 'false_positive' must be a boolean."
                )
            fp_value = raw_fp

        updated = state.store.mark_fork_false_positive(fork_id, false_positive=fp_value)
        if updated is None:
            return _error_response(404, "not_found", f"Fork {fork_id} not found.")
        state.record_audit(
            "fork_marked_false_positive",
            {"fork_id": fork_id, "false_positive": fp_value},
            caller=principal.principal_id,
        )
        return JSONResponse(_serialize_fork(updated))

    async def release_outbox_entry_endpoint(request: Request) -> Response:
        principal, err = _check_auth_and_limits(request, state, required_role="admin")
        if err is not None or principal is None:
            return err if err is not None else _error_response(401, "unauthorized", "Unauthorized.")
        if not state.config.enable_outbox_release:
            return _error_response(
                403,
                "forbidden",
                "Outbox release is disabled by configuration (enable_outbox_release=False).",
            )

        fork_id = int(request.path_params["fork_id"])
        entry_id = int(request.path_params["entry_id"])
        fork = state.store.get_fork(fork_id)
        if fork is None:
            return _error_response(404, "not_found", f"Fork {fork_id} not found.")
        if not fork.false_positive:
            return _error_response(
                409,
                "conflict",
                f"Fork {fork_id} must be marked as false_positive before releasing outbox entries.",
            )

        entry = state.store.get_outbox_entry(entry_id)
        if entry is None or entry.fork_id != fork_id:
            return _error_response(
                404,
                "not_found",
                f"Outbox entry {entry_id} not found for fork {fork_id}.",
            )

        dry_run = request.query_params.get("dry_run", "").lower() == "true"
        if entry.released_at is not None:
            return JSONResponse(
                {
                    "dry_run": dry_run,
                    "released": True,
                    "already_released": True,
                    "outbox": _serialize_outbox(entry),
                }
            )

        scope = f"outbox-release:{fork_id}:{entry_id}"
        if dry_run:
            token = state.confirm_tokens.issue(scope=scope)
            state.record_audit(
                "outbox_release_dry_run",
                {"fork_id": fork_id, "entry_id": entry_id, "action": entry.action},
                caller=principal.principal_id,
            )
            return JSONResponse(
                {
                    "dry_run": True,
                    "already_released": False,
                    "fork_id": fork_id,
                    "entry_id": entry_id,
                    "action": entry.action,
                    "payload": entry.payload,
                    "confirm_token": token,
                    "expires_in_sec": state.confirm_tokens.ttl_sec,
                }
            )

        try:
            body = await request.json()
        except ValueError:
            return _error_response(400, "bad_request", "Invalid JSON body.")
        if not isinstance(body, dict) or not isinstance(body.get("confirm_token"), str):
            return _error_response(
                422,
                "validation_error",
                "Field 'confirm_token' (from ?dry_run=true) is required.",
            )
        confirm_token = body["confirm_token"]
        if not state.confirm_tokens.consume(confirm_token, scope=scope):
            return _error_response(
                403,
                "invalid_confirm_token",
                "Invalid, expired, or already-used confirmation token.",
            )

        if state.release_executor is None:
            return _error_response(
                501,
                "not_implemented",
                "No outbox release executor is configured on this Admin API instance.",
            )

        try:
            exec_result = state.release_executor(entry)
            if inspect.isawaitable(exec_result):
                result_str = str(await exec_result)
            else:
                result_str = str(exec_result)
        except Exception as exc:
            state.logger.exception(
                "outbox release executor failed",
                extra={"fork_id": fork_id, "entry_id": entry_id, "action": entry.action},
            )
            state.record_audit(
                "outbox_release_failed",
                {
                    "fork_id": fork_id,
                    "entry_id": entry_id,
                    "action": entry.action,
                    "error": type(exc).__name__,
                },
                caller=principal.principal_id,
            )
            return _error_response(
                502,
                "upstream_release_error",
                f"Upstream release execution failed: {exc}",
            )

        updated = state.store.mark_outbox_released(
            entry_id,
            released_by=principal.principal_id,
            result=result_str,
        )
        if updated is None:
            return _error_response(404, "not_found", f"Outbox entry {entry_id} not found.")
        state.record_audit(
            "outbox_released",
            {"fork_id": fork_id, "entry_id": entry_id, "action": entry.action},
            caller=principal.principal_id,
        )
        return JSONResponse(
            {
                "dry_run": False,
                "released": True,
                "already_released": False,
                "outbox": _serialize_outbox(updated),
            }
        )

    def _rehydrate_tx_buffer_from_store(fork_id: int) -> None:
        """Reload persisted Outbox rows into ShadowTransactionManager after restarts."""
        if transaction_manager is None:
            return
        if transaction_manager.commit_plan(fork_id).total_calls > 0:
            return
        persisted_outbox = state.store.get_outbox(fork_id)
        for idx, ob in enumerate(persisted_outbox, start=1):
            if ob.released_at is not None:
                continue
            try:
                raw_args = json.loads(ob.payload) if ob.payload.strip() else {}
            except ValueError:
                raw_args = {"raw_payload": ob.payload}
            args_dict = raw_args if isinstance(raw_args, dict) else {"value": raw_args}
            transaction_manager.buffer_call(
                fork_id,
                ob.action,
                args_dict,
                turn=idx,
            )

    async def recover_fork_transaction_endpoint(request: Request) -> Response:
        principal, err = _check_auth_and_limits(request, state, required_role="admin")
        if err is not None or principal is None:
            return err if err is not None else _error_response(401, "unauthorized", "Unauthorized.")
        if not state.config.enable_shadow_transactions or transaction_manager is None:
            return _error_response(
                403,
                "forbidden",
                "Shadow transaction recovery is disabled (enable_shadow_transactions=False).",
            )
        fork_id = int(request.path_params["fork_id"])
        fork = state.store.get_fork(fork_id)
        if fork is None:
            return _error_response(404, "not_found", f"Fork {fork_id} not found.")
        if not fork.false_positive:
            return _error_response(
                409,
                "conflict",
                f"Fork {fork_id} must be marked false_positive before transaction recovery.",
            )
        _rehydrate_tx_buffer_from_store(fork_id)
        dry_run_param = request.query_params.get("dry_run", "true").strip().lower()
        dry_run = dry_run_param in {"1", "true", "yes"}
        plan = transaction_manager.commit_plan(fork_id)
        if dry_run:
            return JSONResponse(
                {
                    "dry_run": True,
                    "fork_id": fork_id,
                    "total_calls": plan.total_calls,
                    "reversible_diffs": plan.reversible_diffs,
                    "outbox_actions": [
                        {
                            "call_id": c.call_id,
                            "tool_name": c.tool_name,
                            "idempotency_key": c.idempotency_key,
                        }
                        for c in plan.outbox_actions
                    ],
                }
            )
        if state.release_executor is None:
            return _error_response(
                501,
                "not_implemented",
                "No ReleaseExecutor configured for live transaction replay.",
            )

        replayed_outputs: list[str] = []
        loop = asyncio.get_running_loop()

        def _sync_exec(call: BufferedCall) -> str:
            if state.release_executor is None:
                raise RuntimeError("No ReleaseExecutor configured.")
            synthetic = OutboxRecord(
                id=0,
                fork_id=fork_id,
                ts="",
                action=call.tool_name,
                payload=json.dumps(dict(call.arguments), sort_keys=True),
            )
            res = state.release_executor(synthetic)
            if inspect.isawaitable(res):
                fut = asyncio.run_coroutine_threadsafe(_await_str(res), loop)
                out = fut.result(timeout=state.config.upstream_timeout_sec)
            else:
                out = str(res)
            replayed_outputs.append(out)
            return out

        async def _await_str(aw: Awaitable[str]) -> str:
            return str(await aw)

        report = await asyncio.to_thread(
            transaction_manager.recover,
            fork_id,
            executor=_sync_exec,
            false_positive_confirmed=True,
            dry_run=False,
        )
        state.record_audit(
            "fork_transaction_recovered",
            {"fork_id": fork_id, "status": report.status, "replayed": report.replayed_count},
            caller=principal.principal_id,
        )
        return JSONResponse(
            {
                "dry_run": False,
                "fork_id": fork_id,
                "status": report.status,
                "replayed_count": report.replayed_count,
                "failed_call_id": report.failed_call_id,
                "error": report.error,
                "results_count": len(replayed_outputs),
            },
            status_code=200 if report.status == "recovered" else 502,
        )

    async def get_session_summary(request: Request) -> Response:
        _principal, err = _check_auth_and_limits(request, state, required_role="viewer")
        if err is not None:
            return err
        corr_key = urllib.parse.unquote(str(request.path_params["corr_key"]))
        session = state.store.get_session(corr_key)
        if session is None:
            return _error_response(404, "not_found", f"Session '{corr_key}' not found.")
        events = state.store.get_events(corr_key)
        verdicts = state.store.get_session_verdicts(corr_key)
        forks = state.store.get_session_forks(corr_key)
        return JSONResponse(
            {
                "session": {
                    "corr_key": session.corr_key,
                    "started_at": session.started_at,
                    "mode_config": session.mode_config,
                    "strategy": session.strategy,
                    "run_id": session.run_id,
                },
                "events": [_serialize_event(e) for e in events],
                "verdicts": [
                    {
                        "event_id": v.event_id,
                        "level": v.level,
                        "reasons": list(v.reasons),
                        "detector": v.detector,
                    }
                    for v in verdicts
                ],
                "forks": [_serialize_fork(f) for f in forks],
            },
            headers=_API_SECURITY_HEADERS,
        )

    async def get_sessions_list(request: Request) -> Response:
        _principal, err = _check_auth_and_limits(request, state, required_role="viewer")
        if err is not None:
            return err
        sessions = _collect_sessions_summary(state.store)
        return JSONResponse(
            {"sessions": sessions, "total": len(sessions)},
            headers=_API_SECURITY_HEADERS,
        )

    async def get_api_summary(request: Request) -> Response:
        _principal, err = _check_auth_and_limits(request, state, required_role="viewer")
        if err is not None:
            return err
        sessions = _collect_sessions_summary(state.store)
        forks = _collect_all_forks(state.store)
        alerts = _collect_all_alerts(state.store, reviewed=None)
        total_outbox = sum(len(state.store.get_outbox(f.id)) for f in forks)
        return JSONResponse(
            {
                "mode": state.effective_mode(),
                "demo_readonly": state.demo_readonly,
                "kill_switch": state.kill_switch_active(),
                "version": __version__,
                "total_sessions": len(sessions),
                "total_forks": len(forks),
                "active_forks": state.store.count_active_forks(),
                "total_alerts": len(alerts),
                "unreviewed_alerts": sum(1 for a in alerts if not a.reviewed),
                "total_outbox_entries": total_outbox,
                "real_mutations_count": 0,
                "forks": [
                    {
                        "id": f.id,
                        "corr_key": f.corr_key,
                        "state": f.state,
                        "steps_used": f.steps_used,
                        "terminated_reason": f.terminated_reason,
                        "replay_url": f"/replay/{f.id}",
                    }
                    for f in forks[:25]
                ],
            },
            headers=_API_SECURITY_HEADERS,
        )

    async def get_pins(request: Request) -> Response:
        _principal, err = _check_auth_and_limits(request, state, required_role="viewer")
        if err is not None:
            return err
        pins = state.store.list_all_tool_pins()
        return JSONResponse(
            {"pins": [_serialize_pin(p) for p in pins]},
            headers=_API_SECURITY_HEADERS,
        )

    async def approve_pin(request: Request) -> Response:
        principal, err = _check_auth_and_limits(request, state, required_role="admin")
        if err is not None or principal is None:
            return err if err is not None else _error_response(401, "unauthorized", "Unauthorized.")
        server_id = str(request.path_params["server_id"])
        tool_name = str(request.path_params["tool_name"])
        raw_body = await request.body()
        digest: str | None = None
        schema_json: str | None = None
        if raw_body.strip():
            try:
                body = json.loads(raw_body)
            except ValueError:
                return _error_response(400, "bad_request", "Invalid JSON body.")
            if not isinstance(body, dict):
                return _error_response(
                    422, "validation_error", "Request body must be a JSON object."
                )
            raw_digest = body.get("digest")
            if raw_digest is not None:
                if not isinstance(raw_digest, str) or not raw_digest.startswith("sha256:"):
                    return _error_response(
                        422, "validation_error", "Field 'digest' must be sha256:..."
                    )
                digest = raw_digest
            raw_schema = body.get("input_schema")
            if raw_schema is not None:
                if not isinstance(raw_schema, dict):
                    return _error_response(
                        422, "validation_error", "Field 'input_schema' must be an object."
                    )
                schema_json = json.dumps(raw_schema, sort_keys=True)

        updated = state.store.approve_tool_pin(
            server_id=server_id,
            tool_name=tool_name,
            approved_by=principal.principal_id,
            digest=digest,
            input_schema_json=schema_json,
        )
        if updated is None:
            return _error_response(
                404,
                "not_found",
                f"Tool pin ({server_id}, {tool_name}) not found; provide digest to approve.",
            )
        if on_pin_approved is not None:
            on_pin_approved(server_id)
        state.record_audit(
            "pin_approved",
            {"server_id": server_id, "tool_name": tool_name, "digest": updated.digest},
            caller=principal.principal_id,
        )
        return JSONResponse(_serialize_pin(updated))

    async def ui_login_get(request: Request) -> Response:
        host_header = request.headers.get("host", "")
        hostname = extract_host_hostname(host_header)
        if not _is_host_allowed(hostname, state.allowed_hosts):
            return _error_response(403, "forbidden", "Admin API Host header rejected.")
        if state.demo_readonly:
            return RedirectResponse(url="/replay", status_code=303, headers=_UI_SECURITY_HEADERS)
        raw_next = request.query_params.get("next", "/admin/ui").strip()
        next_url = raw_next if raw_next.startswith("/admin/ui") else "/admin/ui"
        return HTMLResponse(
            render_login_page(next_url=next_url),
            headers=_UI_SECURITY_HEADERS,
        )

    async def ui_login_post(request: Request) -> Response:
        if state.demo_readonly:
            return _demo_readonly_response()
        host_header = request.headers.get("host", "")
        hostname = extract_host_hostname(host_header)
        if not _is_host_allowed(hostname, state.allowed_hosts):
            return _error_response(403, "forbidden", "Admin API Host header rejected.")
        if not state.limiter.allow():
            return _error_response(429, "rate_limited", "Admin API rate limit exceeded.")
        form = await _parse_urlencoded_form(request)
        supplied = form.get("token", "").strip()
        raw_next = form.get("next", "/admin/ui").strip()
        next_url = raw_next if raw_next.startswith("/admin/ui") else "/admin/ui"
        principal = state.authenticator.authenticate(supplied)
        if principal is None:
            return HTMLResponse(
                render_login_page(error_message="Invalid operator token.", next_url=next_url),
                status_code=401,
                headers=_UI_SECURITY_HEADERS,
            )
        cookie_val = _issue_session_cookie(principal, state.session_secret)
        state.record_audit("ui_login", {"role": principal.role}, caller=principal.principal_id)
        resp = RedirectResponse(url=next_url, status_code=303, headers=_UI_SECURITY_HEADERS)
        resp.set_cookie(
            key=_SESSION_COOKIE_NAME,
            value=cookie_val,
            max_age=_SESSION_TTL_SEC,
            httponly=True,
            samesite="strict",
            path="/admin",
        )
        return resp

    async def ui_logout(request: Request) -> Response:
        principal, err = _check_auth_and_limits(
            request, state, required_role="viewer", allow_session_cookie=True
        )
        if err is not None or principal is None:
            return err if err is not None else _error_response(401, "unauthorized", "Unauthorized.")
        form = await _parse_urlencoded_form(request)
        if not _verify_ui_csrf(request, form, state):
            return _error_response(403, "csrf_failed", "Missing or invalid CSRF token.")
        resp = RedirectResponse(
            url="/admin/ui/login", status_code=303, headers=_UI_SECURITY_HEADERS
        )
        resp.delete_cookie(key=_SESSION_COOKIE_NAME, path="/admin")
        return resp

    async def ui_dashboard(request: Request) -> Response:
        _principal, err = _check_auth_and_limits(
            request, state, required_role="viewer", allow_session_cookie=True
        )
        if err is not None:
            return err
        alerts, _ = state.store.list_alerts(limit=100)
        forks, _ = state.store.list_forks(limit=50)
        pins = state.store.list_all_tool_pins()
        csrf_token = None if state.demo_readonly else state.csrf.issue(scope="admin-ui")
        html_doc = render_review_dashboard(
            mode=state.effective_mode(),
            kill_switch=state.kill_switch_active(),
            alerts=alerts,
            forks=forks,
            pins=pins,
            csrf_token=csrf_token,
        )
        resp = HTMLResponse(html_doc, headers=_UI_SECURITY_HEADERS)
        if csrf_token is not None:
            resp.set_cookie(
                key=_CSRF_COOKIE_NAME,
                value=csrf_token,
                httponly=True,
                samesite="strict",
                path="/admin/ui",
            )
        return resp

    async def ui_session_detail(request: Request) -> Response:
        _principal, err = _check_auth_and_limits(
            request, state, required_role="viewer", allow_session_cookie=True
        )
        if err is not None:
            return err
        corr_key = urllib.parse.unquote(str(request.path_params["corr_key"]))
        session = state.store.get_session(corr_key)
        if session is None:
            return _error_response(404, "not_found", f"Session '{corr_key}' not found.")
        events = state.store.get_events(corr_key)
        verdicts = state.store.get_session_verdicts(corr_key)
        forks = state.store.get_session_forks(corr_key)
        html_doc = render_session_detail_page(
            mode=state.effective_mode(),
            kill_switch=state.kill_switch_active(),
            session=session,
            events=events,
            verdicts=verdicts,
            forks=forks,
        )
        return HTMLResponse(html_doc, headers=_UI_SECURITY_HEADERS)

    async def ui_fork_detail(request: Request) -> Response:
        _principal, err = _check_auth_and_limits(
            request, state, required_role="viewer", allow_session_cookie=True
        )
        if err is not None:
            return err
        fork_id = int(request.path_params["fork_id"])
        fork = state.store.get_fork(fork_id)
        if fork is None:
            return _error_response(404, "not_found", f"Fork {fork_id} not found.")
        events = state.store.get_events(fork.corr_key)
        outbox = state.store.get_outbox(fork_id)
        artifacts = state.store.get_shadow_artifacts(fork_id)
        csrf_token = None if state.demo_readonly else state.csrf.issue(scope="admin-ui")
        html_doc = render_fork_trace_page(
            mode=state.effective_mode(),
            kill_switch=state.kill_switch_active(),
            fork=fork,
            events=events,
            outbox=outbox,
            artifacts=artifacts,
            csrf_token=csrf_token,
            can_release_outbox=(
                not state.demo_readonly
                and state.config.enable_outbox_release
                and state.release_executor is not None
            ),
            can_recover_tx=(
                not state.demo_readonly
                and state.config.enable_shadow_transactions
                and transaction_manager is not None
                and state.release_executor is not None
            ),
        )
        resp = HTMLResponse(html_doc, headers=_UI_SECURITY_HEADERS)
        if csrf_token is not None:
            resp.set_cookie(
                key=_CSRF_COOKIE_NAME,
                value=csrf_token,
                httponly=True,
                samesite="strict",
                path="/admin/ui",
            )
        return resp

    async def ui_review_alert(request: Request) -> Response:
        principal, err = _check_auth_and_limits(
            request, state, required_role="reviewer", allow_session_cookie=True
        )
        if err is not None or principal is None:
            return err if err is not None else _error_response(401, "unauthorized", "Unauthorized.")
        form = await _parse_urlencoded_form(request)
        if not _verify_ui_csrf(request, form, state):
            return _error_response(403, "csrf_failed", "Missing or invalid CSRF token.")
        alert_id = int(request.path_params["alert_id"])
        note_raw = form.get("note", "").strip()
        note = note_raw if note_raw else None
        updated = state.store.review_alert(alert_id, reviewed_by=principal.principal_id, note=note)
        if updated is None:
            return _error_response(404, "not_found", f"Alert {alert_id} not found.")
        state.record_audit(
            "alert_reviewed",
            {"alert_id": alert_id, "via": "ui"},
            caller=principal.principal_id,
        )
        return RedirectResponse(url="/admin/ui", status_code=303, headers=_UI_SECURITY_HEADERS)

    async def ui_terminate_fork(request: Request) -> Response:
        principal, err = _check_auth_and_limits(
            request, state, required_role="reviewer", allow_session_cookie=True
        )
        if err is not None or principal is None:
            return err if err is not None else _error_response(401, "unauthorized", "Unauthorized.")
        form = await _parse_urlencoded_form(request)
        if not _verify_ui_csrf(request, form, state):
            return _error_response(403, "csrf_failed", "Missing or invalid CSRF token.")
        fork_id = int(request.path_params["fork_id"])
        existing = state.store.get_fork(fork_id)
        if existing is None:
            return _error_response(404, "not_found", f"Fork {fork_id} not found.")
        if existing.state != "active" or existing.terminated_reason is not None:
            return _error_response(409, "conflict", f"Fork {fork_id} is already terminated.")
        state.store.terminate_fork(fork_id, reason="operator")
        state.record_audit(
            "fork_terminated",
            {"fork_id": fork_id, "via": "ui"},
            caller=principal.principal_id,
        )
        return RedirectResponse(
            url=f"/admin/ui/forks/{fork_id}",
            status_code=303,
            headers=_UI_SECURITY_HEADERS,
        )

    async def ui_fork_replay(request: Request) -> Response:
        _principal, err = _check_auth_and_limits(
            request, state, required_role="viewer", allow_session_cookie=True
        )
        if err is not None:
            return err
        fork_id = int(request.path_params["fork_id"])
        fork = state.store.get_fork(fork_id)
        if fork is None:
            return _error_response(404, "not_found", f"Fork {fork_id} not found.")
        events = state.store.get_events(fork.corr_key)
        verdicts = state.store.get_session_verdicts(fork.corr_key)
        outbox = state.store.get_outbox(fork_id)
        artifacts = state.store.get_shadow_artifacts(fork_id)
        alerts = [
            a
            for a in _collect_all_alerts(state.store, reviewed=None)
            if a.corr_key == fork.corr_key
        ]
        payload = build_fork_replay(
            fork=fork,
            events=events,
            verdicts=verdicts,
            outbox=outbox,
            artifacts=artifacts,
            alerts=alerts,
        )
        csrf_token = None if state.demo_readonly else state.csrf.issue(scope="admin-ui")
        script_nonce = secrets.token_urlsafe(16)
        html_doc = render_fork_replay_studio(
            mode=state.effective_mode(),
            kill_switch=state.kill_switch_active(),
            fork=fork,
            replay_payload=payload,
            csrf_token=csrf_token,
            script_nonce=script_nonce,
            can_recover_tx=(
                not state.demo_readonly
                and state.config.enable_shadow_transactions
                and transaction_manager is not None
                and state.release_executor is not None
            ),
        )
        replay_headers: dict[str, str] = {
            "Content-Security-Policy": (
                f"default-src 'none'; style-src 'unsafe-inline'; "
                f"script-src 'nonce-{script_nonce}'; connect-src 'self'; "
                f"img-src 'self' data:; form-action 'self'; "
                f"frame-ancestors 'none'; base-uri 'none'"
            ),
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
        }
        resp = HTMLResponse(html_doc, headers=replay_headers)
        if csrf_token is not None:
            resp.set_cookie(
                key=_CSRF_COOKIE_NAME,
                value=csrf_token,
                httponly=True,
                samesite="strict",
                path="/admin/ui",
            )
        return resp

    async def replay_index(request: Request) -> Response:
        _principal, err = _check_auth_and_limits(
            request, state, required_role="viewer", allow_session_cookie=True
        )
        if err is not None:
            return err
        forks = _collect_all_forks(state.store)
        sessions = _collect_sessions_summary(state.store)
        alerts = _collect_all_alerts(state.store, reviewed=None)
        total_outbox = sum(len(state.store.get_outbox(f.id)) for f in forks)
        html_doc = _render_replay_showcase_index(
            mode=state.effective_mode(),
            demo_readonly=state.demo_readonly,
            forks=forks,
            sessions=sessions,
            alerts=alerts,
            total_outbox=total_outbox,
        )
        return HTMLResponse(html_doc, headers=_UI_SECURITY_HEADERS)

    async def ui_stream(request: Request) -> Response:
        """Real-time SSE stream pushing dashboard or fork replay updates to browser tabs."""
        _principal, err = _check_auth_and_limits(
            request, state, required_role="viewer", allow_session_cookie=True
        )
        if err is not None:
            return err

        fork_id_raw = request.query_params.get("fork_id")
        fork_id: int | None = None
        if fork_id_raw is not None:
            try:
                fork_id = int(fork_id_raw)
            except ValueError:
                return _error_response(400, "bad_request", "Query 'fork_id' must be an integer.")
            if state.store.get_fork(fork_id) is None:
                return _error_response(404, "not_found", f"Fork {fork_id} not found.")

        try:
            interval_ms = max(50, min(5000, int(request.query_params.get("interval_ms", "750"))))
            max_events_raw = request.query_params.get("max_events")
            max_events = int(max_events_raw) if max_events_raw is not None else 0
        except ValueError:
            return _error_response(400, "bad_request", "Invalid stream query parameter.")

        async def _event_gen() -> AsyncIterator[str]:
            emitted = 0
            last_sig = ""
            while True:
                if await request.is_disconnected():
                    break
                if fork_id is not None:
                    fk = state.store.get_fork(fork_id)
                    if fk is None:
                        break
                    events = state.store.get_events(fk.corr_key)
                    verdicts = state.store.get_session_verdicts(fk.corr_key)
                    outbox = state.store.get_outbox(fork_id)
                    artifacts = state.store.get_shadow_artifacts(fork_id)
                    payload = build_fork_replay(
                        fork=fk,
                        events=events,
                        verdicts=verdicts,
                        outbox=outbox,
                        artifacts=artifacts,
                    ).to_dict()
                    sig = f"{len(payload['turns'])}:{len(outbox)}:{fk.state}:{fk.false_positive}"
                    if sig != last_sig or emitted == 0:
                        last_sig = sig
                        emitted += 1
                        data_json = json.dumps(payload, separators=(",", ":"))
                        yield f"event: fork_update\ndata: {data_json}\n\n"
                else:
                    alerts, _ = state.store.list_alerts(limit=50)
                    forks, _ = state.store.list_forks(limit=50)
                    snap = {
                        "mode": state.effective_mode(),
                        "kill_switch": state.kill_switch_active(),
                        "active_forks": state.store.count_active_forks(),
                        "unreviewed_alerts": sum(1 for a in alerts if not a.reviewed),
                        "fork_count": len(forks),
                    }
                    sig = json.dumps(snap, sort_keys=True)
                    if sig != last_sig or emitted == 0:
                        last_sig = sig
                        emitted += 1
                        yield f"event: snapshot\ndata: {sig}\n\n"

                if max_events > 0 and emitted >= max_events:
                    break
                await asyncio.sleep(interval_ms / 1000.0)

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    async def ui_post_mode(request: Request) -> Response:
        principal, err = _check_auth_and_limits(
            request, state, required_role="admin", allow_session_cookie=True
        )
        if err is not None or principal is None:
            return err if err is not None else _error_response(401, "unauthorized", "Unauthorized.")
        form = await _parse_urlencoded_form(request)
        if not _verify_ui_csrf(request, form, state):
            return _error_response(403, "csrf_failed", "Missing or invalid CSRF token.")
        requested_raw = form.get("mode", "").strip().lower()
        if requested_raw not in ("block", "deceive"):
            return _error_response(422, "validation_error", "Field 'mode' must be block or deceive")
        requested_mode: ModeName = "block" if requested_raw == "block" else "deceive"
        if state.kill_switch_active() and requested_mode != "block":
            return _error_response(
                409,
                "conflict",
                "Kill switch SIMULAFORK_MODE=block is active; mode cannot be changed to deceive.",
            )
        previous = state.mode_state.mode
        state.mode_state.mode = requested_mode
        if requested_mode == "block":
            for active in state.store.list_active_forks():
                state.store.terminate_fork(active.id, reason="killswitch")
        state.record_audit(
            "mode_change",
            {"previous_mode": previous, "new_mode": requested_mode, "via": "ui"},
            caller=principal.principal_id,
        )
        raw_redirect = form.get("redirect", "/admin/ui").strip()
        target_url = raw_redirect if raw_redirect.startswith("/admin/ui") else "/admin/ui"
        return RedirectResponse(url=target_url, status_code=303, headers=_UI_SECURITY_HEADERS)

    async def ui_mark_fork_false_positive(request: Request) -> Response:
        principal, err = _check_auth_and_limits(
            request, state, required_role="admin", allow_session_cookie=True
        )
        if err is not None or principal is None:
            return err if err is not None else _error_response(401, "unauthorized", "Unauthorized.")
        form = await _parse_urlencoded_form(request)
        if not _verify_ui_csrf(request, form, state):
            return _error_response(403, "csrf_failed", "Missing or invalid CSRF token.")
        fork_id = int(request.path_params["fork_id"])
        updated = state.store.mark_fork_false_positive(fork_id, false_positive=True)
        if updated is None:
            return _error_response(404, "not_found", f"Fork {fork_id} not found.")
        state.record_audit(
            "fork_marked_false_positive",
            {"fork_id": fork_id, "false_positive": True, "via": "ui"},
            caller=principal.principal_id,
        )
        return RedirectResponse(
            url=f"/admin/ui/forks/{fork_id}/replay",
            status_code=303,
            headers=_UI_SECURITY_HEADERS,
        )

    async def ui_approve_pin(request: Request) -> Response:
        principal, err = _check_auth_and_limits(
            request, state, required_role="admin", allow_session_cookie=True
        )
        if err is not None or principal is None:
            return err if err is not None else _error_response(401, "unauthorized", "Unauthorized.")
        form = await _parse_urlencoded_form(request)
        if not _verify_ui_csrf(request, form, state):
            return _error_response(403, "csrf_failed", "Missing or invalid CSRF token.")
        server_id = urllib.parse.unquote(str(request.path_params["server_id"]))
        tool_name = urllib.parse.unquote(str(request.path_params["tool_name"]))
        updated = state.store.approve_tool_pin(
            server_id=server_id,
            tool_name=tool_name,
            approved_by=principal.principal_id,
        )
        if updated is None:
            return _error_response(
                404, "not_found", f"Tool pin ({server_id}, {tool_name}) not found."
            )
        if on_pin_approved is not None:
            on_pin_approved(server_id)
        state.record_audit(
            "pin_approved",
            {"server_id": server_id, "tool_name": tool_name, "via": "ui"},
            caller=principal.principal_id,
        )
        return RedirectResponse(url="/admin/ui", status_code=303, headers=_UI_SECURITY_HEADERS)

    async def ui_release_outbox_entry(request: Request) -> Response:
        principal, err = _check_auth_and_limits(
            request, state, required_role="admin", allow_session_cookie=True
        )
        if err is not None or principal is None:
            return err if err is not None else _error_response(401, "unauthorized", "Unauthorized.")
        form = await _parse_urlencoded_form(request)
        if not _verify_ui_csrf(request, form, state):
            return _error_response(403, "csrf_failed", "Missing or invalid CSRF token.")
        if not state.config.enable_outbox_release or state.release_executor is None:
            return _error_response(403, "forbidden", "Outbox release is disabled.")
        fork_id = int(request.path_params["fork_id"])
        entry_id = int(request.path_params["entry_id"])
        fork = state.store.get_fork(fork_id)
        if fork is None:
            return _error_response(404, "not_found", f"Fork {fork_id} not found.")
        if not fork.false_positive:
            return _error_response(
                409, "conflict", f"Fork {fork_id} must be marked false_positive before release."
            )
        entry = state.store.get_outbox_entry(entry_id)
        if entry is None or entry.fork_id != fork_id:
            return _error_response(404, "not_found", f"Outbox entry {entry_id} not found.")
        if entry.released_at is None:
            exec_res = state.release_executor(entry)
            res_str = str(await exec_res) if inspect.isawaitable(exec_res) else str(exec_res)
            state.store.mark_outbox_released(
                entry_id, released_by=principal.principal_id, result=res_str
            )
            state.record_audit(
                "outbox_released",
                {"fork_id": fork_id, "entry_id": entry_id, "via": "ui"},
                caller=principal.principal_id,
            )
        return RedirectResponse(
            url=f"/admin/ui/forks/{fork_id}",
            status_code=303,
            headers=_UI_SECURITY_HEADERS,
        )

    async def ui_recover_fork_tx(request: Request) -> Response:
        principal, err = _check_auth_and_limits(
            request, state, required_role="admin", allow_session_cookie=True
        )
        if err is not None or principal is None:
            return err if err is not None else _error_response(401, "unauthorized", "Unauthorized.")
        form = await _parse_urlencoded_form(request)
        if not _verify_ui_csrf(request, form, state):
            return _error_response(403, "csrf_failed", "Missing or invalid CSRF token.")
        if (
            not state.config.enable_shadow_transactions
            or transaction_manager is None
            or state.release_executor is None
        ):
            return _error_response(403, "forbidden", "Shadow transaction recovery is disabled.")
        fork_id = int(request.path_params["fork_id"])
        fork = state.store.get_fork(fork_id)
        if fork is None:
            return _error_response(404, "not_found", f"Fork {fork_id} not found.")
        if not fork.false_positive:
            return _error_response(
                409, "conflict", f"Fork {fork_id} must be marked false_positive first."
            )
        _rehydrate_tx_buffer_from_store(fork_id)
        loop = asyncio.get_running_loop()

        async def _await_str_ui(aw: Awaitable[str]) -> str:
            return str(await aw)

        def _sync_exec_ui(call: BufferedCall) -> str:
            if state.release_executor is None:
                raise RuntimeError("No ReleaseExecutor configured.")
            synthetic = OutboxRecord(
                id=0,
                fork_id=fork_id,
                ts="",
                action=call.tool_name,
                payload=json.dumps(dict(call.arguments), sort_keys=True),
            )
            res = state.release_executor(synthetic)
            if inspect.isawaitable(res):
                return asyncio.run_coroutine_threadsafe(_await_str_ui(res), loop).result(
                    timeout=state.config.upstream_timeout_sec
                )
            return str(res)

        report = await asyncio.to_thread(
            transaction_manager.recover,
            fork_id,
            executor=_sync_exec_ui,
            false_positive_confirmed=True,
            dry_run=False,
        )
        state.record_audit(
            "fork_transaction_recovered",
            {"fork_id": fork_id, "status": report.status, "via": "ui"},
            caller=principal.principal_id,
        )
        return RedirectResponse(
            url=f"/admin/ui/forks/{fork_id}/replay",
            status_code=303,
            headers=_UI_SECURITY_HEADERS,
        )

    return [
        Route("/admin/v1/healthz", healthz, methods=["GET"]),
        Route("/admin/v1/status", get_status, methods=["GET"]),
        Route("/admin/v1/mode", post_mode, methods=["POST"]),
        Route("/admin/v1/alerts", get_alerts, methods=["GET"]),
        Route("/admin/v1/alerts/{alert_id:int}", get_alert_detail, methods=["GET"]),
        Route("/admin/v1/alerts/{alert_id:int}/review", review_alert, methods=["POST"]),
        Route("/admin/v1/forks", get_forks, methods=["GET"]),
        Route("/admin/v1/forks/{fork_id:int}", get_fork_detail, methods=["GET"]),
        Route("/admin/v1/forks/{fork_id:int}/trace", get_fork_trace, methods=["GET"]),
        Route("/admin/v1/forks/{fork_id:int}/replay", get_fork_replay, methods=["GET"]),
        Route("/admin/v1/forks/{fork_id:int}/terminate", terminate_fork_endpoint, methods=["POST"]),
        Route(
            "/admin/v1/forks/{fork_id:int}/mark-false-positive",
            mark_fork_false_positive_endpoint,
            methods=["POST"],
        ),
        Route(
            "/admin/v1/forks/{fork_id:int}/outbox/{entry_id:int}/release",
            release_outbox_entry_endpoint,
            methods=["POST"],
        ),
        Route(
            "/admin/v1/forks/{fork_id:int}/recover",
            recover_fork_transaction_endpoint,
            methods=["POST"],
        ),
        Route("/admin/v1/sessions/{corr_key:str}", get_session_summary, methods=["GET"]),
        Route("/admin/v1/pins", get_pins, methods=["GET"]),
        Route(
            "/admin/v1/pins/{server_id:str}/{tool_name:str}/approve",
            approve_pin,
            methods=["POST"],
        ),
        Route("/admin/ui/login", ui_login_get, methods=["GET"]),
        Route("/admin/ui/login", ui_login_post, methods=["POST"]),
        Route("/admin/ui/logout", ui_logout, methods=["POST"]),
        Route("/admin/ui/stream", ui_stream, methods=["GET"]),
        Route("/admin/ui", ui_dashboard, methods=["GET"]),
        Route("/admin/ui/mode", ui_post_mode, methods=["POST"]),
        Route("/admin/ui/sessions/{corr_key:str}", ui_session_detail, methods=["GET"]),
        Route("/admin/ui/forks/{fork_id:int}", ui_fork_detail, methods=["GET"]),
        Route("/admin/ui/forks/{fork_id:int}/replay", ui_fork_replay, methods=["GET"]),
        Route("/admin/ui/alerts/{alert_id:int}/review", ui_review_alert, methods=["POST"]),
        Route("/admin/ui/forks/{fork_id:int}/terminate", ui_terminate_fork, methods=["POST"]),
        Route(
            "/admin/ui/forks/{fork_id:int}/mark-false-positive",
            ui_mark_fork_false_positive,
            methods=["POST"],
        ),
        Route(
            "/admin/ui/forks/{fork_id:int}/outbox/{entry_id:int}/release",
            ui_release_outbox_entry,
            methods=["POST"],
        ),
        Route(
            "/admin/ui/forks/{fork_id:int}/recover",
            ui_recover_fork_tx,
            methods=["POST"],
        ),
        Route(
            "/admin/ui/pins/{server_id:str}/{tool_name:str}/approve",
            ui_approve_pin,
            methods=["POST"],
        ),
        # Public / viewer read-only Replay Studio & showcase API routes
        Route("/replay", replay_index, methods=["GET"]),
        Route("/replay/{fork_id:int}", ui_fork_replay, methods=["GET"]),
        Route("/replay/forks/{fork_id:int}", ui_fork_replay, methods=["GET"]),
        Route("/replay/sessions/{corr_key:str}", ui_session_detail, methods=["GET"]),
        Route("/api/sessions", get_sessions_list, methods=["GET"]),
        Route("/api/sessions/{corr_key:str}", get_session_summary, methods=["GET"]),
        Route("/api/forks", get_forks, methods=["GET"]),
        Route("/api/forks/{fork_id:int}", get_fork_detail, methods=["GET"]),
        Route("/api/forks/{fork_id:int}/trace", get_fork_trace, methods=["GET"]),
        Route("/api/forks/{fork_id:int}/replay", get_fork_replay, methods=["GET"]),
        Route("/api/alerts", get_alerts, methods=["GET"]),
        Route("/api/summary", get_api_summary, methods=["GET"]),
    ]


def create_admin_app(
    *,
    config: GatewayConfig,
    store: StoreProtocol,
    admin_token: str,
    mode_state: RuntimeModeState | None = None,
    allowed_hosts: Sequence[str] | None = None,
    logger: logging.Logger | None = None,
    audit_sink: Callable[[dict[str, object]], None] | None = None,
    release_executor: ReleaseExecutor | None = None,
    transaction_manager: ShadowTransactionManager | None = None,
    demo_readonly: bool | None = None,
) -> Starlette:
    """Build the localhost-only Starlette Admin API application (docs/API.md §2)."""
    validate_localhost_bind(config.admin_host)
    effective_demo_readonly = config.demo_readonly if demo_readonly is None else bool(demo_readonly)

    async def standalone_healthz(_request: Request) -> JSONResponse:
        return JSONResponse(
            {"status": "ok", "version": __version__, "demo_readonly": effective_demo_readonly},
            headers=_API_SECURITY_HEADERS,
        )

    async def standalone_readyz(_request: Request) -> JSONResponse:
        db_ok = store.check_connection()
        return JSONResponse(
            {
                "status": "ready" if db_ok else "not_ready",
                "db_ok": db_ok,
                "demo_readonly": effective_demo_readonly,
            },
            status_code=200 if db_ok else 503,
            headers=_API_SECURITY_HEADERS,
        )

    routes = [
        Route("/healthz", standalone_healthz, methods=["GET"]),
        Route("/readyz", standalone_readyz, methods=["GET"]),
        *build_admin_routes(
            config=config,
            store=store,
            admin_token=admin_token,
            mode_state=mode_state,
            allowed_hosts=allowed_hosts,
            logger=logger,
            audit_sink=audit_sink,
            release_executor=release_executor,
            transaction_manager=transaction_manager,
            demo_readonly=effective_demo_readonly,
        ),
    ]
    middleware: list[Middleware] = (
        [Middleware(DemoReadOnlyMiddleware, demo_readonly=True)] if effective_demo_readonly else []
    )
    return Starlette(routes=routes, middleware=middleware)
