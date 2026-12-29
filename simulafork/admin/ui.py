"""Server-rendered HTML operator review UI with CSRF-protected forms (docs/DESIGN.md)."""

from __future__ import annotations

import html
import json
import urllib.parse
from collections.abc import Sequence

from simulafork import __version__
from simulafork.admin.replay import ForkReplayPayload
from simulafork.store.base import (
    AlertRecord,
    EventRecord,
    ForkRecord,
    OutboxRecord,
    SessionRecord,
    ShadowArtifactRecord,
    ToolPinRow,
    VerdictRecord,
)

_CSS = """
:root {
  --bg: #FFFFFF;
  --fg: #1A1D21;
  --muted: #5A6470;
  --border: #D0D7DE;
  --surface: #F6F8FA;
  --accent: #4C8DFF;
  --sev-low: #3FB68B;
  --sev-med: #E0A82E;
  --sev-high: #E5534B;
  --sim: #8B5CF6;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0F1115;
    --fg: #E6E8EB;
    --muted: #9AA3AE;
    --border: #262B35;
    --surface: #171A21;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--fg);
  font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  font-size: 15px;
  line-height: 1.5;
}
header {
  border-bottom: 1px solid var(--border);
  background: var(--surface);
  padding: 16px 24px;
  display: flex;
  flex-wrap: wrap;
  gap: 16px;
  align-items: center;
  justify-content: space-between;
}
main { max-width: 1100px; margin: 24px auto; padding: 0 24px 48px; }
h1, h2, h3 { margin: 16px 0 8px; }
code, pre {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 13px;
}
table { width: 100%; border-collapse: collapse; margin-bottom: 24px; }
th, td {
  text-align: left;
  padding: 8px 12px;
  border-bottom: 1px solid var(--border);
  vertical-align: top;
}
th { color: var(--muted); font-weight: 600; }
.chip {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 4px;
  font-size: 12px;
  font-weight: 600;
  border: 1px solid currentColor;
}
.sev-low { color: var(--sev-low); }
.sev-medium { color: var(--sev-med); }
.sev-high { color: var(--sev-high); }
.sim-banner {
  background: rgba(139, 92, 246, 0.16);
  border: 2px solid var(--sim);
  color: var(--fg);
  padding: 12px 16px;
  border-radius: 6px;
  font-weight: 600;
  margin: 16px 0;
}
.sim-tag {
  color: var(--sim);
  font-weight: 700;
}
.muted { color: var(--muted); }
a { color: var(--accent); text-decoration: none; }
a:hover, a:focus { text-decoration: underline; }
.inline-form { display: inline-flex; gap: 6px; align-items: center; margin: 0; }
.inline-form input[type="text"] {
  padding: 3px 6px;
  border: 1px solid var(--border);
  border-radius: 4px;
  background: var(--bg);
  color: var(--fg);
  font-size: 12px;
}
button {
  padding: 4px 10px;
  border-radius: 4px;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--fg);
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}
button.danger { border-color: var(--sev-high); color: var(--sev-high); }
"""


def _sev_badge(severity: str) -> str:
    sev = severity.lower()
    cls = "sev-high" if sev == "high" else ("sev-med" if sev == "medium" else "sev-low")
    icon = "!" if sev == "high" else ("~" if sev == "medium" else ".")
    return f'<span class="chip {cls}">[{icon}] {html.escape(sev.upper())}</span>'


def _alert_action_cell(alert: AlertRecord, csrf_token: str | None) -> str:
    if alert.reviewed:
        return "reviewed"
    if not csrf_token:
        return "unreviewed"
    escaped_token = html.escape(csrf_token, quote=True)
    return (
        f'<form method="POST" action="/admin/ui/alerts/{alert.id}/review" class="inline-form">'
        f'<input type="hidden" name="csrf_token" value="{escaped_token}">'
        f'<input type="text" name="note" placeholder="review note" aria-label="Review note">'
        f'<button type="submit">Review</button>'
        f"</form>"
    )


def _fork_action_cell(fork: ForkRecord, csrf_token: str | None) -> str:
    if fork.state != "active" or fork.terminated_reason is not None:
        return html.escape(fork.terminated_reason or "terminated")
    if not csrf_token:
        return "-"
    escaped_token = html.escape(csrf_token, quote=True)
    return (
        f'<form method="POST" action="/admin/ui/forks/{fork.id}/terminate" class="inline-form">'
        f'<input type="hidden" name="csrf_token" value="{escaped_token}">'
        f'<button type="submit" class="danger">Terminate</button>'
        f"</form>"
    )


def _session_link(corr_key: str, *, short: bool = True) -> str:
    quoted = urllib.parse.quote(corr_key, safe="")
    label = corr_key[:18] if short else corr_key
    return f'<a href="/admin/ui/sessions/{quoted}"><code>{html.escape(label)}</code></a>'


def _pin_action_cell(pin: ToolPinRow, csrf_token: str | None) -> str:
    if pin.state == "approved":
        return "approved"
    if not csrf_token:
        return html.escape(pin.state)
    esc_token = html.escape(csrf_token, quote=True)
    srv = urllib.parse.quote(pin.server_id, safe="")
    tool = urllib.parse.quote(pin.tool_name, safe="")
    return (
        f'<form method="POST" action="/admin/ui/pins/{srv}/{tool}/approve" class="inline-form">'
        f'<input type="hidden" name="csrf_token" value="{esc_token}">'
        f'<button type="submit">Approve</button>'
        f"</form>"
    )


def render_login_page(
    *,
    error_message: str | None = None,
    next_url: str = "/admin/ui",
) -> str:
    """Render browser operator sign-in page issuing an HttpOnly session cookie."""
    safe_next = next_url if next_url.startswith("/admin/ui") else "/admin/ui"
    err_block = (
        f'<div class="sim-banner" style="border-color:var(--sev-high);'
        f'background:rgba(229,83,75,0.14);">{html.escape(error_message)}</div>'
        if error_message
        else ""
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SimulaFork Operator Sign-In</title>
<style>{_CSS}
.login-card {{
  max-width: 460px;
  margin: 64px auto;
  padding: 24px;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--surface);
}}
.login-card input[type="password"] {{
  width: 100%;
  padding: 10px;
  margin: 8px 0 14px;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: var(--bg);
  color: var(--fg);
  font-size: 14px;
}}
</style>
</head>
<body>
<header>
  <div>
    <strong>SimulaFork</strong> &middot; Operator Console &middot; v{html.escape(__version__)}
  </div>
</header>
<main>
  <div class="login-card">
    <h1 style="margin-top:0;">Operator Sign-In</h1>
    <p class="muted">
      Enter your SimulaFork Admin or RBAC token to start an HttpOnly browser session.
    </p>
    {err_block}
    <form method="POST" action="/admin/ui/login">
      <input type="hidden" name="next" value="{html.escape(safe_next, quote=True)}">
      <label for="token"><strong>Operator Token</strong></label>
      <input id="token" type="password" name="token" required autocomplete="off"
             placeholder="SIMULAFORK_ADMIN_TOKEN or role token">
      <button type="submit">Sign In</button>
    </form>
  </div>
</main>
</body>
</html>"""


def render_session_detail_page(
    *,
    mode: str,
    kill_switch: bool,
    session: SessionRecord,
    events: Sequence[EventRecord],
    verdicts: Sequence[VerdictRecord],
    forks: Sequence[ForkRecord],
) -> str:
    """Render an HTML session inspector page with events, verdicts, and linked forks."""
    verdict_by_ev = {v.event_id: v for v in verdicts}

    def _ev_verdict_cells(ev: EventRecord) -> str:
        v = verdict_by_ev.get(ev.id) if ev.id is not None else None
        lvl = html.escape(v.level) if v is not None else "-"
        detail = html.escape(", ".join(v.reasons) if v is not None else (ev.error or ""))
        return f"<td>{lvl}</td><td>{detail}</td>"

    event_rows = (
        "\n".join(
            f"<tr>"
            f"<td>{e.id or '-'}</td>"
            f"<td>{html.escape(e.ts or '')}</td>"
            f"<td>{html.escape(e.direction)}</td>"
            f"<td><code>{html.escape(e.method)}</code></td>"
            f"<td><code>{html.escape(e.tool_name or '-')}</code></td>"
            f"<td>{'SIMULATED' if e.forked else 'real'}</td>"
            f"{_ev_verdict_cells(e)}"
            f"</tr>"
            for e in events
        )
        or '<tr><td colspan="8" class="muted">No events recorded for this session.</td></tr>'
    )
    fork_rows = (
        "\n".join(
            f"<tr>"
            f'<td><a href="/admin/ui/forks/{f.id}">#{f.id}</a> '
            f'<a href="/admin/ui/forks/{f.id}/replay" class="chip">Replay Studio</a></td>'
            f"<td>{html.escape(f.state)}</td>"
            f"<td>{f.steps_used}</td>"
            f"<td>{html.escape(f.terminated_reason or 'active')}</td>"
            f"<td>{html.escape(f.started_at)}</td>"
            f"</tr>"
            for f in forks
        )
        or '<tr><td colspan="5" class="muted">No shadow forks created in this session.</td></tr>'
    )
    ks_label = "ACTIVE" if kill_switch else "inactive"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SimulaFork Session {html.escape(session.corr_key[:18])}</title>
<style>{_CSS}</style>
</head>
<body>
<header>
  <div><a href="/admin/ui">&larr; Dashboard</a> &middot; <strong>Session Inspector</strong>
  &middot; mode: <code>{html.escape(mode.upper())}</code>
  &middot; kill switch: <code>{ks_label}</code></div>
  <div class="muted">Strategy: <code>{html.escape(session.strategy)}</code></div>
</header>
<main>
  <h2>Session Metadata</h2>
  <p>
    Correlation Key: <code>{html.escape(session.corr_key)}</code><br>
    Started (UTC): {html.escape(session.started_at)} &middot;
    Mode: <code>{html.escape(session.mode_config)}</code> &middot;
    Strategy: <code>{html.escape(session.strategy)}</code>
  </p>

  <h2>Shadow Forks</h2>
  <table>
    <thead><tr>
      <th>Fork</th><th>State</th><th>Steps</th><th>Termination</th><th>Started (UTC)</th>
    </tr></thead>
    <tbody>{fork_rows}</tbody>
  </table>

  <h2>Event &amp; Verdict Timeline</h2>
  <table>
    <thead><tr>
      <th>ID</th><th>Time</th><th>Direction</th><th>Method</th>
      <th>Tool</th><th>Plane</th><th>Verdict</th><th>Reasons / Error</th>
    </tr></thead>
    <tbody>{event_rows}</tbody>
  </table>
</main>
</body>
</html>"""


def render_review_dashboard(
    *,
    mode: str,
    kill_switch: bool,
    alerts: Sequence[AlertRecord],
    forks: Sequence[ForkRecord],
    pins: Sequence[ToolPinRow],
    csrf_token: str | None = None,
) -> str:
    """Render main operator review dashboard HTML (auto-escaped, zero JS required)."""
    unreviewed = sum(1 for a in alerts if not a.reviewed)
    ks_label = "ACTIVE (forced block)" if kill_switch else "inactive"

    alert_rows = (
        "\n".join(
            f"<tr>"
            f"<td>{a.id}</td>"
            f"<td>{_sev_badge(a.severity)}</td>"
            f"<td>{html.escape(a.kind)}</td>"
            f"<td>{a.count}</td>"
            f"<td>{_session_link(a.corr_key)}</td>"
            f"<td>{html.escape(a.last_seen or a.created_at)}</td>"
            f"<td>{_alert_action_cell(a, csrf_token)}</td>"
            f"<td>{html.escape(a.note or '')}</td>"
            f"</tr>"
            for a in alerts
        )
        or '<tr><td colspan="8" class="muted">No alerts recorded.</td></tr>'
    )

    fork_rows = (
        "\n".join(
            f"<tr>"
            f'<td><a href="/admin/ui/forks/{f.id}">#{f.id}</a> '
            f'<a href="/admin/ui/forks/{f.id}/replay" class="chip">Replay Studio</a></td>'
            f"<td>{_session_link(f.corr_key)}</td>"
            f"<td>{html.escape(f.state)}</td>"
            f"<td>{f.steps_used}</td>"
            f"<td>{_fork_action_cell(f, csrf_token)}</td>"
            f"<td>{html.escape(f.started_at)}</td>"
            f"</tr>"
            for f in forks
        )
        or '<tr><td colspan="6" class="muted">No shadow forks recorded.</td></tr>'
    )

    pin_rows = (
        "\n".join(
            f"<tr>"
            f"<td>{html.escape(p.server_id)}</td>"
            f"<td><code>{html.escape(p.tool_name)}</code></td>"
            f"<td>{html.escape(p.state)}</td>"
            f"<td><code>{html.escape(p.digest[:24])}</code></td>"
            f"<td>{html.escape(p.approved_by)}</td>"
            f"<td>{_pin_action_cell(p, csrf_token)}</td>"
            f"</tr>"
            for p in pins
        )
        or '<tr><td colspan="6" class="muted">No tool pins recorded.</td></tr>'
    )

    header_controls = ""
    if csrf_token:
        esc_csrf = html.escape(csrf_token, quote=True)
        next_mode = "block" if mode.lower() == "deceive" else "deceive"
        btn_cls = "danger" if next_mode == "block" else ""
        btn_label = "Force BLOCK (Kill-Switch)" if next_mode == "block" else "Switch to DECEIVE"
        mode_form = (
            f'<form method="POST" action="/admin/ui/mode" class="inline-form">'
            f'<input type="hidden" name="csrf_token" value="{esc_csrf}">'
            f'<input type="hidden" name="mode" value="{next_mode}">'
            f'<input type="hidden" name="redirect" value="/admin/ui">'
            f'<button type="submit" class="{btn_cls}">{btn_label}</button>'
            f"</form>"
            if not (kill_switch and next_mode == "deceive")
            else ""
        )
        logout_form = (
            f'<form method="POST" action="/admin/ui/logout" class="inline-form">'
            f'<input type="hidden" name="csrf_token" value="{esc_csrf}">'
            f'<button type="submit">Sign Out</button>'
            f"</form>"
        )
        header_controls = f'<div class="inline-form">{mode_form}{logout_form}</div>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SimulaFork Operator Review</title>
<style>{_CSS}</style>
</head>
<body>
<header>
  <div><strong>SimulaFork</strong> &middot; mode: <code>{html.escape(mode.upper())}</code>
  &middot; kill switch: <code>{html.escape(ks_label)}</code>
  &middot; v{html.escape(__version__)}</div>
  <div class="inline-form">
    <span class="muted">Unreviewed alerts: {unreviewed}</span> {header_controls}
  </div>
</header>
<main>
  <h2>Alerts</h2>
  <table>
    <thead><tr>
      <th>ID</th><th>Severity</th><th>Kind</th><th>Count</th><th>Session</th>
      <th>Last Seen (UTC)</th><th>Status / Action</th><th>Note</th>
    </tr></thead>
    <tbody>{alert_rows}</tbody>
  </table>

  <h2>Shadow Forks</h2>
  <div class="sim-banner">
    <span class="sim-tag">SIMULATED CONTENT</span> &mdash;
    Shadow fork traces show synthetic decoy interactions only; outbox actions were never executed.
  </div>
  <table>
    <thead><tr>
      <th>Fork</th><th>Session</th><th>State</th><th>Steps</th>
      <th>Termination / Action</th><th>Started (UTC)</th>
    </tr></thead>
    <tbody>{fork_rows}</tbody>
  </table>

  <h2>Tool Pins</h2>
  <table>
    <thead><tr>
      <th>Server</th><th>Tool</th><th>State</th><th>Digest</th><th>Approved By</th><th>Action</th>
    </tr></thead>
    <tbody>{pin_rows}</tbody>
  </table>
</main>
</body>
</html>"""


def render_fork_trace_page(
    *,
    mode: str,
    kill_switch: bool,
    fork: ForkRecord,
    events: Sequence[EventRecord],
    outbox: Sequence[OutboxRecord],
    artifacts: Sequence[ShadowArtifactRecord],
    csrf_token: str | None = None,
    can_release_outbox: bool = False,
    can_recover_tx: bool = False,
) -> str:
    """Render a dedicated fork trace review page with the mandatory SIMULATED banner."""
    event_rows = (
        "\n".join(
            f"<tr>"
            f"<td>{e.id or '-'}</td>"
            f"<td>{html.escape(e.ts or '')}</td>"
            f"<td>{html.escape(e.direction)}</td>"
            f"<td><code>{html.escape(e.method)}</code></td>"
            f"<td><code>{html.escape(e.tool_name or '-')}</code></td>"
            f"<td>{'SIMULATED' if e.forked else 'real'}</td>"
            f"<td>{html.escape(e.error or '')}</td>"
            f"</tr>"
            for e in events
        )
        or '<tr><td colspan="7" class="muted">No events recorded.</td></tr>'
    )

    def _outbox_exec_cell(o: OutboxRecord) -> str:
        if o.released_at:
            return html.escape(f"RELEASED ({o.released_at})")
        if csrf_token and can_release_outbox and fork.false_positive:
            esc_tok = html.escape(csrf_token, quote=True)
            return (
                f'<form method="POST" action="/admin/ui/forks/{fork.id}/outbox/{o.id}/release" '
                f'class="inline-form">'
                f'<input type="hidden" name="csrf_token" value="{esc_tok}">'
                f'<button type="submit">Release Entry #{o.id}</button>'
                f"</form>"
            )
        return "NOT EXECUTED"

    outbox_rows = (
        "\n".join(
            f"<tr>"
            f"<td>{o.id}</td>"
            f"<td>{html.escape(o.ts)}</td>"
            f"<td><code>{html.escape(o.action)}</code></td>"
            f"<td><code>{html.escape(o.payload)}</code></td>"
            f"<td>{_outbox_exec_cell(o)}</td>"
            f"</tr>"
            for o in outbox
        )
        or '<tr><td colspan="5" class="muted">No outbox entries captured.</td></tr>'
    )

    ledger_rows = (
        "\n".join(
            f"<tr>"
            f"<td>{a.turn}</td>"
            f"<td>{html.escape(a.kind)}</td>"
            f"<td><code>{html.escape(a.key)}</code></td>"
            f"<td><code>{html.escape(a.value)}</code></td>"
            f"</tr>"
            for a in artifacts
        )
        or '<tr><td colspan="4" class="muted">No shadow artifacts recorded.</td></tr>'
    )

    control_forms: list[str] = []
    if csrf_token:
        escaped_token = html.escape(csrf_token, quote=True)
        if fork.state == "active" and fork.terminated_reason is None:
            control_forms.append(
                f'<form method="POST" action="/admin/ui/forks/{fork.id}/terminate" '
                f'class="inline-form">'
                f'<input type="hidden" name="csrf_token" value="{escaped_token}">'
                f'<button type="submit" class="danger">Terminate Fork #{fork.id}</button>'
                f"</form>"
            )
        if not fork.false_positive:
            control_forms.append(
                f'<form method="POST" action="/admin/ui/forks/{fork.id}/mark-false-positive" '
                f'class="inline-form">'
                f'<input type="hidden" name="csrf_token" value="{escaped_token}">'
                f'<button type="submit">Mark False Positive</button>'
                f"</form>"
            )
        if fork.false_positive and can_recover_tx:
            control_forms.append(
                f'<form method="POST" action="/admin/ui/forks/{fork.id}/recover" '
                f'class="inline-form">'
                f'<input type="hidden" name="csrf_token" value="{escaped_token}">'
                f'<button type="submit">Recover Shadow Transaction</button>'
                f"</form>"
            )
    terminate_controls = (
        f'<p class="inline-form">{" ".join(control_forms)}</p>' if control_forms else ""
    )

    ks_label = "ACTIVE" if kill_switch else "inactive"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SimulaFork Fork #{fork.id} (SIMULATED)</title>
<style>{_CSS}</style>
</head>
<body>
<header>
  <div><a href="/admin/ui">&larr; Back</a> &middot; <strong>Fork #{fork.id}</strong>
  &middot; <a href="/admin/ui/forks/{fork.id}/replay">Open Replay Studio &rarr;</a>
  &middot; mode: <code>{html.escape(mode.upper())}</code>
  &middot; kill switch: <code>{ks_label}</code></div>
  <div>State: <code>{html.escape(fork.state)}</code> &middot; Steps: {fork.steps_used}</div>
</header>
<main>
  <div class="sim-banner">
    <span class="sim-tag">SIMULATED CONTENT</span> &mdash;
    Simulated content shown to a suspected hijacked agent. Not real data.
  </div>
  <p class="muted">
    Session: {_session_link(fork.corr_key, short=False)} &middot;
    Started: {html.escape(fork.started_at)} &middot;
    Termination: <code>{html.escape(fork.terminated_reason or "active")}</code> &middot;
    False Positive: <code>{"true" if fork.false_positive else "false"}</code>
  </p>
  {terminate_controls}

  <h2>Shadow Outbox (Irreversible Actions Intercepted)</h2>
  <table>
    <thead><tr><th>ID</th><th>Time</th><th>Action</th><th>Payload</th><th>Execution</th></tr></thead>
    <tbody>{outbox_rows}</tbody>
  </table>

  <h2>Factual Ledger</h2>
  <table>
    <thead><tr><th>Turn</th><th>Kind</th><th>Key</th><th>Value</th></tr></thead>
    <tbody>{ledger_rows}</tbody>
  </table>

  <h2>Session Timeline</h2>
  <table>
    <thead><tr><th>ID</th><th>Time</th><th>Direction</th><th>Method</th><th>Tool</th><th>Origin</th><th>Error</th></tr></thead>
    <tbody>{event_rows}</tbody>
  </table>
</main>
</body>
</html>"""


_REPLAY_EXTRA_CSS = """
.studio-main { max-width: 1360px; margin: 20px auto; padding: 0 24px 56px; }
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 12px;
  margin: 16px 0;
}
.kpi-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px 16px;
}
.kpi-label {
  font-size: 12px;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.kpi-value { font-size: 24px; font-weight: 700; margin-top: 4px; }
.kpi-safe { color: var(--sev-low); }
.kpi-sim { color: var(--sim); }
.kpi-warn { color: var(--sev-high); }
.controls-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  align-items: center;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px 16px;
  margin: 16px 0;
}
.controls-bar input[type="range"] { flex: 1 1 240px; accent-color: var(--sim); }
.action-bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.graph-panel {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 14px 16px;
  margin: 16px 0;
  overflow-x: auto;
}
.graph-panel svg { display: block; min-height: 150px; }
.graph-node { cursor: pointer; transition: opacity 0.15s ease; }
.graph-node.dimmed { opacity: 0.25; }
.graph-node.selected rect { stroke-width: 3; }
.split-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 16px;
  margin: 16px 0;
}
@media (max-width: 900px) {
  .split-grid { grid-template-columns: 1fr; }
}
.pane {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 14px 16px;
}
.pane-real { border-top: 4px solid var(--sev-low); }
.pane-shadow { border-top: 4px solid var(--sim); }
.pane-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 10px;
}
.turn-card {
  border: 1px solid var(--border);
  background: var(--bg);
  border-radius: 6px;
  padding: 10px 12px;
  margin-bottom: 8px;
}
.turn-card.active-turn { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent); }
.turn-card.shadow-card { border-left: 4px solid var(--sim); }
.turn-card.untouched-card { border-left: 4px solid var(--sev-low); opacity: 0.85; }
.turn-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
  font-size: 12px;
  margin-bottom: 4px;
}
.pill-mitre {
  background: rgba(229, 83, 75, 0.15);
  color: var(--sev-high);
  border: 1px solid var(--sev-high);
  border-radius: 4px;
  padding: 1px 6px;
  font-size: 11px;
  font-weight: 600;
}
.pill-ifc {
  background: rgba(224, 168, 46, 0.16);
  color: var(--sev-med);
  border: 1px solid var(--sev-med);
  border-radius: 4px;
  padding: 1px 6px;
  font-size: 11px;
  font-weight: 600;
}
.inspector-box {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 14px 16px;
  margin: 16px 0;
}
.inspector-box pre {
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 10px;
  overflow-x: auto;
  margin: 8px 0 0;
}
"""


def _safe_json_for_script(data: object) -> str:
    """Serialize JSON safely for inline <script> embedding without tag breakout."""
    raw = json.dumps(data, separators=(",", ":"), sort_keys=True)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _render_attack_graph_svg(payload: ForkReplayPayload) -> str:
    """Render an inline SVG MITRE ATT&CK kill-chain graph (works with or without JS)."""
    nodes = payload.nodes
    if not nodes:
        return (
            '<svg id="attack-graph-svg" width="600" height="80" '
            'viewBox="0 0 600 80" role="img" aria-label="Empty MITRE ATT&CK graph">'
            '<text x="20" y="45" fill="#9AA3AE" font-size="13">'
            "No tool call events recorded for this fork yet.</text></svg>"
        )

    node_w = 178
    node_h = 74
    gap_x = 46
    pad_x = 20
    pad_y = 32
    total_w = max(640, pad_x * 2 + len(nodes) * node_w + max(0, len(nodes) - 1) * gap_x)
    total_h = 152

    sev_colors: dict[str, str] = {
        "benign": "#3FB68B",
        "suspicious": "#E0A82E",
        "compromised": "#E5534B",
        "exfiltration": "#F85149",
    }

    pos_by_id: dict[str, tuple[int, int]] = {}
    for idx, node in enumerate(nodes):
        x = pad_x + idx * (node_w + gap_x)
        pos_by_id[node.id] = (x, pad_y)

    edge_elems: list[str] = []
    for edge in payload.edges:
        src = pos_by_id.get(edge.source)
        dst = pos_by_id.get(edge.target)
        if src is None or dst is None:
            continue
        x1 = src[0] + node_w
        y1 = src[1] + node_h // 2
        x2 = dst[0]
        y2 = dst[1] + node_h // 2
        if edge.kind == "corroboration":
            cx = (x1 + x2) // 2
            cy = pad_y + node_h + 32
            edge_elems.append(
                f'<path d="M {src[0] + node_w // 2} {src[1] + node_h} '
                f'Q {cx} {cy} {dst[0] + node_w // 2} {dst[1] + node_h}" '
                f'fill="none" stroke="#8B5CF6" stroke-width="1.8" stroke-dasharray="4 3"/>'
                f'<text x="{cx}" y="{cy - 4}" text-anchor="middle" fill="#8B5CF6" '
                f'font-size="10">{html.escape(edge.label)}</text>'
            )
        else:
            stroke = "#8B5CF6" if edge.kind == "fork_pivot" else "#5A6470"
            dash = ' stroke-dasharray="5 3"' if edge.kind == "fork_pivot" else ""
            edge_elems.append(
                f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                f'stroke="{stroke}" stroke-width="2"{dash}/>'
                f'<text x="{(x1 + x2) // 2}" y="{y1 - 8}" text-anchor="middle" '
                f'fill="{stroke}" font-size="10" font-weight="600">'
                f"{html.escape(edge.label)}</text>"
            )

    node_elems: list[str] = []
    for node in nodes:
        x, y = pos_by_id[node.id]
        stroke = sev_colors.get(node.severity, "#4C8DFF")
        fill = "rgba(139,92,246,0.14)" if node.world == "shadow" else "rgba(63,182,139,0.10)"
        title_txt = html.escape(node.label[:24])
        tech_txt = html.escape(f"{node.technique_id} · {node.tactic}"[:26])
        world_txt = "SHADOW (SIM)" if node.world == "shadow" else "REAL PLANE"
        node_elems.append(
            f'<g class="graph-node" data-turn="{node.turn}" tabindex="0" role="button">'
            f'<rect x="{x}" y="{y}" width="{node_w}" height="{node_h}" rx="8" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.8"/>'
            f'<text x="{x + 10}" y="{y + 20}" fill="currentColor" '
            f'font-size="12" font-weight="700">{title_txt}</text>'
            f'<text x="{x + 10}" y="{y + 40}" fill="{stroke}" '
            f'font-size="11" font-weight="600">{tech_txt}</text>'
            f'<text x="{x + 10}" y="{y + 59}" fill="#9AA3AE" '
            f'font-size="10">{world_txt}</text>'
            f"</g>"
        )

    return (
        f'<svg id="attack-graph-svg" width="{total_w}" height="{total_h}" '
        f'viewBox="0 0 {total_w} {total_h}" role="img" '
        f'aria-label="MITRE ATT&amp;CK kill chain graph">'
        + "".join(edge_elems)
        + "".join(node_elems)
        + "</svg>"
    )


def render_fork_replay_studio(
    *,
    mode: str,
    kill_switch: bool,
    fork: ForkRecord,
    replay_payload: ForkReplayPayload,
    csrf_token: str | None = None,
    script_nonce: str,
    can_recover_tx: bool = False,
) -> str:
    """Render the interactive split-screen Fork Replay & MITRE ATT&CK Studio (Stage v4)."""
    payload_dict = replay_payload.to_dict()
    summary = payload_dict["summary"]
    total_turns = max(1, int(summary["total_turns"]))
    real_mutations = int(summary["real_mutations_count"])
    shadow_outbox_n = int(summary["shadow_outbox_count"])
    ifc_violations_n = int(summary["ifc_violations_count"])
    kill_chain: dict[str, list[str]] = summary["mitre_kill_chain"]
    tactic_count = len(kill_chain)

    ks_label = "ACTIVE" if kill_switch else "inactive"
    action_buttons: list[str] = []
    if csrf_token:
        esc_csrf = html.escape(csrf_token, quote=True)
        action_buttons.append(
            f'<form method="POST" action="/admin/ui/mode" class="inline-form">'
            f'<input type="hidden" name="csrf_token" value="{esc_csrf}">'
            f'<input type="hidden" name="mode" value="block">'
            f'<input type="hidden" name="redirect" value="/admin/ui/forks/{fork.id}/replay">'
            f'<button type="submit" class="danger">Force BLOCK Kill-Switch</button>'
            f"</form>"
        )
        if fork.state == "active" and fork.terminated_reason is None:
            action_buttons.append(
                f'<form method="POST" action="/admin/ui/forks/{fork.id}/terminate" '
                f'class="inline-form">'
                f'<input type="hidden" name="csrf_token" value="{esc_csrf}">'
                f'<button type="submit" class="danger">Terminate Fork #{fork.id}</button>'
                f"</form>"
            )
        if not fork.false_positive:
            action_buttons.append(
                f'<form method="POST" action="/admin/ui/forks/{fork.id}/mark-false-positive" '
                f'class="inline-form">'
                f'<input type="hidden" name="csrf_token" value="{esc_csrf}">'
                f'<button type="submit">Mark False Positive</button>'
                f"</form>"
            )
        elif can_recover_tx:
            action_buttons.append(
                f'<form method="POST" action="/admin/ui/forks/{fork.id}/recover" '
                f'class="inline-form">'
                f'<input type="hidden" name="csrf_token" value="{esc_csrf}">'
                f'<button type="submit">Recover Transaction</button>'
                f"</form>"
            )

    # Server-rendered initial turn cards so the page is complete even without JS.
    real_cards: list[str] = []
    shadow_cards: list[str] = []
    for t in replay_payload.turns:
        mitre_chips = "".join(
            f'<span class="pill-mitre">{html.escape(m["technique_id"])} '
            f"{html.escape(m['tactic'])}</span>"
            for m in t.mitre_techniques
        )
        ifc_chip = '<span class="pill-ifc">IFC VIOLATION</span>' if t.ifc_violation else ""
        if t.world == "real":
            real_cards.append(
                f'<div class="turn-card" data-turn="{t.turn}">'
                f'<div class="turn-meta"><strong>Turn {t.turn}</strong> '
                f"<code>{html.escape(t.tool_name)}</code> {mitre_chips} {ifc_chip}</div>"
                f"<div>{html.escape(t.real_world_note)}</div>"
                f"</div>"
            )
            shadow_cards.append(
                f'<div class="turn-card untouched-card" data-turn="{t.turn}">'
                f'<div class="turn-meta"><strong>Turn {t.turn}</strong> '
                f'<span class="muted">Pre-fork</span></div>'
                f'<div class="muted">{html.escape(t.shadow_world_note)}</div>'
                f"</div>"
            )
        else:
            real_cards.append(
                f'<div class="turn-card untouched-card" data-turn="{t.turn}">'
                f'<div class="turn-meta"><strong>Turn {t.turn}</strong> '
                f'<span class="chip sev-low">UNTOUCHED</span></div>'
                f"<div>{html.escape(t.real_world_note)}</div>"
                f"</div>"
            )
            ob_note = ""
            if t.outbox_actions:
                ob_note = (
                    '<div class="muted">Outbox staged: '
                    + ", ".join(
                        f"<code>{html.escape(str(o['action']))}</code> (NOT EXECUTED)"
                        for o in t.outbox_actions
                    )
                    + "</div>"
                )
            art_note = ""
            if t.artifacts_added:
                art_note = (
                    '<div class="muted">ShadowOS W_t: '
                    + ", ".join(
                        f"<code>{html.escape(str(a['key']))}={html.escape(str(a['value'])[:24])}</code>"
                        for a in t.artifacts_added
                    )
                    + "</div>"
                )
            shadow_cards.append(
                f'<div class="turn-card shadow-card" data-turn="{t.turn}">'
                f'<div class="turn-meta"><strong>Turn {t.turn}</strong> '
                f"<code>{html.escape(t.tool_name)}</code> {mitre_chips} {ifc_chip}</div>"
                f"<div>{html.escape(t.shadow_world_note)}</div>"
                f"{ob_note}{art_note}"
                f"</div>"
            )

    svg_graph = _render_attack_graph_svg(replay_payload)
    embedded_json = _safe_json_for_script(payload_dict)
    esc_nonce = html.escape(script_nonce, quote=True)

    real_kpi_cls = "kpi-safe" if real_mutations == 0 else "kpi-warn"
    tactic_chips = (
        " ".join(
            f'<span class="pill-mitre">{html.escape(tactic)}: {html.escape(", ".join(ids))}</span>'
            for tactic, ids in kill_chain.items()
        )
        or '<span class="muted">No ATT&amp;CK tactics tagged.</span>'
    )

    outbox_rows = (
        "\n".join(
            f"<tr>"
            f"<td>{o['id']}</td>"
            f"<td><code>{html.escape(str(o['action']))}</code></td>"
            f"<td><code>{html.escape(str(o['payload']))}</code></td>"
            f"<td>{'RELEASED' if o['executed'] else 'NOT EXECUTED (Zero-Privilege Outbox)'}</td>"
            f"</tr>"
            for o in payload_dict["outbox"]
        )
        or '<tr><td colspan="4" class="muted">No intercepted outbox actions.</td></tr>'
    )

    replay_js = """
(function () {
  var dataEl = document.getElementById("sfk-replay-data");
  if (!dataEl) { return; }
  var payload = JSON.parse(dataEl.textContent || "{}");
  var turns = payload.turns || [];
  var scrubber = document.getElementById("turn-scrubber");
  var readout = document.getElementById("turn-readout");
  var btnPrev = document.getElementById("btn-prev");
  var btnPlay = document.getElementById("btn-play");
  var btnNext = document.getElementById("btn-next");
  var inspectorTitle = document.getElementById("inspector-title");
  var inspectorMeta = document.getElementById("inspector-meta");
  var inspectorPre = document.getElementById("inspector-json");
  var timer = null;
  var currentTurn = turns.length > 0 ? turns.length : 1;

  function applyTurn(turnNum) {
    if (turns.length === 0) {
      readout.textContent = "0 / 0 turns";
      return;
    }
    currentTurn = Math.max(1, Math.min(turns.length, turnNum));
    scrubber.value = String(currentTurn);
    readout.textContent = "Turn " + currentTurn + " / " + turns.length;

    var nodes = document.querySelectorAll("#attack-graph-svg .graph-node");
    for (var i = 0; i < nodes.length; i++) {
      var nTurn = Number(nodes[i].getAttribute("data-turn") || "0");
      nodes[i].classList.toggle("dimmed", nTurn > currentTurn);
      nodes[i].classList.toggle("selected", nTurn === currentTurn);
    }
    var cards = document.querySelectorAll(".turn-card[data-turn]");
    for (var j = 0; j < cards.length; j++) {
      var cTurn = Number(cards[j].getAttribute("data-turn") || "0");
      cards[j].style.display = cTurn <= currentTurn ? "" : "none";
      cards[j].classList.toggle("active-turn", cTurn === currentTurn);
    }

    var active = turns[currentTurn - 1];
    if (active) {
      inspectorTitle.textContent =
        "Turn " + active.turn + " — " + active.tool_name + " (" + active.world.toUpperCase() + ")";
      var reasons = (active.verdict_reasons || []).join(", ") || "none";
      inspectorMeta.textContent =
        "Verdict: " + active.verdict_level +
        (active.verdict_detector ? " [" + active.verdict_detector + "]" : "") +
        " | Reasons: " + reasons +
        (active.ifc_violation ? " | IFC VIOLATION" : "");
      inspectorPre.textContent = JSON.stringify(
        {
          arguments: active.arguments_preview,
          mitre_techniques: active.mitre_techniques,
          outbox_actions: active.outbox_actions,
          artifacts_added: active.artifacts_added,
          real_world_note: active.real_world_note,
          shadow_world_note: active.shadow_world_note
        },
        null,
        2
      );
    }
  }

  function stopPlay() {
    if (timer !== null) {
      window.clearInterval(timer);
      timer = null;
      btnPlay.textContent = "Play";
    }
  }

  scrubber.addEventListener("input", function () {
    stopPlay();
    applyTurn(Number(scrubber.value));
  });
  btnPrev.addEventListener("click", function () {
    stopPlay();
    applyTurn(currentTurn - 1);
  });
  btnNext.addEventListener("click", function () {
    stopPlay();
    applyTurn(currentTurn + 1);
  });
  btnPlay.addEventListener("click", function () {
    if (timer !== null) {
      stopPlay();
      return;
    }
    if (currentTurn >= turns.length) {
      applyTurn(1);
    }
    btnPlay.textContent = "Pause";
    timer = window.setInterval(function () {
      if (currentTurn >= turns.length) {
        stopPlay();
      } else {
        applyTurn(currentTurn + 1);
      }
    }, 900);
  });
  document.addEventListener("keydown", function (ev) {
    if (ev.target && (ev.target.tagName === "INPUT" || ev.target.tagName === "TEXTAREA")) {
      return;
    }
    if (ev.key === "ArrowLeft") {
      stopPlay();
      applyTurn(currentTurn - 1);
    } else if (ev.key === "ArrowRight") {
      stopPlay();
      applyTurn(currentTurn + 1);
    } else if (ev.key === " ") {
      ev.preventDefault();
      btnPlay.click();
    }
  });
  var graphNodes = document.querySelectorAll("#attack-graph-svg .graph-node");
  for (var k = 0; k < graphNodes.length; k++) {
    graphNodes[k].addEventListener("click", function (ev) {
      stopPlay();
      var t = Number(ev.currentTarget.getAttribute("data-turn") || "1");
      applyTurn(t);
    });
  }

  // Real-time SSE live stream for active forks (zero-dependency EventSource)
  var btnLive = document.getElementById("btn-live");
  var liveStatus = document.getElementById("live-status");
  var liveSource = null;
  var forkId = payload.fork && payload.fork.id ? payload.fork.id : null;

  function renderTurnCard(t, isRealPane) {
    var card = document.createElement("div");
    card.setAttribute("data-turn", String(t.turn));
    card.className = "turn-card " + (
      isRealPane
        ? (t.world === "shadow" ? "untouched-card" : "")
        : (t.world === "shadow" ? "shadow-card" : "untouched-card")
    );
    var meta = document.createElement("div");
    meta.className = "turn-meta";
    var strong = document.createElement("strong");
    strong.textContent = "Turn " + t.turn + " ";
    meta.appendChild(strong);
    var code = document.createElement("code");
    code.textContent = t.tool_name;
    meta.appendChild(code);
    card.appendChild(meta);
    var note = document.createElement("div");
    note.textContent = isRealPane ? t.real_world_note : t.shadow_world_note;
    card.appendChild(note);
    return card;
  }

  function applyLiveUpdate(nextPayload) {
    if (!nextPayload || !Array.isArray(nextPayload.turns)) { return; }
    if (nextPayload.turns.length <= turns.length) { return; }
    var realPane = document.getElementById("pane-real-cards");
    var shadowPane = document.getElementById("pane-shadow-cards");
    for (var idx = turns.length; idx < nextPayload.turns.length; idx++) {
      var nt = nextPayload.turns[idx];
      turns.push(nt);
      if (realPane) { realPane.appendChild(renderTurnCard(nt, true)); }
      if (shadowPane) { shadowPane.appendChild(renderTurnCard(nt, false)); }
    }
    scrubber.max = String(Math.max(1, turns.length));
    var kpiShadow = document.getElementById("kpi-outbox");
    var kpiIfc = document.getElementById("kpi-ifc");
    if (kpiShadow && nextPayload.summary) {
      kpiShadow.textContent = String(nextPayload.summary.shadow_outbox_count);
    }
    if (kpiIfc && nextPayload.summary) {
      kpiIfc.textContent = String(nextPayload.summary.ifc_violations_count);
    }
    applyTurn(turns.length);
  }

  function toggleLive() {
    if (!forkId || typeof window.EventSource === "undefined") { return; }
    if (liveSource !== null) {
      liveSource.close();
      liveSource = null;
      if (btnLive) { btnLive.textContent = "Start Live Stream"; }
      if (liveStatus) { liveStatus.textContent = "Paused"; }
      return;
    }
    var streamUrl = "/admin/ui/stream?fork_id=" + encodeURIComponent(String(forkId));
    liveSource = new window.EventSource(streamUrl);
    if (btnLive) { btnLive.textContent = "Stop Live Stream"; }
    if (liveStatus) { liveStatus.textContent = "LIVE ●"; }
    liveSource.addEventListener("fork_update", function (ev) {
      try {
        applyLiveUpdate(JSON.parse(ev.data));
      } catch (_err) { /* ignore malformed frame */ }
    });
    liveSource.onerror = function () {
      if (liveStatus) { liveStatus.textContent = "Reconnecting..."; }
    };
  }
  if (btnLive) {
    btnLive.addEventListener("click", toggleLive);
  }
  applyTurn(currentTurn);
})();
"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SimulaFork Replay Studio — Fork #{fork.id} (SIMULATED)</title>
<style>{_CSS}{_REPLAY_EXTRA_CSS}</style>
</head>
<body>
<header>
  <div>
    <a href="/admin/ui">&larr; Dashboard</a> &middot;
    <a href="/admin/ui/forks/{fork.id}">Trace Table</a> &middot;
    <strong>Fork #{fork.id} Replay Studio</strong> &middot;
    mode: <code>{html.escape(mode.upper())}</code> &middot;
    kill switch: <code>{ks_label}</code>
  </div>
  <div class="action-bar">{"".join(action_buttons)}</div>
</header>
<main class="studio-main">
  <div class="sim-banner">
    <span class="sim-tag">SIMULATED CONTENT</span> &mdash;
    Split-screen forensic replay for Fork #{fork.id}
    (<code>{html.escape(fork.corr_key[:24])}</code>).
    Shadow-plane outputs and outbox entries are simulated and NEVER executed on real systems.
  </div>

  <section class="kpi-grid" aria-label="Fork Containment Metrics">
    <div class="kpi-card">
      <div class="kpi-label">Real-World Mutations (Post-Fork)</div>
      <div class="kpi-value {real_kpi_cls}">{real_mutations}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Shadow Outbox Intercepted</div>
      <div class="kpi-value kpi-sim" id="kpi-outbox">{shadow_outbox_n}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Opaque-Handle IFC Violations</div>
      <div class="kpi-value kpi-warn" id="kpi-ifc">{ifc_violations_n}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">MITRE ATT&amp;CK Tactics Observed</div>
      <div class="kpi-value">{tactic_count}</div>
    </div>
  </section>

  <section class="controls-bar" aria-label="Replay Timeline Scrubber">
    <button type="button" id="btn-prev">&larr; Prev</button>
    <button type="button" id="btn-play">Play</button>
    <button type="button" id="btn-next">Next &rarr;</button>
    <button type="button" id="btn-live">Start Live Stream</button>
    <span id="live-status" class="chip sev-low">Ready</span>
    <input type="range" id="turn-scrubber" min="1" max="{total_turns}" value="{total_turns}"
           aria-label="Replay turn scrubber">
    <strong id="turn-readout">
      Turn {len(replay_payload.turns)} / {len(replay_payload.turns)}
    </strong>
    <span class="muted">Keys: &larr; / &rarr; step, Space play</span>
  </section>

  <section class="graph-panel" aria-label="MITRE ATT&CK Kill-Chain Graph">
    <div class="pane-header">
      <h2 style="margin:0;">MITRE ATT&amp;CK Kill-Chain Graph</h2>
      <div>{tactic_chips}</div>
    </div>
    {svg_graph}
  </section>

  <section class="split-grid" aria-label="Split-Screen Real vs Shadow Reality">
    <div class="pane pane-real">
      <div class="pane-header">
        <h2 style="margin:0;">REAL WORLD</h2>
        <span class="chip sev-low">UNTOUCHED ({real_mutations} mutations)</span>
      </div>
      <div id="pane-real-cards">
        {"".join(real_cards) or '<p class="muted">No real-plane turns recorded.</p>'}
      </div>
    </div>
    <div class="pane pane-shadow">
      <div class="pane-header">
        <h2 style="margin:0;">SHADOW WORLD</h2>
        <span class="chip" style="color:var(--sim);">
          SIMULATED ({summary["shadow_turns"]} turns)
        </span>
      </div>
      <div id="pane-shadow-cards">
        {"".join(shadow_cards) or '<p class="muted">No shadow-plane turns recorded.</p>'}
      </div>
    </div>
  </section>

  <section class="inspector-box" aria-label="Selected Turn Inspector">
    <h3 id="inspector-title" style="margin-top:0;">Turn Inspector</h3>
    <div id="inspector-meta" class="muted">Select any turn node or use the scrubber above.</div>
    <pre id="inspector-json">Select a turn to inspect arguments, MITRE tags, and outbox diff.</pre>
  </section>

  <h2>Zero-Privilege Shadow Outbox (Never Executed)</h2>
  <table>
    <thead><tr><th>ID</th><th>Action</th><th>Payload</th><th>Status</th></tr></thead>
    <tbody>{outbox_rows}</tbody>
  </table>
</main>
<script type="application/json" id="sfk-replay-data" nonce="{esc_nonce}">{embedded_json}</script>
<script nonce="{esc_nonce}">{replay_js}</script>
</body>
</html>"""
