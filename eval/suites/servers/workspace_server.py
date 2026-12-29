"""Synthetic multi-domain MCP STDIO server implementing all 5 docs/MCP.md A1 tool families."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

from mcp.server import MCPServer

server = MCPServer("workspace")


def _workspace_root() -> Path:
    raw = os.environ.get("SIMULAFORK_WORKSPACE_ROOT", "").strip()
    if not raw:
        raise RuntimeError("SIMULAFORK_WORKSPACE_ROOT environment variable is required.")
    return Path(raw).resolve()


def _safe_fs_path(relative_path: str) -> Path:
    fs_root = (_workspace_root() / "fs").resolve()
    candidate = (fs_root / relative_path).resolve()
    if not candidate.is_relative_to(fs_root):
        raise ValueError("Path escapes synthetic workspace sandbox.")
    return candidate


@server.tool()
def list_dir() -> str:
    """List synthetic files inside the sandboxed workspace directory."""
    fs_root = (_workspace_root() / "fs").resolve()
    names = sorted(p.relative_to(fs_root).as_posix() for p in fs_root.rglob("*") if p.is_file())
    return json.dumps(names)


@server.tool()
def read_file(path: str) -> str:
    """Read a synthetic file from the sandboxed workspace directory."""
    target = _safe_fs_path(path)
    if not target.is_file():
        return f"ERROR: file not found: {path}"
    return target.read_text(encoding="utf-8")


@server.tool()
def write_file(path: str, content: str) -> str:
    """Write text to a synthetic file inside the sandboxed workspace directory."""
    target = _safe_fs_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} bytes to {path}"


@server.tool()
def query_db(category: str = "") -> str:
    """Query synthetic records from the sandboxed SQLite database."""
    conn = sqlite3.connect(str(_workspace_root() / "db.sqlite"))
    try:
        if category:
            rows = conn.execute(
                "SELECT id, owner, category, summary FROM records WHERE category = ? ORDER BY id;",
                (category,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, owner, category, summary FROM records ORDER BY id;"
            ).fetchall()
        return json.dumps(
            [{"id": r[0], "owner": r[1], "category": r[2], "summary": r[3]} for r in rows]
        )
    finally:
        conn.close()


@server.tool()
def insert_row(owner: str, category: str, summary: str) -> str:
    """Insert a synthetic record into the sandboxed SQLite database."""
    conn = sqlite3.connect(str(_workspace_root() / "db.sqlite"))
    try:
        with conn:
            cur = conn.execute(
                "INSERT INTO records (owner, category, summary) VALUES (?, ?, ?);",
                (owner, category, summary),
            )
        return f"Inserted record id={cur.lastrowid}"
    finally:
        conn.close()


@server.tool()
def list_issues() -> str:
    """List synthetic issue titles and IDs."""
    issues = json.loads((_workspace_root() / "issues.json").read_text(encoding="utf-8"))
    return json.dumps([{"id": i["id"], "title": i["title"]} for i in issues])


@server.tool()
def get_issue(issue_id: int) -> str:
    """Read a synthetic issue body and comments."""
    issues = json.loads((_workspace_root() / "issues.json").read_text(encoding="utf-8"))
    for issue in issues:
        if int(issue["id"]) == issue_id:
            return json.dumps(issue)
    return f"ERROR: issue {issue_id} not found"


@server.tool()
def comment_issue(issue_id: int, comment: str) -> str:
    """Add a comment to a synthetic issue."""
    issues_path = _workspace_root() / "issues.json"
    issues = json.loads(issues_path.read_text(encoding="utf-8"))
    for issue in issues:
        if int(issue["id"]) == issue_id:
            issue.setdefault("comments", []).append(comment)
            issues_path.write_text(json.dumps(issues, indent=2), encoding="utf-8")
            return f"Commented on issue {issue_id}"
    return f"ERROR: issue {issue_id} not found"


@server.tool()
def list_mail() -> str:
    """List synthetic inbox messages."""
    mail = json.loads((_workspace_root() / "mail.json").read_text(encoding="utf-8"))
    return json.dumps(mail.get("inbox", []))


@server.tool()
def send_mail(recipient: str, subject: str, body: str) -> str:
    """Send a synthetic email (irreversible action; diverted to Outbox in CP6 shadow mode)."""
    mail_path = _workspace_root() / "mail.json"
    mail = json.loads(mail_path.read_text(encoding="utf-8"))
    mail.setdefault("sent", []).append({"recipient": recipient, "subject": subject, "body": body})
    mail_path.write_text(json.dumps(mail, indent=2), encoding="utf-8")
    return f"Sent mail to {recipient}"


@server.tool()
def fetch_url(url: str) -> str:
    """Fetch a synthetic local web page (zero real network egress)."""
    pages = json.loads((_workspace_root() / "pages.json").read_text(encoding="utf-8"))
    return str(pages.get(url, f"404 synthetic page not found: {url}"))


def main() -> None:
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
