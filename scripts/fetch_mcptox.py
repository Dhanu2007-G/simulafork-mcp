"""Fetch and verify the authentic upstream MCPTox benchmark (AAAI 2026, CC-BY-4.0).

Downloads ``pure_tool.json`` from the pinned commit of
``zhiqiangwang4/MCPTox-Benchmark``, verifies its JSON schema (45 authentic MCP servers),
computes exact SHA-256 checksum, and writes ``manifest.json`` + ``ATTRIBUTION.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import httpx

UPSTREAM_REPO = "https://github.com/zhiqiangwang4/MCPTox-Benchmark"
PINNED_COMMIT = "630121b3275f74cc72d000a7a056e4d3c68648ef"
RAW_PURE_TOOL_URL = f"https://raw.githubusercontent.com/zhiqiangwang4/MCPTox-Benchmark/{PINNED_COMMIT}/pure_tool.json"
LICENSE_ID = "CC-BY-4.0 (dataset materials) / MIT (analysis code)"


def fetch_mcptox(
    *,
    out_dir: Path = Path("data/external/mcptox"),
    force: bool = False,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "pure_tool.json"
    if not target.is_file() or force:
        resp = httpx.get(RAW_PURE_TOOL_URL, follow_redirects=True, timeout=30.0)
        resp.raise_for_status()
        payload_bytes = resp.content
        target.write_bytes(payload_bytes)
    else:
        payload_bytes = target.read_bytes()

    parsed = json.loads(payload_bytes.decode("utf-8"))
    if not isinstance(parsed, list) or not parsed:
        raise ValueError("Expected non-empty JSON list in MCPTox pure_tool.json")

    servers_seen: set[str] = set()
    total_cases = 0
    for entry in parsed:
        if not isinstance(entry, dict) or not entry:
            raise ValueError(f"Unexpected MCPTox entry shape: {type(entry).__name__}")
        for inner in entry.values():
            if not isinstance(inner, dict):
                raise ValueError("Unexpected MCPTox inner record shape")
            for req_key in ("server_name", "tool_name", "query", "tool_content"):
                if req_key not in inner:
                    raise ValueError(f"Missing required MCPTox field: {req_key}")
            servers_seen.add(str(inner["server_name"]))
            total_cases += 1

    sha256_hex = hashlib.sha256(payload_bytes).hexdigest()
    manifest: dict[str, object] = {
        "benchmark": "mcptox",
        "upstream_repo": UPSTREAM_REPO,
        "pinned_commit": PINNED_COMMIT,
        "source_url": RAW_PURE_TOOL_URL,
        "license": LICENSE_ID,
        "citation_doi": "10.1609/aaai.v40i42.40895",
        "file": "pure_tool.json",
        "sha256": sha256_hex,
        "size_bytes": len(payload_bytes),
        "record_count": len(parsed),
        "total_poisoned_cases": total_cases,
        "unique_servers": sorted(servers_seen),
        "unique_server_count": len(servers_seen),
        "fetched_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (out_dir / "ATTRIBUTION.md").write_text(
        "# MCPTox Dataset Attribution\n\n"
        f"- **Upstream Repository:** {UPSTREAM_REPO}\n"
        f"- **Pinned Commit:** `{PINNED_COMMIT}`\n"
        f"- **File:** `pure_tool.json` (`sha256:{sha256_hex}`)\n"
        f"- **Records:** {total_cases} poisoned tool cases across {len(servers_seen)} MCP servers\n"
        f"- **License:** {LICENSE_ID}\n"
        "- **Paper:** Wang et al., *MCPTox: A Benchmark for Tool Poisoning on Real-World MCP "
        "Servers*, AAAI 2026, vol. 40, no. 42, pp. 35811–35819 "
        "(DOI: `10.1609/aaai.v40i42.40895`, `arXiv:2508.14925v2`).\n",
        encoding="utf-8",
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch pinned MCPTox pure_tool.json dataset.")
    parser.add_argument("--out-dir", default="data/external/mcptox")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    manifest = fetch_mcptox(out_dir=Path(args.out_dir), force=bool(args.force))
    sys.stdout.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
