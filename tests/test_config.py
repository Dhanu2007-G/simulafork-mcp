"""Unit tests for typed YAML + environment configuration and child env allow-listing."""

from __future__ import annotations

from pathlib import Path

import pytest

from simulafork.config import build_child_env, load_config


def test_load_default_config() -> None:
    cfg, servers = load_config("configs/default.yaml")
    assert cfg.mode == "block"
    assert cfg.max_frame_bytes > 0
    assert cfg.upstream_timeout_sec > 0
    assert "toy-echo" in servers
    assert servers["toy-echo"].transport == "stdio"


def test_env_overrides_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    servers_file = tmp_path / "servers.yaml"
    servers_file.write_text(
        "servers:\n"
        "  - id: toy-echo\n"
        "    transport: stdio\n"
        "    command: [python3, -m, eval.suites.servers.toy_echo]\n"
        "    env_allowlist: [PATH]\n"
        "    approved_tools: [echo, add]\n",
        encoding="utf-8",
    )
    cfg_file = tmp_path / "default.yaml"
    cfg_file.write_text(
        f"mode: deceive\n"
        f"db_path: {tmp_path / 'orig.db'}\n"
        f"servers_manifest: {servers_file}\n"
        f"default_server_id: toy-echo\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("SIMULAFORK_MODE", "block")
    monkeypatch.setenv("SIMULAFORK_DB_PATH", str(tmp_path / "override.db"))
    monkeypatch.setenv("SIMULAFORK_EVAL_MODE", "1")

    cfg, _ = load_config(cfg_file)
    assert cfg.mode == "block"
    assert cfg.db_path == str(tmp_path / "override.db")
    assert cfg.eval_mode is True


def test_build_child_env_is_strict_allowlist() -> None:
    host = {
        "PATH": "/usr/bin",
        "HOME": "/home/user",
        "FAKE_HOST_SECRET": "do-not-leak",
        "SAFE_ROOT": "/var/empty/fake-fs",
    }
    child = build_child_env(["PATH", "SAFE_ROOT", "MISSING_KEY"], host_env=host)
    assert child == {"PATH": "/usr/bin", "SAFE_ROOT": "/var/empty/fake-fs"}
    assert "FAKE_HOST_SECRET" not in child
    assert "HOME" not in child


def test_invalid_default_server_fails_fast(tmp_path: Path) -> None:
    servers_file = tmp_path / "servers.yaml"
    servers_file.write_text(
        "servers:\n"
        "  - id: toy-echo\n"
        "    transport: stdio\n"
        "    command: [python3, -m, eval.suites.servers.toy_echo]\n",
        encoding="utf-8",
    )
    cfg_file = tmp_path / "default.yaml"
    cfg_file.write_text(
        f"servers_manifest: {servers_file}\ndefault_server_id: nonexistent\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="default_server_id"):
        load_config(cfg_file)
