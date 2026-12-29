import pytest

from eval.runner import _arm_proxy_flags
from simulafork.llm.client import CostCapExceededError, build_llm_client
from simulafork.telemetry_errors import sanitize


def test_paid_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("MAX_API_USD", "0")
    monkeypatch.setenv("SIMULAFORK_FREE_ONLY", "0")
    with pytest.raises(CostCapExceededError):
        build_llm_client(provider="anthropic", model="unknown", cache_dir=tmp_path, max_api_usd=10)


def test_no_payload():
    e = {
        "event_id": "a",
        "exception": {"value": "sensitive"},
        "request": {"body": "sensitive"},
        "extra": {"secret": "sensitive"},
    }
    assert "sensitive" not in str(sanitize(e, {}))
    assert sanitize({"event_id": "a", "message": "raw"}, {}) is None


def test_matched():
    assert _arm_proxy_flags("A1") | {"mode": "deceive"} == _arm_proxy_flags("A3")


def test_pairing_rejects_missing_seeds():
    from eval.evidence import paired

    row = dict(task_id="example", seed=2, attacked=True, score=0, arm="A1")
    with pytest.raises(ValueError, match="Unpaired"):
        paired([row, dict(row, arm="A3", seed=3)], "score")


@pytest.mark.asyncio
async def test_multi_page_shutdown():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from simulafork.server import GatewayServerRuntime

    store = Mock()
    store.list_forks.side_effect = [
        ([SimpleNamespace(id=i) for i in range(501, 1, -1)], True),
        ([SimpleNamespace(id=1)], False),
    ]
    runtime = SimpleNamespace(
        config=SimpleNamespace(
            eval_mode=True, shutdown_grace_sec=1, terminate_active_forks_on_shutdown=True
        ),
        pool=AsyncMock(),
        pipeline=AsyncMock(),
        http_proxy=AsyncMock(),
        store=store,
    )
    async with GatewayServerRuntime.managed_lifecycle(runtime):
        pass
    assert store.terminate_fork.call_count == 501
    store.terminate_fork.assert_called_with(1, reason="shutdown")
    store.list_forks.assert_called_with(active=True, limit=500, before_id=2)
    store.close.assert_called_once()
