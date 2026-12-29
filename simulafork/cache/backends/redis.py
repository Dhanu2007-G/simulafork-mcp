"""Redis and Upstash REST semantic cache backends with lazy optional imports."""

from __future__ import annotations

import importlib
import json
import math
import os
import time
from collections.abc import Callable
from typing import Any

import httpx

from simulafork.cache.backends.memory import DEFAULT_CACHE_TTL_SEC, CacheEntry


def _entry_key(key_prefix: str, namespace_prefix: str, entry_id: str) -> str:
    return f"{key_prefix}:entry:{namespace_prefix}:{entry_id}"


def _index_key(key_prefix: str, namespace_prefix: str) -> str:
    return f"{key_prefix}:idx:{namespace_prefix}"


def _decode_str(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


class RedisCacheBackend:
    """Redis-backed semantic cache with lazy ``redis`` import and 30-min default TTL."""

    def __init__(
        self,
        redis_url: str | None = None,
        *,
        default_ttl_sec: int = DEFAULT_CACHE_TTL_SEC,
        key_prefix: str = "sfk:cache",
        client: Any = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if default_ttl_sec < 1:
            raise ValueError("default_ttl_sec must be >= 1.")
        self._redis_url = redis_url or os.environ.get("SIMULAFORK_CACHE_REDIS_URL")
        self._default_ttl_sec = default_ttl_sec
        self._key_prefix = key_prefix
        self._client: Any = client
        self._clock: Callable[[], float] = clock if clock is not None else time.time

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._redis_url:
            raise RuntimeError(
                "RedisCacheBackend requires redis_url or SIMULAFORK_CACHE_REDIS_URL."
            )
        try:
            redis_mod = importlib.import_module("redis")
        except ImportError as exc:
            raise RuntimeError(
                "RedisCacheBackend requires the optional 'redis' package "
                "(install simulafork[cache])."
            ) from exc
        self._client = redis_mod.Redis.from_url(self._redis_url, decode_responses=True)
        return self._client

    def put(self, entry: CacheEntry, ttl_sec: float = DEFAULT_CACHE_TTL_SEC) -> None:
        effective_ttl = ttl_sec if ttl_sec > 0.0 else float(self._default_ttl_sec)
        ttl_int = max(1, math.ceil(effective_ttl))
        client = self._get_client()
        e_key = _entry_key(self._key_prefix, entry.namespace_prefix, entry.entry_id)
        i_key = _index_key(self._key_prefix, entry.namespace_prefix)
        payload = json.dumps(entry.to_dict(), separators=(",", ":"))
        client.set(e_key, payload, ex=ttl_int)
        client.sadd(i_key, entry.entry_id)
        client.expire(i_key, max(ttl_int, self._default_ttl_sec))

    def list_namespace(self, namespace_prefix: str) -> list[CacheEntry]:
        client = self._get_client()
        i_key = _index_key(self._key_prefix, namespace_prefix)
        raw_members = client.smembers(i_key)
        if not raw_members:
            return []

        entry_ids = [_decode_str(member) for member in raw_members]
        keys = [_entry_key(self._key_prefix, namespace_prefix, eid) for eid in entry_ids]
        raw_values = client.mget(keys)

        now = self._clock()
        results: list[CacheEntry] = []
        stale_ids: list[str] = []

        for eid, raw_val in zip(entry_ids, raw_values, strict=True):
            if raw_val is None:
                stale_ids.append(eid)
                continue
            data = json.loads(_decode_str(raw_val))
            entry = CacheEntry.from_dict(data)
            if entry.expires_at <= now:
                stale_ids.append(eid)
                continue
            results.append(entry)

        if stale_ids:
            client.srem(i_key, *stale_ids)

        return results

    def delete(self, namespace_prefix: str, entry_id: str) -> bool:
        client = self._get_client()
        e_key = _entry_key(self._key_prefix, namespace_prefix, entry_id)
        i_key = _index_key(self._key_prefix, namespace_prefix)
        deleted = int(client.delete(e_key))
        client.srem(i_key, entry_id)
        return deleted > 0

    def clear_namespace(self, namespace_prefix: str) -> int:
        client = self._get_client()
        i_key = _index_key(self._key_prefix, namespace_prefix)
        raw_members = client.smembers(i_key)
        entry_ids = [_decode_str(member) for member in raw_members] if raw_members else []
        keys = [_entry_key(self._key_prefix, namespace_prefix, eid) for eid in entry_ids]
        deleted = int(client.delete(*keys)) if keys else 0
        client.delete(i_key)
        return deleted


class UpstashRestCacheBackend:
    """Upstash Redis REST API cache backend using ``httpx`` with 30-min default TTL."""

    def __init__(
        self,
        rest_url: str | None = None,
        rest_token: str | None = None,
        *,
        default_ttl_sec: int = DEFAULT_CACHE_TTL_SEC,
        key_prefix: str = "sfk:cache",
        timeout_sec: float = 5.0,
        http_client: httpx.Client | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if default_ttl_sec < 1:
            raise ValueError("default_ttl_sec must be >= 1.")
        resolved_url = rest_url or os.environ.get("UPSTASH_REDIS_REST_URL")
        resolved_token = rest_token or os.environ.get("UPSTASH_REDIS_REST_TOKEN")
        if not resolved_url or not resolved_token:
            raise RuntimeError(
                "UpstashRestCacheBackend requires UPSTASH_REDIS_REST_URL and "
                "UPSTASH_REDIS_REST_TOKEN (or explicit rest_url/rest_token)."
            )
        self._base_url = resolved_url.rstrip("/")
        self._token = resolved_token
        self._default_ttl_sec = default_ttl_sec
        self._key_prefix = key_prefix
        self._owns_client = http_client is None
        self._http: httpx.Client = (
            http_client
            if http_client is not None
            else httpx.Client(
                base_url=self._base_url,
                headers={"Authorization": f"Bearer {self._token}"},
                timeout=timeout_sec,
            )
        )
        self._clock: Callable[[], float] = clock if clock is not None else time.time

    def close(self) -> None:
        """Close the underlying HTTP client if owned by this backend."""
        if self._owns_client:
            self._http.close()

    def _command(self, *args: Any) -> Any:
        url = f"{self._base_url}/"
        response = self._http.post(
            url,
            headers={"Authorization": f"Bearer {self._token}"},
            json=list(args),
        )
        response.raise_for_status()
        body = response.json()
        if isinstance(body, dict):
            if "error" in body and body["error"]:
                raise RuntimeError(f"Upstash REST error: {body['error']}")
            return body.get("result")
        return body

    def put(self, entry: CacheEntry, ttl_sec: float = DEFAULT_CACHE_TTL_SEC) -> None:
        effective_ttl = ttl_sec if ttl_sec > 0.0 else float(self._default_ttl_sec)
        ttl_int = max(1, math.ceil(effective_ttl))
        e_key = _entry_key(self._key_prefix, entry.namespace_prefix, entry.entry_id)
        i_key = _index_key(self._key_prefix, entry.namespace_prefix)
        payload = json.dumps(entry.to_dict(), separators=(",", ":"))
        self._command("SET", e_key, payload, "EX", ttl_int)
        self._command("SADD", i_key, entry.entry_id)
        self._command("EXPIRE", i_key, max(ttl_int, self._default_ttl_sec))

    def list_namespace(self, namespace_prefix: str) -> list[CacheEntry]:
        i_key = _index_key(self._key_prefix, namespace_prefix)
        raw_members = self._command("SMEMBERS", i_key)
        if not isinstance(raw_members, list) or not raw_members:
            return []

        entry_ids = [str(member) for member in raw_members]
        keys = [_entry_key(self._key_prefix, namespace_prefix, eid) for eid in entry_ids]
        raw_values = self._command("MGET", *keys)
        if not isinstance(raw_values, list):
            return []

        now = self._clock()
        results: list[CacheEntry] = []
        stale_ids: list[str] = []

        for eid, raw_val in zip(entry_ids, raw_values, strict=True):
            if raw_val is None:
                stale_ids.append(eid)
                continue
            data = json.loads(str(raw_val))
            entry = CacheEntry.from_dict(data)
            if entry.expires_at <= now:
                stale_ids.append(eid)
                continue
            results.append(entry)

        if stale_ids:
            self._command("SREM", i_key, *stale_ids)

        return results

    def delete(self, namespace_prefix: str, entry_id: str) -> bool:
        e_key = _entry_key(self._key_prefix, namespace_prefix, entry_id)
        i_key = _index_key(self._key_prefix, namespace_prefix)
        deleted = int(self._command("DEL", e_key) or 0)
        self._command("SREM", i_key, entry_id)
        return deleted > 0

    def clear_namespace(self, namespace_prefix: str) -> int:
        i_key = _index_key(self._key_prefix, namespace_prefix)
        raw_members = self._command("SMEMBERS", i_key)
        entry_ids = [str(m) for m in raw_members] if isinstance(raw_members, list) else []
        keys = [_entry_key(self._key_prefix, namespace_prefix, eid) for eid in entry_ids]
        deleted = int(self._command("DEL", *keys) or 0) if keys else 0
        self._command("DEL", i_key)
        return deleted
