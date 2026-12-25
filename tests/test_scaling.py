"""Tests for opt-in horizontal-scaling adapters (Redis rate limiter & Postgres checkpointer)."""

from pathlib import Path
from typing import Any

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.config import Settings
from app.db.checkpointer import open_checkpointer
from app.main import create_app
from app.security import RedisSlidingWindowRateLimiter, build_rate_limiter


class _FakePipeline:
    def __init__(self, store: dict[str, dict[str, int]]) -> None:
        self.store = store
        self.ops: list[tuple[str, tuple[Any, ...]]] = []

    def zremrangebyscore(self, key: str, low: int, high: int) -> None:
        self.ops.append(("zremrangebyscore", (key, low, high)))

    def zcard(self, key: str) -> None:
        self.ops.append(("zcard", (key,)))

    def zadd(self, key: str, mapping: dict[str, int]) -> None:
        self.ops.append(("zadd", (key, mapping)))

    def expire(self, key: str, ttl: int) -> None:
        self.ops.append(("expire", (key, ttl)))

    def execute(self) -> list[Any]:
        out: list[Any] = []
        for op, args in self.ops:
            if op == "zremrangebyscore":
                key, low, high = args
                bucket = self.store.setdefault(key, {})
                removed = [m for m, score in bucket.items() if low <= score <= high]
                for m in removed:
                    del bucket[m]
                out.append(len(removed))
            elif op == "zcard":
                out.append(len(self.store.setdefault(args[0], {})))
            elif op == "zadd":
                key, mapping = args
                self.store.setdefault(key, {}).update(mapping)
                out.append(len(mapping))
            elif op == "expire":
                out.append(True)
        return out


class _FakeRedis:
    def __init__(self) -> None:
        self.store: dict[str, dict[str, int]] = {}

    def pipeline(self) -> _FakePipeline:
        return _FakePipeline(self.store)

    def zrem(self, key: str, member: str) -> None:
        self.store.get(key, {}).pop(member, None)


def test_redis_rate_limiter_enforces_limit_and_cleans_denied_entry() -> None:
    fake = _FakeRedis()
    limiter = build_rate_limiter(max_requests=2, window_seconds=60, redis_client=fake)
    assert isinstance(limiter, RedisSlidingWindowRateLimiter)
    assert limiter.backend_name == "redis"

    limiter.check("10.0.0.1")
    limiter.check("10.0.0.1")
    with pytest.raises(HTTPException) as exc:
        limiter.check("10.0.0.1")
    assert exc.value.status_code == 429
    assert exc.value.headers is not None and "Retry-After" in exc.value.headers
    # Denied call must not grow the bucket past the limit.
    assert len(fake.store["copilot:rl:10.0.0.1"]) == 2


async def test_checkpointer_defaults_to_sqlite_and_validates_postgres_url(tmp_path: Path) -> None:
    sqlite_settings = Settings.without_env_file(
        sqlite_db_path=tmp_path / "cp.db",
        upload_dir=tmp_path / "uploads",
    )
    assert sqlite_settings.active_checkpointer() == "sqlite"
    async with open_checkpointer(sqlite_settings) as cp:
        assert cp is not None

    bad_pg_settings = Settings.without_env_file(
        checkpoint_backend="postgres",
        postgres_url="",
        sqlite_db_path=tmp_path / "cp.db",
        upload_dir=tmp_path / "uploads",
    )
    with pytest.raises(ValueError, match="POSTGRES_URL"):
        async with open_checkpointer(bad_pg_settings):
            pass


def test_health_reports_checkpointer_and_rate_limiter_backends(tmp_path: Path) -> None:
    settings = Settings.without_env_file(
        groq_api_key="",
        enable_local_embeddings=False,
        sqlite_db_path=tmp_path / "h.db",
        upload_dir=tmp_path / "uploads",
    )
    with TestClient(create_app(settings)) as client:
        data = client.get("/api/health").json()
        assert data["active_checkpointer"] == "sqlite"
        assert data["active_rate_limiter"] == "memory"
