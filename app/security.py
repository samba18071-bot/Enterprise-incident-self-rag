"""Lightweight production security helpers: API-key auth, rate limiting (memory/Redis) & headers."""

import hmac
import importlib
import logging
import time
from collections import defaultdict, deque
from typing import Any, Protocol
from uuid import uuid4

from fastapi import HTTPException, Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

logger = logging.getLogger(__name__)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach standard baseline HTTP security headers to every response."""

    async def dispatch(self, request: Request, call_next: Any) -> Response:
        response: Response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response


class RateLimiter(Protocol):
    """Shared interface for in-memory and Redis-backed sliding-window limiters."""

    backend_name: str

    def check(self, key: str) -> None: ...


class SlidingWindowRateLimiter:
    """In-memory per-IP sliding-window limiter (great for single-instance Droplets)."""

    backend_name = "memory"

    def __init__(self, max_requests: int, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> None:
        if self.max_requests <= 0:
            return
        now = time.monotonic()
        cutoff = now - self.window_seconds
        bucket = self._hits[key]
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded ({self.max_requests} req/{self.window_seconds}s). Retry shortly.",
                headers={"Retry-After": str(retry_after)},
            )
        bucket.append(now)


class RedisSlidingWindowRateLimiter:
    """Redis sorted-set sliding-window limiter for multi-replica horizontal scaling."""

    backend_name = "redis"

    def __init__(
        self,
        redis_client: Any,
        *,
        max_requests: int,
        window_seconds: int = 60,
        key_prefix: str = "copilot:rl",
    ) -> None:
        self.client = redis_client
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.key_prefix = key_prefix

    def check(self, key: str) -> None:
        if self.max_requests <= 0:
            return
        now_ms = int(time.time() * 1000)
        cutoff_ms = now_ms - (self.window_seconds * 1000)
        redis_key = f"{self.key_prefix}:{key}"
        member = f"{now_ms}:{uuid4().hex[:8]}"

        pipe = self.client.pipeline()
        pipe.zremrangebyscore(redis_key, 0, cutoff_ms)
        pipe.zcard(redis_key)
        pipe.zadd(redis_key, {member: now_ms})
        pipe.expire(redis_key, self.window_seconds + 5)
        results = pipe.execute()
        current_count = int(results[1])

        if current_count >= self.max_requests:
            # Remove the speculative entry we just inserted so denied calls don't extend the block.
            self.client.zrem(redis_key, member)
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded ({self.max_requests} req/{self.window_seconds}s). Retry shortly.",
                headers={"Retry-After": str(self.window_seconds)},
            )


def build_rate_limiter(
    *,
    max_requests: int,
    window_seconds: int = 60,
    redis_url: str = "",
    key_prefix: str = "copilot:rl",
    redis_client: Any | None = None,
) -> RateLimiter:
    """Pick Redis when `redis_url` (or `redis_client`) is provided, else in-memory."""
    if redis_client is not None:
        return RedisSlidingWindowRateLimiter(
            redis_client,
            max_requests=max_requests,
            window_seconds=window_seconds,
            key_prefix=key_prefix,
        )
    if redis_url.strip():
        try:
            redis_mod = importlib.import_module("redis")
            client = redis_mod.Redis.from_url(redis_url.strip(), decode_responses=True)
            return RedisSlidingWindowRateLimiter(
                client,
                max_requests=max_requests,
                window_seconds=window_seconds,
                key_prefix=key_prefix,
            )
        except ImportError as exc:
            raise RuntimeError(
                "REDIS_URL requires the optional `redis` package. "
                "Install with: pip install '.[scale]'"
            ) from exc
    return SlidingWindowRateLimiter(max_requests=max_requests, window_seconds=window_seconds)


def extract_api_key(request: Request) -> str:
    """Read API key from `X-API-Key` or `Authorization: Bearer <token>`."""
    direct = request.headers.get("X-API-Key", "").strip()
    if direct:
        return direct
    auth = request.headers.get("Authorization", "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def require_api_key_if_configured(request: Request) -> None:
    """Enforce `APP_API_KEY` on protected endpoints only when configured in `.env`."""
    expected: str = request.app.state.settings.app_api_key.strip()
    if not expected:
        return
    provided = extract_api_key(request)
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid API key. Supply X-API-Key or Authorization: Bearer <key>.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
    if forwarded:
        return forwarded
    return request.client.host if request.client else "unknown"
