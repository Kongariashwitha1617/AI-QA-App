"""
redis_util.py — small helpers for Redis connections.

What: creates a shared Redis client used for caching and rate limiting.
Why: one connection pool avoids opening a new TCP connection on every request.
"""
from functools import lru_cache

import redis
from redis.exceptions import RedisError

from config import get_settings


@lru_cache
def get_redis() -> redis.Redis:
    """
    Return a cached Redis client.

    `decode_responses=True` gives Python str values instead of bytes.
    """
    settings = get_settings()
    try:
        return redis.Redis.from_url(settings.redis_url, decode_responses=True)
    except RedisError:
        # Re-raise after import so importers can catch RedisError broadly.
        raise


def redis_ping() -> bool:
    """Return True if Redis answers PING; used by health checks in tests."""
    try:
        r = get_redis()
        return bool(r.ping())
    except RedisError:
        return False
