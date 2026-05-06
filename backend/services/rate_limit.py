"""
rate_limit.py — per-user request throttling using Redis.

What: counts API actions per rolling minute bucket in Redis.
Why: protects OpenAI spend and satisfies the assignment's rate-limit bonus.
"""
from fastapi import HTTPException, status
from redis.exceptions import RedisError

from services.redis_util import get_redis

# Maximum allowed chat/summarize (expensive) calls per minute per user.
MAX_CALLS_PER_MINUTE = 20


def check_rate_limit(user_id: int) -> None:
    """
    Increment the user's counter and raise 429 if they exceeded the limit.

    Silent failure mode: if Redis is down, we allow the request so the app still works
    locally without Redis (Docker Compose should still run Redis for production-like use).
    """
    try:
        r = get_redis()
        key = f"ratelimit:{user_id}"
        # INCR returns the new value after incrementing.
        n = int(r.incr(key))
        # Only set TTL on the first hit in the window so the window is 60 seconds.
        if n == 1:
            r.expire(key, 60)
        if n > MAX_CALLS_PER_MINUTE:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded: max 20 requests per minute.",
            )
    except HTTPException:
        raise
    except RedisError:
        # If Redis is unavailable, skip limiting instead of failing every request.
        return
