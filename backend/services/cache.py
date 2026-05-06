"""
cache.py — Redis cache for identical chat questions.

What: stores full model answers keyed by (user, file, question).
Why: avoids paying OpenAI twice for the same question text.
"""
import hashlib
import json
from typing import Any

from redis.exceptions import RedisError

from services.redis_util import get_redis

CACHE_TTL_SECONDS = 60 * 30
SUMMARY_CACHE_TTL_SECONDS = 60 * 60 * 24


def _cache_key(user_id: int, file_id: int, message: str) -> str:
    """Build a deterministic Redis key from inputs."""
    raw = f"{user_id}:{file_id}:{message.strip().casefold()}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"chatcache:{digest}"


def get_cached_answer(user_id: int, file_id: int, message: str) -> tuple[str | None, str | None]:
    """Return (answer, timestamp_label) or (None, None) if missing / Redis error."""
    try:
        r = get_redis()
        val = r.get(_cache_key(user_id, file_id, message))
        if val is None:
            return None, None
        # json.loads handles strings stored as JSON-encoded strings.
        data: Any = json.loads(val)
        if isinstance(data, dict) and "answer" in data:
            ts = data.get("timestamp")
            return str(data["answer"]), (str(ts) if ts is not None else None)
        return str(data), None
    except RedisError:
        return None, None


def set_cached_answer(
    user_id: int,
    file_id: int,
    message: str,
    answer: str,
    timestamp_label: str | None = None,
) -> None:
    """Store an answer (and optional media timestamp label) with TTL."""
    try:
        r = get_redis()
        payload = json.dumps({"answer": answer, "timestamp": timestamp_label})
        r.setex(_cache_key(user_id, file_id, message), CACHE_TTL_SECONDS, payload)
    except RedisError:
        return


def _summary_cache_key(user_id: int, file_id: int, content_digest: str) -> str:
    """Redis key for summaries keyed by extracted-text fingerprint."""
    return f"summarycache:{user_id}:{file_id}:{content_digest}"


def summary_content_digest(source_text: str) -> str:
    """Stable SHA-256 of normalized extracted content for cache lookups."""
    normalized = source_text.strip().encode("utf-8")
    return hashlib.sha256(normalized).hexdigest()


def get_cached_summary(user_id: int, file_id: int, source_text: str) -> str | None:
    """Return cached summary HTML/text when Redis has an entry for this content."""
    try:
        r = get_redis()
        digest = summary_content_digest(source_text)
        raw = r.get(_summary_cache_key(user_id, file_id, digest))
        if raw is None:
            return None
        data = json.loads(raw)
        if isinstance(data, dict) and "summary" in data:
            return str(data["summary"])
        return str(raw)
    except RedisError:
        return None


def set_cached_summary(user_id: int, file_id: int, source_text: str, summary: str) -> None:
    """Store summary text keyed by user, file, and content fingerprint."""
    try:
        r = get_redis()
        digest = summary_content_digest(source_text)
        payload = json.dumps({"summary": summary})
        r.setex(_summary_cache_key(user_id, file_id, digest), SUMMARY_CACHE_TTL_SECONDS, payload)
    except RedisError:
        return


def invalidate_summary_cache_for_file(user_id: int, file_id: int) -> None:
    """Remove cached summaries for one file (used after delete/re-upload)."""
    try:
        r = get_redis()
        prefix = f"summarycache:{user_id}:{file_id}:"
        for key in r.scan_iter(match=f"{prefix}*"):
            r.delete(key)
    except RedisError:
        return
