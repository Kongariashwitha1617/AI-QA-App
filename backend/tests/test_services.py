"""
test_services.py — unit tests for helpers (cache, rate limit, security, vector text).

What: raises coverage on small modules without spinning up the full HTTP stack.
Why: the assignment requires ~95% coverage across the backend package.
"""
import json
from pathlib import Path
from unittest.mock import MagicMock, mock_open, patch

import pytest
from jose import JWTError
from redis.exceptions import RedisError

from config import Settings
from services import cache, rate_limit
from security import create_access_token, decode_token, hash_password, verify_password
from services.vector_store import extract_pdf_text


def test_password_hash_roundtrip() -> None:
    """Hashing and verification should roundtrip for the same password."""
    h = hash_password("password123")
    assert verify_password("password123", h) is True
    assert verify_password("wrong", h) is False


def test_jwt_roundtrip() -> None:
    """JWT encode/decode should preserve the user id subject."""
    settings = Settings(jwt_secret="x" * 32, jwt_algorithm="HS256", jwt_expire_minutes=30)
    tok = create_access_token(7, settings=settings)
    assert decode_token(tok, settings=settings) == "7"


def test_jwt_bad_token_raises() -> None:
    """Garbage tokens should not decode."""
    settings = Settings(jwt_secret="x" * 32, jwt_algorithm="HS256", jwt_expire_minutes=30)
    with pytest.raises(JWTError):
        decode_token("not-a-jwt", settings=settings)


@patch("services.cache.get_redis")
def test_get_cached_summary_dict_without_summary_key(mock_get_redis) -> None:
    """Non-summary dict payloads should fall back to returning the raw Redis string."""
    r = MagicMock()
    r.get.return_value = '{"foo": 1}'
    mock_get_redis.return_value = r
    assert cache.get_cached_summary(1, 2, "src") == '{"foo": 1}'


@patch("services.cache.get_redis")
def test_invalidate_summary_cache_scan(mock_get_redis) -> None:
    """Deleting uploads should clear summary keys via SCAN + DELETE."""
    r = MagicMock()
    r.scan_iter.return_value = iter(["summarycache:1:5:abc"])
    mock_get_redis.return_value = r
    cache.invalidate_summary_cache_for_file(1, 5)
    r.delete.assert_called_once_with("summarycache:1:5:abc")


@patch("services.cache.get_redis")
def test_summary_cache_roundtrip(mock_get_redis) -> None:
    """Summaries should cache by user/file/content fingerprint."""
    r = MagicMock()
    r.get.return_value = None
    mock_get_redis.return_value = r
    src = "extracted body text"
    assert cache.get_cached_summary(3, 9, src) is None
    cache.set_cached_summary(3, 9, src, "- point one")
    assert r.setex.called
    dig = cache.summary_content_digest(src)
    assert len(dig) == 64
    r.get.return_value = json.dumps({"summary": "- point one"})
    assert cache.get_cached_summary(3, 9, src) == "- point one"


@patch("services.cache.get_redis")
def test_summary_cache_redis_error(mock_get_redis) -> None:
    """Summary cache misses should not raise when Redis is unavailable."""
    mock_get_redis.side_effect = RedisError("down")
    assert cache.get_cached_summary(1, 1, "x") is None


@patch("services.cache.get_redis")
def test_set_summary_cache_ignores_redis_error(mock_get_redis) -> None:
    mock_get_redis.side_effect = RedisError("down")
    cache.set_cached_summary(1, 1, "src", "sum")  # no exception


@patch("services.cache.get_redis")
def test_cache_roundtrip(mock_get_redis) -> None:
    """Cache should store JSON payloads in Redis when available."""
    r = MagicMock()
    r.get.return_value = None
    mock_get_redis.return_value = r

    assert cache.get_cached_answer(1, 2, "q") == (None, None)
    cache.set_cached_answer(1, 2, "q", "ans", "0:10")
    assert r.setex.called

    r.get.return_value = json.dumps({"answer": "ans", "timestamp": "0:10"})
    assert cache.get_cached_answer(1, 2, "q") == ("ans", "0:10")


@patch("services.rate_limit.get_redis")
def test_rate_limit_sets_expiry_on_first_hit(mock_get_redis) -> None:
    """First request in a window should set Redis key TTL (the EXPIRE call)."""
    r = MagicMock()
    r.incr.return_value = 1
    mock_get_redis.return_value = r
    rate_limit.check_rate_limit(123)
    r.expire.assert_called_once()


@patch("services.rate_limit.get_redis")
def test_rate_limit_blocks_after_20(mock_get_redis) -> None:
    """The 21st request in a minute window should be rejected."""
    r = MagicMock()
    r.incr.return_value = 21
    mock_get_redis.return_value = r

    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        rate_limit.check_rate_limit(99)
    assert exc.value.status_code == 429


@patch("services.rate_limit.get_redis")
def test_rate_limit_ignores_redis_down(mock_get_redis) -> None:
    """If Redis errors, rate limiting should fail open (do not block the app)."""
    mock_get_redis.side_effect = RedisError("down")
    rate_limit.check_rate_limit(1)  # no exception


@patch("services.redis_util.get_redis")
def test_redis_ping_true(mock_get) -> None:
    """When Redis responds to PING, redis_ping should be True."""
    from services import redis_util

    redis_util.get_redis.cache_clear()
    r = MagicMock()
    r.ping.return_value = True
    mock_get.return_value = r
    assert redis_util.redis_ping() is True


@patch("services.redis_util.get_redis")
def test_redis_ping_false_on_error(mock_get) -> None:
    """redis_ping should return False when the server cannot be contacted."""
    from services import redis_util

    redis_util.get_redis.cache_clear()
    mock_get.side_effect = RedisError("nope")
    assert redis_util.redis_ping() is False


@patch("services.redis_util.redis.Redis.from_url", side_effect=RedisError("bad url"))
def test_get_redis_constructor_failure(mock_from_url) -> None:
    """If Redis client construction fails, get_redis should propagate the error."""
    from services import redis_util

    redis_util.get_redis.cache_clear()
    with pytest.raises(RedisError):
        redis_util.get_redis()


def test_extract_pdf_text_invalid_path() -> None:
    """Missing files should raise a RuntimeError with a helpful message."""
    with pytest.raises(RuntimeError):
        extract_pdf_text("this-path-should-not-exist-123.pdf")


def test_llm_stream_answer_yields_text(monkeypatch) -> None:
    """stream_answer should yield streamed model tokens (OpenAI client mocked)."""
    from services import llm

    class _Chunk:
        content = "hi"

    fake_llm = MagicMock()
    fake_llm.stream.return_value = [_Chunk()]

    monkeypatch.setattr(llm, "ChatOpenAI", MagicMock(return_value=fake_llm))

    settings = Settings(openai_api_key="k", openai_chat_model="gpt-4o-mini")
    out = "".join(llm.stream_answer(settings, "ctx", "q"))
    assert "hi" in out


def test_llm_stream_answer_surfaces_errors(monkeypatch) -> None:
    """Provider failures should become RuntimeError for consistent API error handling."""
    from services import llm

    fake_llm = MagicMock()
    fake_llm.stream.side_effect = RuntimeError("boom")
    monkeypatch.setattr(llm, "ChatOpenAI", MagicMock(return_value=fake_llm))

    settings = Settings(openai_api_key="k", openai_chat_model="gpt-4o-mini")
    with pytest.raises(RuntimeError):
        next(llm.stream_answer(settings, "ctx", "q"))


def test_summarize_text_happy_path(monkeypatch) -> None:
    """summarize_text should return model content from invoke()."""
    from services import llm

    fake_resp = MagicMock()
    fake_resp.content = "- one"

    fake_llm = MagicMock()
    fake_llm.invoke.return_value = fake_resp
    monkeypatch.setattr(llm, "ChatOpenAI", MagicMock(return_value=fake_llm))

    settings = Settings(openai_api_key="k", openai_chat_model="gpt-4o-mini")
    assert "one" in llm.summarize_text(settings, "long text")


def test_summarize_text_errors(monkeypatch) -> None:
    """summarize_text should wrap failures as RuntimeError."""
    from services import llm

    fake_llm = MagicMock()
    fake_llm.invoke.side_effect = ValueError("nope")
    monkeypatch.setattr(llm, "ChatOpenAI", MagicMock(return_value=fake_llm))

    settings = Settings(openai_api_key="k", openai_chat_model="gpt-4o-mini")
    with pytest.raises(RuntimeError):
        llm.summarize_text(settings, "text")


def test_summarize_text_retries_on_model_404(monkeypatch) -> None:
    """Stale model ids should fall back when provider returns a 404-style error."""
    from services import llm

    fake_resp = MagicMock()
    fake_resp.content = "- ok"

    bad_llm = MagicMock()
    bad_llm.invoke.side_effect = RuntimeError(
        "404 model missing-model not found"
    )
    good_llm = MagicMock()
    good_llm.invoke.return_value = fake_resp

    ctor = MagicMock(side_effect=[bad_llm, good_llm])
    monkeypatch.setattr(llm, "ChatOpenAI", ctor)

    settings = Settings(openai_api_key="k", openai_chat_model="missing-model")
    assert "ok" in llm.summarize_text(settings, "text")
    assert ctor.call_count == 2


def test_stream_answer_retries_on_model_404(monkeypatch) -> None:
    from services import llm

    class _Chunk:
        content = "ok"

    bad_llm = MagicMock()
    bad_llm.stream.side_effect = RuntimeError(
        "404 model missing-model not found"
    )
    good_llm = MagicMock()
    good_llm.stream.return_value = [_Chunk()]

    ctor = MagicMock(side_effect=[bad_llm, good_llm])
    monkeypatch.setattr(llm, "ChatOpenAI", ctor)

    settings = Settings(openai_api_key="k", openai_chat_model="missing-model")
    assert "ok" in "".join(llm.stream_answer(settings, "ctx", "q"))
    assert ctor.call_count == 2


def test_summarize_text_retries_on_rate_limit(monkeypatch) -> None:
    """Transient 429 / quota bursts should retry before failing."""
    from services import llm

    fake_resp = MagicMock()
    fake_resp.content = "- ok"

    fake_llm = MagicMock()
    fake_llm.invoke.side_effect = [
        RuntimeError(
            "429 You exceeded your current quota ... retry in about 25 seconds ..."
        ),
        fake_resp,
    ]
    monkeypatch.setattr(llm, "ChatOpenAI", MagicMock(return_value=fake_llm))
    sleep_mock = MagicMock()
    monkeypatch.setattr(llm.time, "sleep", sleep_mock)

    settings = Settings(openai_api_key="k", openai_chat_model="gpt-4o-mini")
    assert "ok" in llm.summarize_text(settings, "text")
    assert fake_llm.invoke.call_count == 2
    sleep_mock.assert_called_once()


def test_stream_answer_retries_on_rate_limit(monkeypatch) -> None:
    from services import llm

    class _Chunk:
        content = "ok"

    fake_llm = MagicMock()
    fake_llm.stream.side_effect = [
        RuntimeError("429 resource exhausted ... retry in about 10 seconds"),
        [_Chunk()],
    ]
    monkeypatch.setattr(llm, "ChatOpenAI", MagicMock(return_value=fake_llm))
    sleep_mock = MagicMock()
    monkeypatch.setattr(llm.time, "sleep", sleep_mock)

    settings = Settings(openai_api_key="k", openai_chat_model="gpt-4o-mini")
    assert "ok" in "".join(llm.stream_answer(settings, "ctx", "q"))
    assert fake_llm.stream.call_count == 2
    sleep_mock.assert_called_once()


def test_retry_after_seconds_parsing() -> None:
    from services import llm

    assert llm._retry_after_seconds(RuntimeError("retry in about 99 seconds")) == 99.0
    assert llm._retry_after_seconds(RuntimeError("retry in 12.5 seconds")) == 12.5
    assert llm._retry_after_seconds(RuntimeError("nothing")) == 25.0
    assert llm._retry_after_seconds(RuntimeError("retry in about 500 seconds")) == 120.0


def test_summarize_exhausts_rate_limit_retries(monkeypatch) -> None:
    from services import llm

    fake_llm = MagicMock()
    fake_llm.invoke.side_effect = RuntimeError("429 quota exceeded")
    monkeypatch.setattr(llm, "ChatOpenAI", MagicMock(return_value=fake_llm))
    monkeypatch.setattr(llm, "_chat_model_candidates", lambda _p: ("one",))
    monkeypatch.setattr(llm.time, "sleep", MagicMock())

    settings = Settings(openai_api_key="k", openai_chat_model="one")
    with pytest.raises(RuntimeError, match="Summarization failed"):
        llm.summarize_text(settings, "text")
    assert fake_llm.invoke.call_count == 3


def test_stream_answer_all_models_fail(monkeypatch) -> None:
    from services import llm

    fake_llm = MagicMock()
    fake_llm.stream.side_effect = RuntimeError("404 models/x is not found")
    monkeypatch.setattr(llm, "ChatOpenAI", MagicMock(return_value=fake_llm))
    monkeypatch.setattr(llm, "_chat_model_candidates", lambda _p: ("a", "b"))

    settings = Settings(openai_api_key="k")
    with pytest.raises(RuntimeError, match="LLM streaming failed"):
        list(llm.stream_answer(settings, "ctx", "q"))


def test_summarize_text_empty_model_list(monkeypatch) -> None:
    from services import llm

    monkeypatch.setattr(llm, "_chat_model_candidates", lambda _p: ())
    settings = Settings(openai_api_key="k")
    with pytest.raises(RuntimeError, match="Summarization failed"):
        llm.summarize_text(settings, "text")


@patch("builtins.open", new_callable=mock_open, read_data=b"x")
@patch("services.transcribe._get_client")
def test_transcribe_with_whisper_reads_file(mock_get_client, _mock_open) -> None:
    """Local Whisper model should return transcript text and timestamp JSON."""
    from services import transcribe

    seg = {"start": 0.0, "end": 1.0, "text": "hi"}
    resp = MagicMock()
    resp.text = "hi"
    resp.segments = [seg]

    client = MagicMock()
    client.audio.transcriptions.create.return_value = resp
    mock_get_client.return_value = client

    settings = Settings(openai_api_key="k", openai_transcribe_model="whisper-1")
    text, tjson = transcribe.transcribe_with_whisper("dummy.mp3", settings)
    assert "hi" in text
    assert "hi" in tjson


@patch("builtins.open", new_callable=mock_open, read_data=b"x")
@patch("services.transcribe._get_client")
def test_transcribe_runtime_error_wrapped(mock_get_client, _mock_open) -> None:
    """Model failures should be wrapped as RuntimeError for route handling."""
    from services import transcribe

    client = MagicMock()
    client.audio.transcriptions.create.side_effect = RuntimeError("decode fail")
    mock_get_client.return_value = client

    settings = Settings(openai_api_key="k", openai_transcribe_model="whisper-1")
    with pytest.raises(RuntimeError):
        transcribe.transcribe_with_whisper("x.mp3", settings)


@patch("builtins.open", new_callable=mock_open, read_data=b"x")
@patch("services.transcribe._get_client")
def test_transcribe_skips_empty_segment_text(mock_get_client, _mock_open) -> None:
    """Segments with blank text should be ignored."""
    from services import transcribe

    resp = MagicMock()
    resp.text = "kept"
    resp.segments = [
        {"start": 0.0, "end": 1.0, "text": "   "},
        {"start": 1.0, "end": 2.0, "text": "kept"},
    ]

    client = MagicMock()
    client.audio.transcriptions.create.return_value = resp
    mock_get_client.return_value = client

    settings = Settings(openai_api_key="k", openai_transcribe_model="whisper-1")
    text, tjson = transcribe.transcribe_with_whisper("x.mp3", settings)
    assert "kept" in text
    assert "kept" in tjson


@patch("builtins.open", new_callable=mock_open, read_data=b"x")
@patch("services.transcribe._get_client")
def test_transcribe_raises_when_no_text(mock_get_client, _mock_open) -> None:
    """If Whisper returns no speech text, we should raise a clear RuntimeError."""
    from services import transcribe

    resp = MagicMock()
    resp.text = "   "
    resp.segments = [{"start": 0.0, "end": 1.0, "text": "   "}]
    client = MagicMock()
    client.audio.transcriptions.create.return_value = resp
    mock_get_client.return_value = client

    settings = Settings(openai_api_key="k", openai_transcribe_model="whisper-1")
    with pytest.raises(RuntimeError):
        transcribe.transcribe_with_whisper("x.mp3", settings)


def test_audio_path_for_openai_mp4_runs_ffmpeg(monkeypatch, tmp_path) -> None:
    """MP4 uploads should be re-encoded to WAV before OpenAI (avoids decode 400s)."""
    from services import transcribe

    mp4 = tmp_path / "clip.mp4"
    mp4.write_bytes(b"%PDF-fake-video")

    def fake_run(cmd, **kwargs):
        assert cmd[0] == "ffmpeg"
        out = Path(cmd[-1])
        out.write_bytes(b"x")
        return MagicMock(returncode=0)

    monkeypatch.setattr(transcribe.subprocess, "run", fake_run)
    upload_path, temp = transcribe._audio_path_for_openai(str(mp4))
    assert str(upload_path).endswith(".wav")
    assert temp is not None
    assert Path(upload_path).exists()
    Path(upload_path).unlink(missing_ok=True)


def test_audio_path_for_openai_mp3_no_temp(tmp_path) -> None:
    from services import transcribe

    p = tmp_path / "a.mp3"
    p.write_bytes(b"x")
    upload_path, temp = transcribe._audio_path_for_openai(str(p))
    assert temp is None
    assert upload_path.endswith("a.mp3")


@patch("services.vector_store.FAISS")
@patch("services.vector_store._openai_embeddings")
def test_build_and_load_pdf_index(mock_openai_embeddings, mock_faiss, tmp_path) -> None:
    """PDF index build should split text and persist via FAISS.save_local."""
    from services import vector_store

    store = MagicMock()
    mock_faiss.from_documents.return_value = store

    settings = Settings(openai_api_key="k")
    d = tmp_path / "idx"
    vector_store.build_pdf_index("word " * 200, str(d), settings)
    store.save_local.assert_called()


@patch("services.vector_store.FAISS")
@patch("services.vector_store._openai_embeddings")
def test_build_transcript_index(mock_openai_embeddings, mock_faiss, tmp_path) -> None:
    """Transcript indexing should group segments and persist FAISS."""
    from services import vector_store

    store = MagicMock()
    mock_faiss.from_documents.return_value = store

    settings = Settings(openai_api_key="k")
    payload = '[{"start":0,"end":1,"text":"hello world"}]'
    vector_store.build_transcript_index(payload, str(tmp_path / "idx"), settings)
    store.save_local.assert_called()


def test_retrieve_context() -> None:
    """retrieve_context should join document texts and pick a timestamp if present."""
    from services import vector_store

    doc = MagicMock()
    doc.page_content = "chunk"
    doc.metadata = {"start": 12.5}

    store = MagicMock()
    store.similarity_search.return_value = [doc]

    ctx, ts = vector_store.retrieve_context(store, "q", k=2)
    assert "chunk" in ctx
    assert "[0:12]" in ctx or "[0:13]" in ctx
    assert ts == 12.5


def test_retrieve_context_empty() -> None:
    """If similarity_search returns nothing, context should be empty."""
    from services import vector_store

    store = MagicMock()
    store.similarity_search.return_value = []
    ctx, ts = vector_store.retrieve_context(store, "q", k=2)
    assert ctx == ""
    assert ts is None


def test_retrieve_context_prefers_chunk_with_keywords() -> None:
    """Jump time should track the chunk that matches query tokens (e.g. closing line), not always 0:00."""
    from services import vector_store

    d0 = MagicMock()
    d0.page_content = "early voice checks one two three"
    d0.metadata = {"start": 0.0, "end": 8.0}
    d1 = MagicMock()
    d1.page_content = "closing thanks — SampleFiles dot com provides this audio"
    d1.metadata = {"start": 18.0, "end": 26.0}
    store = MagicMock()
    store.similarity_search.return_value = [d0, d1]
    _, ts = vector_store.retrieve_context(store, "When is SampleFiles mentioned?", k=2)
    assert ts == 18.0


def test_retrieve_context_equal_scores_pick_latest_start() -> None:
    """When keyword overlap ties, prefer the later timestamp (typical for duplicate keywords)."""
    from services import vector_store

    a = MagicMock()
    a.page_content = "word audio intro"
    a.metadata = {"start": 1.0}
    b = MagicMock()
    b.page_content = "word audio outro"
    b.metadata = {"start": 19.0}
    store = MagicMock()
    store.similarity_search.return_value = [a, b]
    _, ts = vector_store.retrieve_context(store, "audio", k=2)
    assert ts == 19.0


@patch("services.vector_store.FAISS")
@patch("services.vector_store._openai_embeddings")
def test_load_index(mock_openai_embeddings, mock_faiss) -> None:
    """load_index should call FAISS.load_local with dangerous deserialization enabled."""
    from services import vector_store

    mock_faiss.load_local.return_value = MagicMock()
    settings = Settings(openai_api_key="k")
    vector_store.load_index("C:\\tmp\\idx", settings)
    mock_faiss.load_local.assert_called()


def test_build_transcript_index_empty_raises(tmp_path) -> None:
    """Empty transcript JSON should raise a clear error."""
    from services import vector_store

    settings = Settings(openai_api_key="k")
    with pytest.raises(ValueError):
        vector_store.build_transcript_index("[]", str(tmp_path / "idx"), settings)


@patch("services.cache.get_redis")
def test_cache_non_dict_payload(mock_get_redis) -> None:
    """If Redis stores a bare JSON string, cache should still return a string answer."""
    r = MagicMock()
    r.get.return_value = json.dumps("plain")
    mock_get_redis.return_value = r

    assert cache.get_cached_answer(1, 2, "q") == ("plain", None)
