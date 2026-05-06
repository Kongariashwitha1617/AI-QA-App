"""
test_chat.py — tests for /chat/stream and /summarize.

What: validates streaming shape, summarization, and error cases.
Why: chat is the highest-risk area for regressions and must stay mockable.
"""
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from models import MediaFile, User
from routers.chat import _format_timestamp


def test_format_timestamp_variants() -> None:
    """Clock formatting should handle None, NaN, under an hour, and H:MM:SS."""
    assert _format_timestamp(None) is None
    assert _format_timestamp(float("nan")) is None
    assert _format_timestamp(94.0) == "1:34"
    # 1 h 1 m 5 s — exercises hour branch
    assert _format_timestamp(3665.0) == "1:01:05"


def test_health(client: TestClient) -> None:
    """Health endpoint should always respond for monitors."""
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


@patch("routers.chat.stream_answer", return_value=iter(["hello", " world"]))
@patch("routers.chat.retrieve_context", return_value=("ctx", None))
@patch("routers.chat.load_index")
def test_chat_stream_pdf(
    mock_load,
    mock_retrieve,
    mock_stream,
    client: TestClient,
    user_and_token: tuple[User, str],
    ready_pdf_file: MediaFile,
) -> None:
    """Streaming chat should emit SSE meta + token events."""
    _, token = user_and_token
    mock_load.return_value = MagicMock()

    r = client.post(
        "/chat/stream",
        headers={"Authorization": f"Bearer {token}"},
        json={"file_id": ready_pdf_file.id, "message": "What is this?"},
    )
    assert r.status_code == 200
    text = r.text
    assert "event: meta" in text
    assert "event: token" in text


@patch("routers.chat.stream_answer", return_value=iter(["ok"]))
@patch("routers.chat.retrieve_context", return_value=("ctx", 0.0))
@patch("routers.chat.load_index")
def test_chat_stream_meta_prefers_segment_refine_timestamp(
    mock_load,
    mock_retrieve,
    mock_stream,
    client: TestClient,
    db_session: Session,
    user_and_token: tuple[User, str],
) -> None:
    """When transcript segments match the question, meta timestamp follows segment start."""
    user, token = user_and_token
    from pathlib import Path

    user_dir = Path("./test_storage_uploads") / str(user.id)
    user_dir.mkdir(parents=True, exist_ok=True)
    disk_path = user_dir / "b.mp3"
    disk_path.write_bytes(b"x")
    faiss_dir = user_dir / "faiss_seg"
    faiss_dir.mkdir(parents=True, exist_ok=True)

    import json

    segs = [
        {"start": 0, "end": 2, "text": "intro only"},
        {"start": 12, "end": 16, "text": "the SampleFiles line is here"},
    ]
    mf = MediaFile(
        owner_id=user.id,
        original_name="b.mp3",
        stored_path=str(disk_path),
        mime_type="audio/mpeg",
        kind="audio",
        status="ready",
        extracted_text="t",
        faiss_index_path=str(faiss_dir.resolve()),
        transcript_json=json.dumps(segs),
    )
    db_session.add(mf)
    db_session.commit()
    db_session.refresh(mf)

    mock_load.return_value = MagicMock()
    r = client.post(
        "/chat/stream",
        headers={"Authorization": f"Bearer {token}"},
        json={"file_id": mf.id, "message": "When is SampleFiles said?"},
    )
    assert r.status_code == 200
    assert "0:12" in r.text


@patch("routers.chat.stream_answer", return_value=iter(["ok"]))
@patch("routers.chat.retrieve_context", return_value=("ctx", 94.0))
@patch("routers.chat.load_index")
def test_chat_stream_includes_timestamp_for_media(
    mock_load,
    mock_retrieve,
    mock_stream,
    client: TestClient,
    db_session: Session,
    user_and_token: tuple[User, str],
) -> None:
    """Audio/video answers should include a formatted timestamp in meta."""
    user, token = user_and_token
    from pathlib import Path

    user_dir = Path("./test_storage_uploads") / str(user.id)
    user_dir.mkdir(parents=True, exist_ok=True)
    disk_path = user_dir / "a.mp3"
    disk_path.write_bytes(b"x")
    faiss_dir = user_dir / "faiss_media"
    faiss_dir.mkdir(parents=True, exist_ok=True)

    mf = MediaFile(
        owner_id=user.id,
        original_name="a.mp3",
        stored_path=str(disk_path),
        mime_type="audio/mpeg",
        kind="audio",
        status="ready",
        extracted_text="hi",
        faiss_index_path=str(faiss_dir.resolve()),
        transcript_json='[{"start":0,"end":1,"text":"hi"}]',
    )
    db_session.add(mf)
    db_session.commit()
    db_session.refresh(mf)

    mock_load.return_value = MagicMock()
    r = client.post(
        "/chat/stream",
        headers={"Authorization": f"Bearer {token}"},
        json={"file_id": mf.id, "message": "Where is hi?"},
    )
    assert r.status_code == 200
    assert "1:34" in r.text  # 94 seconds => 1:34


@patch("routers.chat.set_cached_summary")
@patch("routers.chat.get_cached_summary", return_value=None)
@patch("routers.chat.summarize_text", return_value="- one\n- two")
def test_summarize(mock_sum, _mock_get, _mock_set, client: TestClient, user_and_token: tuple[User, str], ready_pdf_file: MediaFile) -> None:
    """Summarize endpoint should return bullet text from the LLM layer (mocked)."""
    _, token = user_and_token
    r = client.post(
        "/summarize",
        headers={"Authorization": f"Bearer {token}"},
        json={"file_id": ready_pdf_file.id},
    )
    assert r.status_code == 200
    assert "one" in r.json()["summary"]
    assert r.json().get("cached") is False


@patch("routers.chat.summarize_text")
@patch("routers.chat.get_cached_summary", return_value="- cached bullet")
def test_summarize_returns_cache_when_present(mock_get, mock_sum, client: TestClient, user_and_token: tuple[User, str], ready_pdf_file: MediaFile) -> None:
    """Repeated summarize should reuse Redis-backed cache when content unchanged."""
    _, token = user_and_token
    r = client.post(
        "/summarize",
        headers={"Authorization": f"Bearer {token}"},
        json={"file_id": ready_pdf_file.id, "regenerate": False},
    )
    assert r.status_code == 200
    assert "cached bullet" in r.json()["summary"]
    assert r.json().get("cached") is True
    mock_sum.assert_not_called()


@patch("routers.chat.set_cached_summary")
@patch("routers.chat.get_cached_summary", return_value="- stale")
@patch("routers.chat.summarize_text", return_value="- fresh")
def test_summarize_regenerate_bypasses_cache(mock_sum, mock_get, _mock_set, client: TestClient, user_and_token: tuple[User, str], ready_pdf_file: MediaFile) -> None:
    _, token = user_and_token
    r = client.post(
        "/summarize",
        headers={"Authorization": f"Bearer {token}"},
        json={"file_id": ready_pdf_file.id, "regenerate": True},
    )
    assert r.status_code == 200
    assert r.json()["summary"] == "- fresh"
    mock_sum.assert_called_once()


def test_summarize_not_ready(client: TestClient, user_and_token: tuple[User, str], db_session: Session) -> None:
    """Summarize should fail if the file is still processing."""
    user, token = user_and_token
    mf = MediaFile(
        owner_id=user.id,
        original_name="x.pdf",
        stored_path="/nope",
        mime_type="application/pdf",
        kind="pdf",
        status="processing",
        extracted_text=None,
        faiss_index_path=None,
    )
    db_session.add(mf)
    db_session.commit()
    db_session.refresh(mf)

    r = client.post(
        "/summarize",
        headers={"Authorization": f"Bearer {token}"},
        json={"file_id": mf.id},
    )
    assert r.status_code == 409


def test_summarize_no_extracted_text(
    client: TestClient, user_and_token: tuple[User, str], db_session: Session
) -> None:
    """Summarize should reject when the file has no text (e.g. empty PDF body)."""
    user, token = user_and_token
    mf = MediaFile(
        owner_id=user.id,
        original_name="empty.pdf",
        stored_path="/nope",
        mime_type="application/pdf",
        kind="pdf",
        status="ready",
        extracted_text="   ",
        faiss_index_path="/idx",
    )
    db_session.add(mf)
    db_session.commit()
    db_session.refresh(mf)

    r = client.post(
        "/summarize",
        headers={"Authorization": f"Bearer {token}"},
        json={"file_id": mf.id},
    )
    assert r.status_code == 400


@patch("routers.chat.get_cached_answer", return_value=("cached answer", "0:05"))
@patch("routers.chat.load_index")
def test_chat_uses_cache(mock_load, mock_cache, client: TestClient, user_and_token: tuple[User, str], ready_pdf_file):
    """Repeated questions should be able to short-circuit via Redis cache (mocked)."""
    _, token = user_and_token
    r = client.post(
        "/chat/stream",
        headers={"Authorization": f"Bearer {token}"},
        json={"file_id": ready_pdf_file.id, "message": "same"},
    )
    assert r.status_code == 200
    assert "cached answer" in r.text
    mock_load.assert_not_called()


@patch("routers.chat.stream_answer", return_value=iter(["a"]))
@patch("routers.chat.retrieve_context", return_value=("c", None))
@patch("routers.chat.load_index")
@patch("routers.chat.check_rate_limit")
def test_chat_calls_rate_limit(
    mock_rl,
    mock_load,
    mock_retrieve,
    mock_stream,
    client: TestClient,
    user_and_token: tuple[User, str],
    ready_pdf_file: MediaFile,
) -> None:
    """Chat streaming should invoke rate limiting before doing retrieval."""
    _, token = user_and_token
    mock_load.return_value = MagicMock()
    r = client.post(
        "/chat/stream",
        headers={"Authorization": f"Bearer {token}"},
        json={"file_id": ready_pdf_file.id, "message": "q"},
    )
    assert r.status_code == 200
    mock_rl.assert_called_once()


@patch("routers.chat.check_rate_limit", side_effect=ValueError("unexpected"))
def test_chat_stream_500_on_non_http_failure(
    _mock_rl: object,
    client: TestClient,
    user_and_token: tuple[User, str],
    ready_pdf_file: MediaFile,
) -> None:
    """Non-HTTP failures before streaming should become a 500 with detail."""
    _, token = user_and_token
    r = client.post(
        "/chat/stream",
        headers={"Authorization": f"Bearer {token}"},
        json={"file_id": ready_pdf_file.id, "message": "q"},
    )
    assert r.status_code == 500
    assert "Chat failed" in r.json()["detail"]
