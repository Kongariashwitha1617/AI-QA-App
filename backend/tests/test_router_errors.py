"""
test_router_errors.py — negative paths on HTTP routers (error handling branches).

What: forces `except` blocks in routes to run so coverage stays high.
Why: assignments require robust error handling, not only happy paths.
"""
from collections.abc import Generator
from io import BytesIO
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from database import get_db
from main import app
from models import MediaFile, User


@patch("routers.auth.hash_password", side_effect=RuntimeError("unexpected"))
def test_register_internal_error(_mock_hash: object, client: TestClient) -> None:
    """Registration should map unexpected failures to HTTP 500."""
    r = client.post("/auth/register", json={"email": "z@example.com", "password": "password123"})
    assert r.status_code == 500


@patch("routers.auth.verify_password", side_effect=RuntimeError("unexpected"))
def test_login_internal_error(_mock_verify: object, client: TestClient, db_session: Session) -> None:
    """Login should map unexpected failures to HTTP 500."""
    from security import hash_password

    db_session.add(User(email="loginerr@example.com", hashed_password=hash_password("password123")))
    db_session.commit()

    r = client.post("/auth/login", json={"email": "loginerr@example.com", "password": "password123"})
    assert r.status_code == 500


def test_upload_list_internal_error(client: TestClient, user_and_token: tuple[User, str]) -> None:
    """If listing uploads fails, the API should return HTTP 500."""

    def bad_get_db() -> Generator:
        db = MagicMock()
        q = MagicMock()
        q.filter.return_value = q
        q.order_by.side_effect = RuntimeError("db")
        db.query.return_value = q
        yield db

    app.dependency_overrides[get_db] = bad_get_db
    try:
        _, token = user_and_token
        r = client.get("/upload/list", headers={"Authorization": f"Bearer {token}"})
        assert r.status_code == 500
    finally:
        app.dependency_overrides.clear()


@patch("routers.chat.summarize_text", side_effect=RuntimeError("llm"))
def test_summarize_internal_error(
    _mock_sum: object,
    client: TestClient,
    user_and_token: tuple[User, str],
    ready_pdf_file: MediaFile,
) -> None:
    """Summarize should map unexpected errors to HTTP 500."""
    _, token = user_and_token
    r = client.post(
        "/summarize",
        headers={"Authorization": f"Bearer {token}"},
        json={"file_id": ready_pdf_file.id},
    )
    assert r.status_code == 500


@patch("routers.upload.extract_pdf_text", side_effect=RuntimeError("pdf"))
@patch("routers.upload.build_pdf_index")
def test_upload_processing_error_sets_status_error(
    _mock_index: object,
    _mock_extract: object,
    client: TestClient,
    user_and_token: tuple[User, str],
) -> None:
    """If PDF processing fails, the DB row should end in `error` status."""
    _, token = user_and_token
    files = {"file": ("doc.pdf", BytesIO(b"%PDF-1.4"), "application/pdf")}
    r = client.post("/upload", files=files, headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200
    assert r.json()["status"] == "error"


@patch("routers.chat.get_cached_answer", return_value=(None, None))
@patch("routers.chat.stream_answer", side_effect=RuntimeError("stream boom"))
@patch("routers.chat.retrieve_context", return_value=("ctx", None))
@patch("routers.chat.load_index")
def test_chat_stream_emits_error_event(
    mock_load: object,
    _mock_retrieve: object,
    _mock_stream: object,
    _mock_cache: object,
    client: TestClient,
    user_and_token: tuple[User, str],
    ready_pdf_file: MediaFile,
) -> None:
    """Streaming chat should emit an SSE error event when the model layer fails."""
    from unittest.mock import MagicMock as M

    _, token = user_and_token
    mock_load.return_value = M()
    r = client.post(
        "/chat/stream",
        headers={"Authorization": f"Bearer {token}"},
        json={"file_id": ready_pdf_file.id, "message": "q"},
    )
    assert r.status_code == 200
    assert "event: error" in r.text


@patch("routers.chat._get_ready_file", side_effect=__import__("fastapi").HTTPException(status_code=404))
def test_chat_stream_http_exception_passthrough(
    _mock_ready: object,
    client: TestClient,
    user_and_token: tuple[User, str],
) -> None:
    """HTTPException raised inside chat should surface as the same status code."""
    _, token = user_and_token
    r = client.post(
        "/chat/stream",
        headers={"Authorization": f"Bearer {token}"},
        json={"file_id": 123, "message": "q"},
    )
    assert r.status_code == 404
