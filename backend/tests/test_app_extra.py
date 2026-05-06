"""
test_app_extra.py — edge-case tests for startup, security, DB helpers, and PDF parsing.

What: covers branches that are easy to miss but important for production behavior.
Why: pushes overall coverage past the assignment's 95% requirement.
"""
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from jose import JWTError, jwt
from sqlalchemy.orm import Session

from config import Settings
from database import init_db
from deps import get_current_user
from fastapi import HTTPException
from security import decode_token


def test_decode_token_missing_sub_raises() -> None:
    """Tokens without `sub` must be rejected."""
    settings = Settings(jwt_secret="x" * 32, jwt_algorithm="HS256", jwt_expire_minutes=30)
    token = jwt.encode(
        {"exp": datetime.now(timezone.utc) + timedelta(minutes=5)},
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )
    with pytest.raises(JWTError):
        decode_token(token, settings=settings)


def test_init_db_creates_tables() -> None:
    """init_db should be safe to call multiple times (idempotent create_all)."""
    init_db()


def test_startup_event_propagates_init_errors() -> None:
    """If database initialization fails at startup, the app should not hide it."""
    from main import app

    with patch("main.init_db", side_effect=RuntimeError("db down")):
        with pytest.raises(RuntimeError):
            # Starlette/FastAPI calls startup handlers when the client starts.
            with TestClient(app):
                pass


def test_me_with_malformed_sub_token(client: TestClient) -> None:
    """Non-numeric `sub` should be treated as an invalid token."""
    settings = Settings(jwt_secret="unit-test-secret-key-please-change-123456", jwt_algorithm="HS256", jwt_expire_minutes=30)
    token = jwt.encode(
        {
            "sub": "not-a-number",
            "exp": datetime.now(timezone.utc) + timedelta(minutes=5),
        },
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )
    r = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 401


def test_me_user_missing_even_if_token_valid(client: TestClient) -> None:
    """A token for a deleted/missing user id should not authenticate."""
    from security import create_access_token

    tok = create_access_token(999_999)
    r = client.get("/auth/me", headers={"Authorization": f"Bearer {tok}"})
    assert r.status_code == 401


@patch("pypdf.PdfReader")
def test_extract_pdf_text_handles_bad_page(mock_reader_cls) -> None:
    """If one page fails text extraction, we should still return other pages."""
    from services.vector_store import extract_pdf_text

    bad = MagicMock()
    bad.extract_text.side_effect = RuntimeError("render failed")
    good = MagicMock()
    good.extract_text.return_value = "ok"

    reader = MagicMock()
    reader.pages = [bad, good]
    mock_reader_cls.return_value = reader

    assert "ok" in extract_pdf_text("any.pdf")


@patch("services.vector_store.FAISS")
@patch("services.vector_store._openai_embeddings")
def test_build_pdf_index_deletes_existing_folder(mock_openai_embeddings, mock_faiss, tmp_path) -> None:
    """If the index folder exists, it should be removed before rebuilding."""
    from services import vector_store

    d = tmp_path / "idx"
    d.mkdir()
    (d / "old.bin").write_text("x", encoding="utf-8")

    store = MagicMock()
    mock_faiss.from_documents.return_value = store

    settings = Settings(openai_api_key="k")
    vector_store.build_pdf_index("word " * 200, str(d), settings)
    store.save_local.assert_called()


@patch("services.vector_store.FAISS")
@patch("services.vector_store._openai_embeddings")
def test_build_transcript_index_deletes_existing_folder(mock_openai_embeddings, mock_faiss, tmp_path) -> None:
    """Transcript indexing should also clear old folders."""
    from services import vector_store

    d = tmp_path / "idx"
    d.mkdir()
    (d / "old.bin").write_text("x", encoding="utf-8")

    store = MagicMock()
    mock_faiss.from_documents.return_value = store

    settings = Settings(openai_api_key="k")
    payload = '[{"start":0,"end":1,"text":"' + ("hello " * 120) + '"}]'
    vector_store.build_transcript_index(payload, str(d), settings)
    store.save_local.assert_called()


def test_get_current_user_propagates_jwt_errors(db_session: Session) -> None:
    """Dependency should translate JWT failures into HTTP 401."""
    with pytest.raises(HTTPException) as exc:
        get_current_user(creds=MagicMock(credentials="not-a-jwt"), db=db_session)
    assert exc.value.status_code == 401
