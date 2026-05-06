"""
conftest.py — shared pytest fixtures for the backend test suite.

What: resets the SQLite database, provides an API client, and creates users/tokens.
Why: every test starts from a clean slate so failures do not leak state.
"""
from __future__ import annotations

import os
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

# Environment must be set before importing app code that reads Settings.
# `setdefault` lets GitHub Actions (or your shell) choose Postgres/Redis while local dev defaults stay simple.
os.environ.setdefault("DATABASE_URL", "sqlite:///./test_aiapp.db")
os.environ.setdefault("JWT_SECRET", "unit-test-secret-key-please-change-123456")
os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")
os.environ.setdefault("OPENAI_TRANSCRIBE_MODEL", "whisper-1")
# Use an unused local port so Redis-dependent paths fail open in tests
# unless a test explicitly patches Redis calls.
os.environ.setdefault("REDIS_URL", "redis://127.0.0.1:6399/15")
os.environ.setdefault("UPLOAD_DIR", "./test_storage_uploads")

import config

config.get_settings.cache_clear()

from database import Base, SessionLocal, engine  # noqa: E402
from main import app  # noqa: E402
from models import MediaFile, User  # noqa: E402
from security import create_access_token, hash_password  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_disk_storage() -> Generator:
    """Remove any test upload files between tests."""
    p = Path(os.environ["UPLOAD_DIR"])
    if p.exists():
        for child in p.rglob("*"):
            if child.is_file():
                child.unlink()
    yield


@pytest.fixture(autouse=True)
def reset_db() -> Generator:
    """Drop and recreate tables for isolation."""
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield
    SessionLocal().close()


@pytest.fixture()
def client() -> TestClient:
    """FastAPI TestClient wired to our app."""
    return TestClient(app)


@pytest.fixture()
def db_session() -> Generator:
    """Direct SQLAlchemy session for seeding rows in tests."""
    s = SessionLocal()
    try:
        yield s
    finally:
        s.close()


@pytest.fixture()
def user_and_token(db_session: Session) -> tuple[User, str]:
    """Create a user and return (user, bearer_token)."""
    u = User(email="test@example.com", hashed_password=hash_password("password123"))
    db_session.add(u)
    db_session.commit()
    db_session.refresh(u)
    token = create_access_token(u.id)
    return u, token


@pytest.fixture()
def ready_pdf_file(db_session: Session, user_and_token: tuple[User, str]) -> MediaFile:
    """Insert a fake ready PDF row pointing at a tiny on-disk file."""
    user, _ = user_and_token
    user_dir = Path(os.environ["UPLOAD_DIR"]) / str(user.id)
    user_dir.mkdir(parents=True, exist_ok=True)
    disk_path = user_dir / "sample.pdf"
    disk_path.write_bytes(b"%PDF-1.4 minimal")

    mf = MediaFile(
        owner_id=user.id,
        original_name="sample.pdf",
        stored_path=str(disk_path.resolve()),
        mime_type="application/pdf",
        kind="pdf",
        status="ready",
        extracted_text="hello pdf world",
        faiss_index_path=str((user_dir / "faiss_1").resolve()),
        transcript_json=None,
    )
    db_session.add(mf)
    db_session.commit()
    db_session.refresh(mf)
    (user_dir / f"faiss_{mf.id}").mkdir(parents=True, exist_ok=True)
    mf.faiss_index_path = str((user_dir / f"faiss_{mf.id}").resolve())
    db_session.add(mf)
    db_session.commit()
    db_session.refresh(mf)
    return mf
