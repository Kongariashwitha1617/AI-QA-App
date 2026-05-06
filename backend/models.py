"""
models.py — SQLAlchemy table definitions (the database schema).

What: `User` stores accounts; `MediaFile` stores upload metadata and processing results.
Why: the app must remember who uploaded what and where transcripts / indexes live.
"""
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base


class User(Base):
    """A registered user who can upload files and chat."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    files: Mapped[list["MediaFile"]] = relationship("MediaFile", back_populates="owner")


class MediaFile(Base):
    """Metadata for one uploaded PDF, audio, or video file."""

    __tablename__ = "media_files"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    owner_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False)
    original_name: Mapped[str] = mapped_column(String(512), nullable=False)
    stored_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(128), nullable=False)
    # kind is one of: pdf, audio, video (simplifies routing logic).
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    # status tracks async-ish processing: processing -> ready or error.
    status: Mapped[str] = mapped_column(String(32), default="processing", nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Full extracted PDF text (optional but helps summarization without reloading PDF).
    extracted_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Folder path where FAISS index files are stored (only for PDFs).
    faiss_index_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    # JSON string: list of {start, end, text} segments from Whisper.
    transcript_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    owner: Mapped["User"] = relationship("User", back_populates="files")
