"""
upload.py — multipart uploads for PDF / audio / video.

What: saves bytes to disk, writes metadata to Postgres, kicks off processing.
Why: the chatbot needs stored content plus FAISS indexes or transcripts.
"""
from __future__ import annotations

import re
import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from config import get_settings
from database import get_db
from deps import get_current_user
from models import MediaFile, User
from schemas import FileMetaResponse, UploadResponse
from services.cache import invalidate_summary_cache_for_file
from services.transcribe import transcribe_with_openai
from services.vector_store import build_pdf_index, build_transcript_index, extract_pdf_text
from services.video_probe import video_has_audio_stream
from services.video_visual import process_video_visual, transcribe_suggests_visual_fallback

router = APIRouter(tags=["upload"])

ALLOWED_EXTENSIONS = {".pdf", ".mp3", ".mp4", ".wav"}


def _safe_filename(name: str) -> str:
    """Remove risky characters so paths stay predictable on disk."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    return (cleaned or "file")[:200]


def _path_must_be_under(path: Path, base: Path) -> bool:
    """Return True if path resolves inside base (anti-path-traversal for deletes)."""
    try:
        return path.resolve().is_relative_to(base.resolve())
    except (OSError, ValueError):
        return False


def _remove_upload_files(settings: object, mf: MediaFile) -> None:
    """Best-effort delete of stored bytes and FAISS directory."""
    sp = Path(mf.stored_path)
    if sp.is_file() and _path_must_be_under(sp, Path(settings.upload_dir)):
        try:
            sp.unlink(missing_ok=True)
        except OSError:
            pass
    idx = mf.faiss_index_path
    if idx:
        ip = Path(idx)
        if ip.is_dir() and _path_must_be_under(ip, Path(settings.upload_dir)):
            try:
                shutil.rmtree(ip, ignore_errors=True)
            except OSError:
                pass


def _kind_from_ext(ext: str) -> str:
    """Map a file extension to our internal kind label."""
    e = ext.lower()
    if e == ".pdf":
        return "pdf"
    if e in {".mp3", ".wav"}:
        return "audio"
    if e == ".mp4":
        return "video"
    raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unsupported file type")


@router.post("/upload", response_model=UploadResponse)
async def upload_file(
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UploadResponse:
    """Accept an upload, persist it, and process it into searchable form."""
    settings = get_settings()
    try:
        original = file.filename or "upload"
        suffix = Path(original).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unsupported file type")

        kind = _kind_from_ext(suffix)
        token = uuid.uuid4().hex
        disk_name = f"{token}_{_safe_filename(original)}"
        user_dir = Path(settings.upload_dir) / str(user.id)
        user_dir.mkdir(parents=True, exist_ok=True)
        dest_path = user_dir / disk_name

        total = 0
        try:
            with dest_path.open("wb") as out:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > settings.max_upload_bytes:
                        raise HTTPException(
                            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            detail="File too large",
                        )
                    out.write(chunk)
        except HTTPException:
            if dest_path.exists():
                dest_path.unlink(missing_ok=True)
            raise

        mf = MediaFile(
            owner_id=user.id,
            original_name=original,
            stored_path=str(dest_path.resolve()),
            mime_type=file.content_type or "application/octet-stream",
            kind=kind,
            status="processing",
        )
        db.add(mf)
        db.commit()
        db.refresh(mf)

        try:
            if kind == "pdf":
                text = extract_pdf_text(str(dest_path))
                if not text:
                    raise RuntimeError("No extractable text found in PDF (might be scanned images).")
                mf.extracted_text = text
                index_dir = Path(settings.upload_dir) / str(user.id) / f"faiss_{mf.id}"
                build_pdf_index(text, str(index_dir), settings)
                mf.faiss_index_path = str(index_dir.resolve())
            elif kind == "video":
                index_dir = Path(settings.upload_dir) / str(user.id) / f"faiss_{mf.id}"
                if not video_has_audio_stream(str(dest_path)):
                    full_text, transcript_json = process_video_visual(str(dest_path), settings)
                else:
                    try:
                        full_text, transcript_json = transcribe_with_openai(str(dest_path), settings)
                    except RuntimeError as exc:
                        if transcribe_suggests_visual_fallback(exc):
                            full_text, transcript_json = process_video_visual(str(dest_path), settings)
                        else:
                            raise
                mf.extracted_text = full_text
                mf.transcript_json = transcript_json
                build_transcript_index(transcript_json, str(index_dir), settings)
                mf.faiss_index_path = str(index_dir.resolve())
            else:
                full_text, transcript_json = transcribe_with_openai(str(dest_path), settings)
                mf.extracted_text = full_text
                mf.transcript_json = transcript_json
                index_dir = Path(settings.upload_dir) / str(user.id) / f"faiss_{mf.id}"
                build_transcript_index(transcript_json, str(index_dir), settings)
                mf.faiss_index_path = str(index_dir.resolve())

            mf.status = "ready"
        except Exception as exc:
            mf.status = "error"
            mf.error_message = str(exc)

        db.add(mf)
        db.commit()
        db.refresh(mf)

        return UploadResponse(id=mf.id, original_name=mf.original_name, kind=mf.kind, status=mf.status)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Upload failed: {exc}",
        ) from exc


@router.get("/upload/file/{file_id}")
def download_file(file_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> FileResponse:
    """
    Download the original uploaded bytes (used by the browser media player).

    Browsers cannot attach `Authorization` headers to `<video src="...">`, so the UI
    typically fetches this endpoint with Axios/fetch (Bearer token) and uses a Blob URL.
    """
    try:
        mf = db.query(MediaFile).filter(MediaFile.id == file_id, MediaFile.owner_id == user.id).first()
        if mf is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not found")
        path = Path(mf.stored_path)
        if not path.exists():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Missing on disk")
        return FileResponse(path, filename=mf.original_name, media_type=mf.mime_type)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Download failed: {exc}",
        ) from exc


@router.delete("/upload/{file_id}")
def delete_upload(
    file_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """
    Remove one upload owned by the caller: DB row, on-disk file, FAISS folder, summary cache entries.

    Chat answer cache for this file_id expires by TTL (short); summaries are cleared immediately.
    """
    settings = get_settings()
    try:
        mf = db.query(MediaFile).filter(MediaFile.id == file_id, MediaFile.owner_id == user.id).first()
        if mf is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not found")

        _remove_upload_files(settings, mf)
        invalidate_summary_cache_for_file(user.id, file_id)

        db.delete(mf)
        db.commit()
        return {"ok": True, "id": file_id}
    except HTTPException:
        raise
    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Delete failed: {exc}",
        ) from exc


@router.get("/upload/list", response_model=list[FileMetaResponse])
def list_uploads(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> list[FileMetaResponse]:
    """Return the caller's uploads so the UI can pick a file for chat."""
    try:
        rows = db.query(MediaFile).filter(MediaFile.owner_id == user.id).order_by(MediaFile.id.desc()).all()
        return [
            FileMetaResponse(
                id=r.id,
                original_name=r.original_name,
                kind=r.kind,
                status=r.status,
                created_at=r.created_at.isoformat(),
                error_message=r.error_message,
            )
            for r in rows
        ]
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not list files: {exc}",
        ) from exc
