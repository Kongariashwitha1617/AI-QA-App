"""
chat.py — streaming Q&A, summaries, and timestamp hints for media.

What: retrieves context via FAISS, streams GPT output, caches identical questions.
Why: core assignment features (chat + summarize + play-from-time metadata).
"""
from __future__ import annotations

import json
import math
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from config import get_settings
from database import get_db
from deps import get_current_user
from models import MediaFile, User
from schemas import ChatRequest, SummarizeRequest
from services.cache import (
    get_cached_answer,
    get_cached_summary,
    set_cached_answer,
    set_cached_summary,
)
from services.llm import stream_answer, summarize_text
from services.rate_limit import check_rate_limit
from services.segment_refine import match_best_segment
from services.vector_store import load_index, retrieve_context

router = APIRouter(tags=["chat"])


def _format_timestamp(seconds: float | None) -> str | None:
    """Turn seconds into a human clock like 2:34 (or H:MM:SS if needed)."""
    if seconds is None or (isinstance(seconds, float) and math.isnan(seconds)):
        return None
    s = max(0, int(seconds))
    m, sec = divmod(s, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}:{m:02d}:{sec:02d}"
    return f"{m}:{sec:02d}"


def _get_ready_file(db: Session, user_id: int, file_id: int) -> MediaFile:
    """Fetch a file row owned by the user and ensure it is ready for questions."""
    mf = db.query(MediaFile).filter(MediaFile.id == file_id, MediaFile.owner_id == user_id).first()
    if mf is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not found")
    if mf.status != "ready":
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="File is not ready yet")
    if not mf.faiss_index_path:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Search index missing")
    return mf


def _sse_meta_payload(timestamp_label: str | None) -> str:
    """Build a small JSON payload for the first SSE event."""
    data: dict[str, Any] = {"timestamp": timestamp_label}
    return json.dumps(data, ensure_ascii=False)


@router.post("/chat/stream")
def chat_stream(
    body: ChatRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> StreamingResponse:
    """Stream an answer as Server-Sent Events: meta first, then token events."""
    settings = get_settings()
    try:
        check_rate_limit(user.id)
        mf = _get_ready_file(db, user.id, body.file_id)

        cached_answer, cached_ts = get_cached_answer(user.id, body.file_id, body.message)
        if cached_answer:

            def cached_events() -> Any:
                yield f"event: meta\ndata: {_sse_meta_payload(cached_ts)}\n\n".encode("utf-8")
                yield f"event: token\ndata: {json.dumps({'t': cached_answer}, ensure_ascii=False)}\n\n".encode(
                    "utf-8"
                )
                yield b"event: done\ndata: {}\n\n"

            return StreamingResponse(cached_events(), media_type="text/event-stream")

        store = load_index(mf.faiss_index_path, settings)
        context, ts_seconds = retrieve_context(store, body.message, k=6)

        if mf.kind in {"audio", "video"} and mf.transcript_json:
            seg_hit = match_best_segment(body.message, mf.transcript_json)
            if seg_hit:
                seg_start, seg_end, seg_text = seg_hit
                ts_seconds = seg_start
                left = _format_timestamp(seg_start)
                right = _format_timestamp(seg_end)
                context = (
                    "CLOSEST_MATCHING_PASSAGE (prefer this narrow time range when answering when/how long "
                    "questions; cite these clock times):\n"
                    f"[{left}-{right}] {seg_text}\n\n---\n\n"
                    + context
                )

        ts_label = _format_timestamp(ts_seconds) if mf.kind in {"audio", "video"} else None

        collected: list[str] = []

        def events() -> Any:
            yield f"event: meta\ndata: {_sse_meta_payload(ts_label)}\n\n".encode("utf-8")
            try:
                for piece in stream_answer(settings, context=context, question=body.message):
                    collected.append(piece)
                    yield f"event: token\ndata: {json.dumps({'t': piece}, ensure_ascii=False)}\n\n".encode("utf-8")
                set_cached_answer(user.id, body.file_id, body.message, "".join(collected), ts_label)
            except Exception as exc:
                err = json.dumps({"error": str(exc)}, ensure_ascii=False)
                yield f"event: error\ndata: {err}\n\n".encode("utf-8")
            yield b"event: done\ndata: {}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Chat failed: {exc}",
        ) from exc


@router.post("/summarize")
def summarize(
    body: SummarizeRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Summarize either PDF text or a media transcript using GPT."""
    settings = get_settings()
    try:
        check_rate_limit(user.id)
        mf = _get_ready_file(db, user.id, body.file_id)
        text = (mf.extracted_text or "").strip()
        if not text:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No text available to summarize")
        if not body.regenerate:
            cached = get_cached_summary(user.id, body.file_id, text)
            if cached:
                return {"summary": cached, "cached": True}
        summary = summarize_text(settings, text)
        set_cached_summary(user.id, body.file_id, text, summary)
        return {"summary": summary, "cached": False}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Summarize failed: {exc}",
        ) from exc
