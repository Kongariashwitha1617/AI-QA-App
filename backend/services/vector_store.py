"""
vector_store.py — FAISS vector index for semantic search over text chunks.

What: builds, saves, loads FAISS indexes with OpenAI embeddings.
Why: retrieves the most relevant passages before asking GPT a question.
"""
from __future__ import annotations

import json
import os
import re
import shutil
from functools import lru_cache
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import Settings

# Smaller than PDF chunks so media jump-to-time aligns closer with spoken phrases.
TRANSCRIPT_CHUNK_CHAR_TARGET = 160


def _query_terms(q: str) -> list[str]:
    """Lowercase alphanumeric tokens (length > 2) for coarse lexical overlap."""
    return [w.lower() for w in re.findall(r"[A-Za-z0-9]+", q) if len(w) > 2]


def _overlap_score(text: str, terms: list[str]) -> int:
    if not terms:
        return 0
    tl = text.lower()
    return sum(1 for t in terms if t in tl)


def _format_ts_clock(seconds: float) -> str:
    """Human clock for CONTEXT labels (matches chat meta style: M:SS or H:MM:SS)."""
    s = max(0, int(seconds))
    m, sec = divmod(s, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}:{m:02d}:{sec:02d}"
    return f"{m}:{sec:02d}"


def _annotate_context_chunk(doc: Document) -> str:
    """
    Prefix transcript chunks with wall-clock spans so the LLM can answer *when* questions.

    PDF chunks keep metadata.start None — returned unchanged.
    """
    md = doc.metadata or {}
    body = doc.page_content
    st = md.get("start")
    en = md.get("end")
    if isinstance(st, (int, float)):
        left = _format_ts_clock(float(st))
        if isinstance(en, (int, float)):
            right = _format_ts_clock(float(en))
            return f"[{left}-{right}] {body}"
        return f"[{left}] {body}"
    return body


def _pick_jump_timestamp(docs: list[Document], query: str) -> float | None:
    """
    Pick a seek time from retrieval hits.

    Prefer chunks whose text overlaps the question keywords; among ties, prefer a later
    `start` so closing lines (attribution, sign-off) map to the end of the file instead of 0:00.
    """
    terms = _query_terms(query)
    scored: list[tuple[int, float]] = []
    for d in docs:
        md = d.metadata or {}
        ts = md.get("start")
        if not isinstance(ts, (int, float)):
            continue
        scored.append((_overlap_score(d.page_content, terms), float(ts)))

    if not scored:
        return None

    best = max(s[0] for s in scored)
    tied = [s[1] for s in scored if s[0] == best]
    if best == 0 or not terms:
        return tied[0]
    return max(tied)


@lru_cache(maxsize=1)
def _openai_embeddings(api_key: str, model_name: str) -> OpenAIEmbeddings:
    """
    Return OpenAI embedding client used for FAISS.

    Cached so we do not rebuild the client object per request.
    """
    return OpenAIEmbeddings(api_key=api_key, model=model_name)


def _build_store(docs: list[Document], settings: Settings) -> FAISS:
    """Build a FAISS store using OpenAI embeddings."""
    emb = _openai_embeddings(settings.openai_api_key, settings.openai_embed_model)
    return FAISS.from_documents(docs, emb)


def build_pdf_index(pdf_text: str, index_dir: str, settings: Settings) -> None:
    """
    Chunk PDF text, embed, and persist a FAISS index to `index_dir`.

    Overwrites any previous index in that folder.
    """
    # Remove old vectors to avoid mixing incompatible indexes.
    if os.path.isdir(index_dir):
        shutil.rmtree(index_dir, ignore_errors=True)
    os.makedirs(index_dir, exist_ok=True)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_text(pdf_text)
    docs = [Document(page_content=c, metadata={"start": None}) for c in chunks]
    store = _build_store(docs, settings)
    store.save_local(index_dir)


def build_transcript_index(transcript_json: str, index_dir: str, settings: Settings) -> None:
    """
    Build a FAISS index over transcript segments with timestamp metadata.

    Each chunk remembers `start` / `end` seconds for UI jump-to-time.
    """
    if os.path.isdir(index_dir):
        shutil.rmtree(index_dir, ignore_errors=True)
    os.makedirs(index_dir, exist_ok=True)

    segments: list[dict[str, Any]] = json.loads(transcript_json)
    docs: list[Document] = []
    buf: list[str] = []
    buf_start: float | None = None
    buf_end: float | None = None

    def flush() -> None:
        nonlocal buf, buf_start, buf_end
        if not buf or buf_start is None:
            buf = []
            buf_start = None
            buf_end = None
            return
        text = " ".join(buf).strip()
        if text:
            end_v = float(buf_end if buf_end is not None else buf_start)
            docs.append(
                Document(
                    page_content=text,
                    metadata={"start": float(buf_start), "end": end_v},
                )
            )
        buf = []
        buf_start = None
        buf_end = None

    for seg in segments:
        t = str(seg.get("text", "")).strip()
        if not t:
            continue
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start))
        if buf_start is None:
            buf_start = start
        buf.append(t)
        buf_end = end
        # Group segments into smaller chunks than PDFs so timestamps stay usable for short clips.
        if sum(len(x) for x in buf) >= TRANSCRIPT_CHUNK_CHAR_TARGET:
            flush()

    flush()

    if not docs:
        raise ValueError("No transcript text available to index.")

    store = _build_store(docs, settings)
    store.save_local(index_dir)


def load_index(index_dir: str, settings: Settings) -> FAISS:
    """Load a FAISS index from disk."""
    emb = _openai_embeddings(settings.openai_api_key, settings.openai_embed_model)
    return FAISS.load_local(index_dir, emb, allow_dangerous_deserialization=True)


def retrieve_context(store: FAISS, query: str, k: int = 4) -> tuple[str, float | None]:
    """
    Return (context_string, best_start_timestamp_or_none).

    For PDFs, timestamp is None. For transcripts, picks a jump time from retrieval hits using
    keyword overlap so attribution lines at the end map near their spoken time (not always 0:00).
    """
    docs = store.similarity_search(query, k=k)
    if not docs:
        return "", None
    parts = [_annotate_context_chunk(d) for d in docs]
    best_ts = _pick_jump_timestamp(docs, query)
    return "\n\n".join(parts), best_ts


def extract_pdf_text(file_path: str) -> str:
    """Read text from a PDF using pypdf (simple, no extra system deps)."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("pypdf is required for PDF text extraction.") from exc

    try:
        reader = PdfReader(file_path)
    except Exception as exc:
        raise RuntimeError(f"Could not open PDF: {exc}") from exc

    texts: list[str] = []
    for page in reader.pages:
        try:
            t = page.extract_text() or ""
        except Exception:
            t = ""
        texts.append(t)
    return "\n".join(texts).strip()
