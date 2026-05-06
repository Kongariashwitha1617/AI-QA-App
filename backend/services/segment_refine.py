"""
segment_refine.py — map a user question to the tightest transcript segment (start/end).

What: scores ASR segments with the same keyword overlap heuristic as retrieval.
Why: merged FAISS chunks can span many seconds; segment bounds match where speech occurs.
"""
from __future__ import annotations

import json
from typing import Any

from services.vector_store import _overlap_score, _query_terms


def match_best_segment(query: str, transcript_json: str | None) -> tuple[float, float, str] | None:
    """
    Return (start_sec, end_sec, text) for the segment that best matches the question.

    If no keyword overlap with any segment, returns None (caller keeps RAG jump time).
    On score ties, prefers the later segment (helps closing attributions on short clips).
    """
    if not transcript_json or not query.strip():
        return None
    try:
        segments: list[dict[str, Any]] = json.loads(transcript_json)
    except json.JSONDecodeError:
        return None

    terms = _query_terms(query)
    if not terms:
        return None

    best_score = -1
    best: tuple[float, float, str] | None = None

    for seg in segments:
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        score = _overlap_score(text, terms)
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start))

        if score > best_score:
            best_score = score
            best = (start, end, text)
        elif score == best_score and score > 0 and best is not None:
            if start > best[0]:
                best = (start, end, text)

    if best is None or best_score <= 0:
        return None
    return best
