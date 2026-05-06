"""
llm.py — LangChain + OpenAI for streaming answers and summaries.

What: wraps ChatOpenAI for token streaming and one-shot summarization.
Why: keeps provider details out of routers so we can mock this module in tests.
"""
import re
import time
from collections.abc import Iterator

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config import Settings


SYSTEM_QA = (
    "You are a careful assistant. Answer ONLY using the provided CONTEXT. "
    "If the context does not contain the answer, say you do not know. "
    "When CONTEXT lines begin with a time range like [0:05-0:12], treat that as the "
    "approximate clock position of that passage for audio/video; use those times when "
    "the user asks when something occurs. "
    "If CLOSEST_MATCHING_PASSAGE appears, prefer its narrow range for timing questions."
)

# Fallbacks when a configured OpenAI model id is unavailable for the account.
_OPENAI_CHAT_FALLBACKS = (
    "gpt-4o-mini",
    "gpt-4.1-mini",
    "gpt-4o",
)


def _model_not_found(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "404" in msg or "not found" in msg or "does not exist" in msg


def _rate_limit_hit(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return (
        "429" in msg
        or "resource exhausted" in msg
        or ("quota" in msg and "exceed" in msg)
        or "too many requests" in msg
    )


def _retry_after_seconds(exc: BaseException) -> float:
    """Best-effort parse of provider retry hints (falls back to a short pause)."""
    text = str(exc)
    m = re.search(r"retry in about\s+(\d+(?:\.\d+)?)\s*seconds?", text, re.I)
    if m:
        return min(float(m.group(1)), 120.0)
    m = re.search(r"retry in\s+(\d+(?:\.\d+)?)\s*seconds?", text, re.I)
    if m:
        return min(float(m.group(1)), 120.0)
    return 25.0


_MAX_RATE_LIMIT_RETRIES = 2


def _chat_model_candidates(primary: str) -> tuple[str, ...]:
    """Prefer the user's setting, then try known-good ids once each."""
    seen: set[str] = set()
    out: list[str] = []
    for name in (primary.strip(),) + _OPENAI_CHAT_FALLBACKS:
        if not name or name in seen:
            continue
        seen.add(name)
        out.append(name)
    return tuple(out)


def stream_answer(settings: Settings, context: str, question: str) -> Iterator[str]:
    """Yield streamed answer tokens as plain text chunks."""
    messages = [
        SystemMessage(content=SYSTEM_QA),
        HumanMessage(content=f"CONTEXT:\n{context}\n\nQUESTION:\n{question}"),
    ]
    last_exc: BaseException | None = None
    for model_name in _chat_model_candidates(settings.openai_chat_model):
        rate_attempt = 0
        while True:
            try:
                llm = ChatOpenAI(
                    model=model_name,
                    api_key=settings.openai_api_key,
                    streaming=True,
                    temperature=0.2,
                )
                for chunk in llm.stream(messages):
                    # `content` may be empty on some provider metadata chunks.
                    piece = getattr(chunk, "content", "") or ""
                    if piece:
                        yield piece
                return
            except Exception as exc:
                last_exc = exc
                if _model_not_found(exc):
                    break
                if _rate_limit_hit(exc) and rate_attempt < _MAX_RATE_LIMIT_RETRIES:
                    time.sleep(_retry_after_seconds(exc))
                    rate_attempt += 1
                    continue
                raise RuntimeError(f"LLM streaming failed: {exc}") from exc
    raise RuntimeError(f"LLM streaming failed: {last_exc}") from last_exc


def summarize_text(settings: Settings, text: str) -> str:
    """Return a bullet-point summary string (non-streaming)."""
    prompt = (
        "Summarize the following content as clear bullet points.\n"
        "- Use '-' bullets\n"
        "- Be concise\n"
        "- Do not invent facts\n\n"
        f"CONTENT:\n{text[:24000]}"
    )
    last_exc: BaseException | None = None
    for model_name in _chat_model_candidates(settings.openai_chat_model):
        rate_attempt = 0
        while True:
            try:
                llm = ChatOpenAI(
                    model=model_name,
                    api_key=settings.openai_api_key,
                    streaming=False,
                    temperature=0.2,
                )
                resp = llm.invoke([HumanMessage(content=prompt)])
                return str(getattr(resp, "content", "") or "").strip()
            except Exception as exc:
                last_exc = exc
                if _model_not_found(exc):
                    break
                if _rate_limit_hit(exc) and rate_attempt < _MAX_RATE_LIMIT_RETRIES:
                    time.sleep(_retry_after_seconds(exc))
                    rate_attempt += 1
                    continue
                raise RuntimeError(f"Summarization failed: {exc}") from exc
    raise RuntimeError(f"Summarization failed: {last_exc}") from last_exc
