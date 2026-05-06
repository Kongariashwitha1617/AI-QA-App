"""
transcribe.py — OpenAI transcription with timestamps.

What: calls OpenAI audio transcription for uploaded audio/video files.
Why: centralizes provider details so upload routes stay simple and testable.
"""
import json
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

from openai import OpenAI

from config import Settings


@lru_cache(maxsize=2)
def _get_client(api_key: str) -> OpenAI:
    """Build and cache OpenAI client objects by api key."""
    return OpenAI(api_key=api_key)


def _audio_path_for_openai(src_path: str) -> tuple[str, Path | None]:
    """
    Return (path to upload, optional temp file to delete after the API call).

    For .mp4, re-encode to 16 kHz mono PCM WAV via ffmpeg. OpenAI often returns
    400 "could not be decoded" for MP4s whose audio codec/container their server
    cannot read, even though the file plays fine locally.
    """
    src = Path(src_path)
    if src.suffix.lower() != ".mp4":
        return str(src.resolve()), None

    fd, tmp_name = tempfile.mkstemp(suffix=".wav", prefix="openai_audio_")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(src),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(tmp),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            "ffmpeg is required to extract audio from MP4 before transcription. "
            "Install ffmpeg or use Docker (image already includes it)."
        ) from exc
    except subprocess.CalledProcessError as exc:
        tmp.unlink(missing_ok=True)
        err = (exc.stderr or exc.stdout or str(exc)).strip()
        raise RuntimeError(
            "Could not extract audio from this video (ffmpeg). "
            "The file may have no audio track, use an unsupported codec, or be corrupt. "
            f"Details: {err[:800]}"
        ) from exc
    return str(tmp), tmp


def transcribe_with_openai(file_path: str, settings: Settings) -> tuple[str, str]:
    """
    Return (full_transcript_text, transcript_json_string).

    transcript_json_string is a JSON list of dicts: {start, end, text}.
    """
    temp_wav: Path | None = None
    try:
        upload_path, temp_wav = _audio_path_for_openai(file_path)

        client = _get_client(settings.openai_api_key)
        with open(upload_path, "rb") as f:
            resp = client.audio.transcriptions.create(
                model=settings.openai_transcribe_model,
                file=f,
                response_format="verbose_json",
                timestamp_granularities=["segment"],
            )

        full_text = str(getattr(resp, "text", "") or "").strip()
        raw_segments = getattr(resp, "segments", None) or []
        if isinstance(raw_segments, dict):
            raw_segments = raw_segments.get("segments", []) or []

        segments: list[dict[str, Any]] = []
        for seg in raw_segments:
            if isinstance(seg, dict):
                start = float(seg.get("start", 0.0))
                end = float(seg.get("end", 0.0))
                text = str(seg.get("text", "")).strip()
            else:
                start = float(getattr(seg, "start", 0.0))
                end = float(getattr(seg, "end", 0.0))
                text = str(getattr(seg, "text", "")).strip()
            if text:
                segments.append({"start": start, "end": end, "text": text})

        if not full_text:
            full_text = "\n".join(seg["text"] for seg in segments).strip()

        if not full_text:
            raise RuntimeError("OpenAI transcription returned no speech text for this file.")
        return full_text, json.dumps(segments)
    except Exception as exc:
        raise RuntimeError(f"OpenAI transcription failed: {exc}") from exc
    finally:
        if temp_wav is not None and temp_wav.exists():
            temp_wav.unlink(missing_ok=True)


def transcribe_with_whisper(file_path: str, settings: Settings) -> tuple[str, str]:
    """
    Backward-compatible alias kept so existing imports/tests do not break.

    The implementation now uses OpenAI transcription.
    """
    return transcribe_with_openai(file_path, settings)
