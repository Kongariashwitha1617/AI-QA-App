"""
video_probe.py — detect audio streams and duration on video files via ffprobe.

What: cheap checks before transcription or the visual fallback pipeline.
Why: avoids sending silent/no-audio videos through Whisper when visuals carry all signal.
"""
from __future__ import annotations

import subprocess
from pathlib import Path


def video_has_audio_stream(file_path: str) -> bool:
    """
    Return True if ffprobe reports at least one audio stream.

    If ffprobe is missing or the file is unreadable, returns False so callers
    can attempt the visual pipeline instead of failing hard.
    """
    path = Path(file_path)
    if not path.is_file():
        return False
    try:
        r = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a",
                "-show_entries",
                "stream=index",
                "-of",
                "csv=p=0",
                str(path.resolve()),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return False
    return bool((r.stdout or "").strip())


def probe_duration_seconds(file_path: str) -> float:
    """Return container duration in seconds (best-effort; 0.0 if unknown)."""
    path = Path(file_path)
    if not path.is_file():
        return 0.0
    try:
        r = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path.resolve()),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return 0.0
    if r.returncode != 0:
        return 0.0
    raw = (r.stdout or "").strip()
    if not raw:
        return 0.0
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 0.0
