"""
video_visual.py — silent / no-audio video understanding via sampled frames + vision LLM.

What: extracts frames with ffmpeg, captions batches with OpenAI vision, aggregates a narrative,
      and returns the same (extracted_text, transcript_json) shape as transcription.
Why: keeps upload + FAISS + chat paths unchanged while adding visual Q&A.
"""
from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from openai import OpenAI

from config import Settings
from services.video_probe import probe_duration_seconds


def _vision_model(settings: Settings) -> str:
    name = (getattr(settings, "openai_vision_model", None) or "").strip()
    return name or settings.openai_chat_model


def _get_openai_client(api_key: str) -> OpenAI:
    return OpenAI(api_key=api_key)


def extract_frames_ffmpeg(
    video_path: str,
    out_dir: Path,
    *,
    interval_sec: float,
    max_frames: int,
) -> list[tuple[float, Path]]:
    """
    Sample up to `max_frames` JPEG frames, one every `interval_sec` seconds from t=0.

    Returns (timestamp_sec, image_path) sorted by time.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = out_dir / "frame_%04d.jpg"
    fps = 1.0 / max(interval_sec, 0.5)
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(Path(video_path).resolve()),
            "-vf",
            f"fps={fps}",
            "-frames:v",
            str(max_frames),
            str(pattern),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=600,
    )
    files = sorted(out_dir.glob("frame_*.jpg"))
    out: list[tuple[float, Path]] = []
    for i, fpath in enumerate(files):
        t = float(i) * interval_sec
        out.append((t, fpath))
    return out


def _parse_caption_json(raw: str, n: int) -> list[str]:
    """Parse model JSON {\"captions\": [...]}; pad or trim to length n."""
    text = raw.strip()
    m = re.search(r"\{[\s\S]*\}\s*$", text)
    if m:
        text = m.group(0)
    try:
        data = json.loads(text)
        caps = data.get("captions") if isinstance(data, dict) else None
        if isinstance(caps, list):
            out = [str(x).strip() for x in caps][:n]
            while len(out) < n:
                out.append("Low-detail or unclear frame.")
            return out[:n]
    except json.JSONDecodeError:
        pass
    lines = [ln.strip("- •\t ") for ln in raw.splitlines() if ln.strip()]
    if len(lines) >= n:
        return lines[:n]
    while len(lines) < n:
        lines.append("Low-detail or unclear frame.")
    return lines[:n]


def _caption_batch(
    client: OpenAI,
    model: str,
    batch: list[tuple[float, Path]],
) -> list[str]:
    """Ask vision model for one caption per frame in order."""
    if not batch:
        return []
    header = (
        "You analyze frames from a video that has no usable spoken audio (silent or missing audio). "
        "For each image in order, write one short factual sentence: visible objects, scene, motion or lack of motion. "
        "If the scene is empty or nearly static, say so plainly (e.g. static outdoor scene with trees, no people). "
        f"Respond with JSON only: {{\"captions\": [\"...\", ...]}} with exactly {len(batch)} strings."
    )
    detail_lines = [f"Frame {i + 1} is near t≈{ts:.1f}s." for i, (ts, _) in enumerate(batch)]
    content: list[dict[str, Any]] = [
        {"type": "text", "text": header + "\n" + "\n".join(detail_lines)},
    ]
    for _ts, p in batch:
        b64 = base64.standard_b64encode(p.read_bytes()).decode("ascii")
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"},
            }
        )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": content}],
        max_tokens=min(800, 120 * len(batch)),
        temperature=0.2,
    )
    raw = str(resp.choices[0].message.content or "").strip()
    return _parse_caption_json(raw, len(batch))


def _aggregate_narrative(
    client: OpenAI,
    model: str,
    timed_captions: list[tuple[float, str]],
    duration_sec: float,
) -> str:
    """Merge timed captions into a short structured narrative for summarization + RAG context."""
    if not timed_captions:
        return (
            "No visual content could be analyzed. The file may be corrupt, extremely short, or unsupported. "
            "If the video is valid, try re-uploading or use a format with a decodable video track."
        )
    lines = [f"- At {t:.1f}s: {cap}" for t, cap in timed_captions]
    body = "\n".join(lines)
    prompt = (
        "You are summarizing what happens in a silent or muted video using timed frame descriptions.\n"
        f"Approximate duration: {duration_sec:.1f}s.\n"
        "Write 2–4 short paragraphs covering: overall setting, main objects, sequence of actions or lack of motion, "
        "and anything salient. If the video is mostly static, state that clearly. Do not invent people or events "
        "not supported by the descriptions.\n\n"
        f"FRAME NOTES:\n{body}"
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=900,
        temperature=0.2,
    )
    narrative = str(resp.choices[0].message.content or "").strip()
    if narrative:
        return narrative + "\n\n---\nFrame-level notes:\n" + body
    return body


def build_segments_from_captions(
    timed_captions: list[tuple[float, str]],
    *,
    interval_sec: float,
    duration_sec: float,
) -> list[dict[str, Any]]:
    """Build transcript-shaped segments for FAISS (metadata.start = seek time)."""
    segments: list[dict[str, Any]] = []
    for i, (start, text) in enumerate(timed_captions):
        t = str(text).strip()
        if not t:
            t = "No description."
        end = start + interval_sec
        if i == len(timed_captions) - 1 and duration_sec > start:
            end = max(end, min(duration_sec, start + interval_sec))
        segments.append({"start": float(start), "end": float(end), "text": t})
    return segments


def process_video_visual(file_path: str, settings: Settings) -> tuple[str, str]:
    """
    Full visual pipeline: frames → captions → narrative + transcript JSON segments.

    Returns (extracted_text, transcript_json) compatible with `build_transcript_index`.
    """
    interval = float(getattr(settings, "visual_frame_interval_sec", 2.0) or 2.0)
    max_frames = int(getattr(settings, "visual_max_frames", 28) or 28)
    batch_size = int(getattr(settings, "visual_caption_batch_size", 5) or 5)
    batch_size = max(1, min(batch_size, 8))

    duration_sec = probe_duration_seconds(file_path)
    client = _get_openai_client(settings.openai_api_key)
    model = _vision_model(settings)

    tmp_root = Path(tempfile.mkdtemp(prefix="visual_frames_"))
    try:
        try:
            frames = extract_frames_ffmpeg(
                file_path,
                tmp_root,
                interval_sec=interval,
                max_frames=max_frames,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                "ffmpeg is required for silent-video frame extraction. Install ffmpeg or use Docker."
            ) from exc
        except subprocess.CalledProcessError as exc:
            err = (exc.stderr or exc.stdout or str(exc)).strip()
            raise RuntimeError(f"Could not extract video frames (ffmpeg). Details: {err[:800]}") from exc

        if not frames:
            placeholder = (
                "No frames could be extracted from this video. It may be corrupt, have no decodable video track, "
                "or be in an unsupported container."
            )
            seg = [{"start": 0.0, "end": max(duration_sec, 0.1), "text": placeholder}]
            return placeholder, json.dumps(seg)

        timed_captions: list[tuple[float, str]] = []
        for i in range(0, len(frames), batch_size):
            batch = frames[i : i + batch_size]
            caps = _caption_batch(client, model, batch)
            for j, (ts, _p) in enumerate(batch):
                cap = caps[j] if j < len(caps) else "Low-detail or unclear frame."
                timed_captions.append((ts, cap))

        narrative = _aggregate_narrative(client, model, timed_captions, duration_sec)
        segments = build_segments_from_captions(
            timed_captions,
            interval_sec=interval,
            duration_sec=duration_sec,
        )
        return narrative.strip(), json.dumps(segments)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def transcribe_suggests_visual_fallback(exc: BaseException) -> bool:
    """
    Return True when transcription failed in a way that suggests trying visuals.

    Narrow on purpose: transient OpenAI/API failures should not silently switch pipelines.
    """
    msg = str(exc).lower()
    return (
        "no speech text" in msg
        or "returned no speech" in msg
        or "no audio track" in msg
        or "could not extract audio from this video" in msg
    )
