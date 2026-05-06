"""Tests for silent-video helpers (no live ffmpeg/OpenAI calls)."""

import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from config import Settings

from services.video_visual import (
    _aggregate_narrative,
    _caption_batch,
    _parse_caption_json,
    _vision_model,
    build_segments_from_captions,
    extract_frames_ffmpeg,
    process_video_visual,
    transcribe_suggests_visual_fallback,
)


def test_parse_caption_json_array() -> None:
    raw = '{"captions": ["a", "b"]}'
    assert _parse_caption_json(raw, 2) == ["a", "b"]


def test_parse_caption_json_pads() -> None:
    raw = '{"captions": ["only"]}'
    out = _parse_caption_json(raw, 2)
    assert len(out) == 2
    assert out[0] == "only"


def test_parse_caption_json_invalid_json_uses_lines() -> None:
    raw = "First line here\nSecond line there\n"
    out = _parse_caption_json(raw, 2)
    assert len(out) == 2
    assert "First" in out[0]


def test_parse_caption_json_few_lines_pads() -> None:
    """Short line-only responses should pad to the expected frame count."""
    out = _parse_caption_json("only one", 3)
    assert len(out) == 3
    assert "Low-detail" in out[2]


def test_build_segments_from_captions() -> None:
    timed = [(0.0, "A"), (2.0, "B")]
    segs = build_segments_from_captions(timed, interval_sec=2.0, duration_sec=5.0)
    assert len(segs) == 2
    assert segs[0]["start"] == 0.0
    assert segs[0]["text"] == "A"


def test_transcribe_suggests_visual_fallback_positive() -> None:
    assert transcribe_suggests_visual_fallback(RuntimeError("OpenAI transcription returned no speech text"))


def test_transcribe_suggests_visual_fallback_negative() -> None:
    assert not transcribe_suggests_visual_fallback(RuntimeError("rate limit exceeded"))


def test_vision_model_prefers_dedicated_setting() -> None:
    s = Settings(openai_api_key="x", openai_chat_model="gpt-4o-mini", openai_vision_model="gpt-4o")
    assert _vision_model(s) == "gpt-4o"


@patch("services.video_visual.subprocess.run")
def test_extract_frames_ffmpeg_populates_paths(mock_run: MagicMock, tmp_path: Path) -> None:
    out = tmp_path / "frames"
    out.mkdir()

    def _after_ffmpeg(*_a: object, **_k: object) -> subprocess.CompletedProcess[str]:
        (out / "frame_0001.jpg").write_bytes(b"\xff\xd8\xff")
        (out / "frame_0002.jpg").write_bytes(b"\xff\xd8\xff")
        return subprocess.CompletedProcess(["ffmpeg"], 0, "", "")

    mock_run.side_effect = _after_ffmpeg
    pairs = extract_frames_ffmpeg(str(tmp_path / "in.mp4"), out, interval_sec=2.0, max_frames=30)
    assert len(pairs) == 2
    assert pairs[0][0] == 0.0
    assert pairs[1][0] == 2.0


@patch("services.video_visual.shutil.rmtree")
@patch("services.video_visual.tempfile.mkdtemp")
@patch("services.video_visual._aggregate_narrative")
@patch("services.video_visual._caption_batch")
@patch("services.video_visual.extract_frames_ffmpeg")
@patch("services.video_visual.probe_duration_seconds", return_value=10.0)
def test_process_video_visual_happy_path(
    _probe: MagicMock,
    mock_frames: MagicMock,
    mock_cap: MagicMock,
    mock_agg: MagicMock,
    mock_mk: MagicMock,
    _rm: MagicMock,
    tmp_path: Path,
) -> None:
    vf = tmp_path / "vf"
    vf.mkdir()
    mock_mk.return_value = str(vf)
    img = vf / "a.jpg"
    img.write_bytes(b"x")
    mock_frames.return_value = [(0.0, img), (2.0, img)]
    mock_cap.return_value = ["one", "two"]
    mock_agg.return_value = "FULL NARRATIVE"
    settings = Settings(openai_api_key="sk-test")
    text, tjson = process_video_visual(str(tmp_path / "v.mp4"), settings)
    assert "FULL NARRATIVE" in text
    data = json.loads(tjson)
    assert len(data) == 2
    mock_cap.assert_called()


@patch("services.video_visual.shutil.rmtree")
@patch("services.video_visual.tempfile.mkdtemp")
@patch("services.video_visual.extract_frames_ffmpeg")
@patch("services.video_visual.probe_duration_seconds", return_value=1.0)
def test_process_video_visual_no_frames_placeholder(
    _probe: MagicMock,
    mock_frames: MagicMock,
    mock_mk: MagicMock,
    _rm: MagicMock,
    tmp_path: Path,
) -> None:
    vf = tmp_path / "vf"
    vf.mkdir()
    mock_mk.return_value = str(vf)
    mock_frames.return_value = []
    settings = Settings(openai_api_key="sk-test")
    text, tjson = process_video_visual(str(tmp_path / "v.mp4"), settings)
    assert "No frames" in text
    assert json.loads(tjson)[0]["start"] == 0.0


@patch("services.video_visual.shutil.rmtree")
@patch("services.video_visual.tempfile.mkdtemp")
@patch("services.video_visual.extract_frames_ffmpeg", side_effect=FileNotFoundError())
@patch("services.video_visual.probe_duration_seconds", return_value=1.0)
def test_process_video_visual_ffmpeg_binary_missing(
    _probe: MagicMock,
    mock_frames: MagicMock,
    mock_mk: MagicMock,
    _rm: MagicMock,
    tmp_path: Path,
) -> None:
    vf = tmp_path / "vf"
    vf.mkdir()
    mock_mk.return_value = str(vf)
    settings = Settings(openai_api_key="sk-test")
    with pytest.raises(RuntimeError, match="ffmpeg is required"):
        process_video_visual(str(tmp_path / "v.mp4"), settings)


@patch("services.video_visual.shutil.rmtree")
@patch("services.video_visual.tempfile.mkdtemp")
@patch("services.video_visual.extract_frames_ffmpeg", side_effect=subprocess.CalledProcessError(1, "ffmpeg"))
@patch("services.video_visual.probe_duration_seconds", return_value=0.0)
def test_process_video_visual_ffmpeg_error(
    _probe: MagicMock,
    mock_frames: MagicMock,
    mock_mk: MagicMock,
    _rm: MagicMock,
    tmp_path: Path,
) -> None:
    vf = tmp_path / "vf"
    vf.mkdir()
    mock_mk.return_value = str(vf)
    settings = Settings(openai_api_key="sk-test")
    with pytest.raises(RuntimeError, match="Could not extract video frames"):
        process_video_visual(str(tmp_path / "v.mp4"), settings)


def test_aggregate_narrative_calls_chat() -> None:
    client = MagicMock()
    client.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content="story"))]
    )
    out = _aggregate_narrative(client, "gpt-4o-mini", [(0.0, "sun"), (2.0, "trees")], 5.0)
    assert "story" in out


def test_caption_batch_empty() -> None:
    assert _caption_batch(MagicMock(), "gpt-4o-mini", []) == []


def test_aggregate_narrative_empty_inputs() -> None:
    out = _aggregate_narrative(MagicMock(), "gpt-4o-mini", [], 0.0)
    assert "No visual content" in out


def test_aggregate_narrative_empty_model_reply() -> None:
    client = MagicMock()
    client.chat.completions.create.return_value = MagicMock(choices=[MagicMock(message=MagicMock(content=""))])
    out = _aggregate_narrative(client, "gpt-4o-mini", [(0.0, "sun")], 2.0)
    assert "sun" in out


def test_build_segments_blank_caption() -> None:
    segs = build_segments_from_captions([(0.0, "   ")], interval_sec=2.0, duration_sec=4.0)
    assert segs[0]["text"] == "No description."


def test_caption_batch_json(tmp_path: Path) -> None:
    client = MagicMock()
    client.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content='{"captions": ["a"]}'))]
    )
    p = tmp_path / "f.jpg"
    p.write_bytes(b"x")
    caps = _caption_batch(client, "gpt-4o-mini", [(0.0, p)])
    assert caps == ["a"]
