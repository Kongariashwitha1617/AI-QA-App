"""Tests for ffprobe helpers (mocked subprocess)."""

from unittest.mock import patch

from services.video_probe import probe_duration_seconds, video_has_audio_stream


def test_video_has_audio_missing_file() -> None:
    assert video_has_audio_stream("/nonexistent/nope.mp4") is False


def test_probe_duration_missing_file() -> None:
    assert probe_duration_seconds("/nonexistent/nope.mp4") == 0.0


@patch("services.video_probe.subprocess.run")
def test_video_has_audio_true(mock_run, tmp_path) -> None:
    p = tmp_path / "video.mp4"
    p.write_bytes(b"x")
    mock_run.return_value.stdout = "1\n"
    assert video_has_audio_stream(str(p)) is True


@patch("services.video_probe.subprocess.run")
def test_video_has_audio_false(mock_run, tmp_path) -> None:
    p = tmp_path / "video.mp4"
    p.write_bytes(b"x")
    mock_run.return_value.stdout = ""
    assert video_has_audio_stream(str(p)) is False


@patch("services.video_probe.subprocess.run")
def test_probe_duration(mock_run, tmp_path) -> None:
    p = tmp_path / "x.mp4"
    p.write_bytes(b"x")
    mock_run.return_value.returncode = 0
    mock_run.return_value.stdout = "12.5\n"
    assert probe_duration_seconds(str(p)) == 12.5


@patch("services.video_probe.subprocess.run")
def test_probe_duration_nonzero_exit(mock_run, tmp_path) -> None:
    p = tmp_path / "x.mp4"
    p.write_bytes(b"x")
    mock_run.return_value.returncode = 1
    assert probe_duration_seconds(str(p)) == 0.0


@patch("services.video_probe.subprocess.run", side_effect=FileNotFoundError())
def test_probe_duration_ffprobe_missing(_mock_run, tmp_path) -> None:
    p = tmp_path / "x.mp4"
    p.write_bytes(b"x")
    assert probe_duration_seconds(str(p)) == 0.0


@patch("services.video_probe.subprocess.run", side_effect=OSError("disk"))
def test_video_has_audio_oserror(_mock_run, tmp_path) -> None:
    p = tmp_path / "x.mp4"
    p.write_bytes(b"x")
    assert video_has_audio_stream(str(p)) is False


@patch("services.video_probe.subprocess.run")
def test_probe_duration_bad_float_stdout(mock_run, tmp_path) -> None:
    p = tmp_path / "x.mp4"
    p.write_bytes(b"x")
    mock_run.return_value.returncode = 0
    mock_run.return_value.stdout = "not-a-number\n"
    assert probe_duration_seconds(str(p)) == 0.0


@patch("services.video_probe.subprocess.run")
def test_probe_duration_empty_stdout(mock_run, tmp_path) -> None:
    p = tmp_path / "x.mp4"
    p.write_bytes(b"x")
    mock_run.return_value.returncode = 0
    mock_run.return_value.stdout = "\n"
    assert probe_duration_seconds(str(p)) == 0.0
