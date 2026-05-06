"""
test_upload.py — tests for /upload and /upload/list.

What: verifies auth gating and the upload pipeline with external calls mocked.
Why: uploads touch disk + OpenAI-related code paths we must not run in CI.
"""
import json
import os
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from models import MediaFile, User


def test_upload_requires_auth(client: TestClient) -> None:
    """Uploads without JWT should be rejected."""
    files = {"file": ("x.pdf", BytesIO(b"%PDF-1.4"), "application/pdf")}
    r = client.post("/upload", files=files)
    assert r.status_code == 403 or r.status_code == 401


@patch("routers.upload.build_transcript_index")
@patch("routers.upload.video_has_audio_stream", return_value=False)
@patch("routers.upload.process_video_visual")
def test_upload_video_no_audio_uses_visual_pipeline(
    mock_visual,
    _mock_has_audio,
    mock_index,
    client: TestClient,
    user_and_token: tuple[User, str],
    db_session: Session,
) -> None:
    """Silent video should use frame + vision pipeline instead of transcription."""
    _, token = user_and_token
    mock_visual.return_value = (
        "narrative text",
        json.dumps([{"start": 0.0, "end": 2.0, "text": "trees"}]),
    )

    files = {"file": ("clip.mp4", BytesIO(b"fake-mp4-bytes"), "video/mp4")}
    r = client.post("/upload", files=files, headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200, r.text
    assert r.json()["kind"] == "video"
    assert r.json()["status"] == "ready"
    mock_visual.assert_called_once()
    row = db_session.query(MediaFile).order_by(MediaFile.id.desc()).first()
    assert row is not None
    assert "narrative" in (row.extracted_text or "")


@patch("routers.upload.build_transcript_index")
@patch("routers.upload.transcribe_with_openai", side_effect=RuntimeError("returned no speech text"))
@patch("routers.upload.process_video_visual")
@patch("routers.upload.video_has_audio_stream", return_value=True)
def test_upload_video_transcribe_empty_falls_back_to_visual(
    _mock_has_audio,
    mock_visual,
    mock_transcribe,
    mock_index,
    client: TestClient,
    user_and_token: tuple[User, str],
) -> None:
    """If transcription yields no speech but a container audio track exists, use vision."""
    _, token = user_and_token
    mock_visual.return_value = (
        "visual narrative",
        json.dumps([{"start": 0.0, "end": 2.0, "text": "static scene"}]),
    )
    files = {"file": ("v.mp4", BytesIO(b"fake-mp4-bytes"), "video/mp4")}
    r = client.post("/upload", files=files, headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200, r.text
    mock_transcribe.assert_called_once()
    mock_visual.assert_called_once()


@patch("routers.upload.build_transcript_index")
@patch("routers.upload.transcribe_with_openai")
def test_upload_audio_happy_path(
    mock_transcribe,
    mock_index,
    client: TestClient,
    user_and_token: tuple[User, str],
    db_session: Session,
) -> None:
    """Audio uploads should save a DB row and mark status ready when mocks succeed."""
    _, token = user_and_token
    mock_transcribe.return_value = ('hello audio', '[{"start":0,"end":1,"text":"hello audio"}]')

    files = {"file": ("clip.mp3", BytesIO(b"fake-bytes"), "audio/mpeg")}
    r = client.post("/upload", files=files, headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["kind"] == "audio"
    assert body["status"] == "ready"

    row = db_session.query(MediaFile).filter(MediaFile.id == body["id"]).first()
    assert row is not None
    assert row.transcript_json is not None


@patch("routers.upload.build_pdf_index")
@patch("routers.upload.extract_pdf_text")
def test_upload_pdf_happy_path(
    mock_extract,
    mock_index,
    client: TestClient,
    user_and_token: tuple[User, str],
    db_session: Session,
) -> None:
    """PDF uploads should extract text and build a vector index (mocked)."""
    _, token = user_and_token
    mock_extract.return_value = "some pdf text"

    files = {"file": ("doc.pdf", BytesIO(b"%PDF-1.4"), "application/pdf")}
    r = client.post("/upload", files=files, headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "ready"

    row = db_session.query(MediaFile).order_by(MediaFile.id.desc()).first()
    assert row is not None
    assert row.extracted_text == "some pdf text"


def test_download_file(client: TestClient, user_and_token: tuple[User, str], db_session, tmp_path) -> None:
    """Authenticated users can download their own uploads (used for media playback)."""
    user, token = user_and_token
    p = tmp_path / "clip.mp3"
    p.write_bytes(b"FAKEAUDIO")

    mf = MediaFile(
        owner_id=user.id,
        original_name="clip.mp3",
        stored_path=str(p),
        mime_type="audio/mpeg",
        kind="audio",
        status="ready",
        extracted_text="t",
        faiss_index_path=str(tmp_path / "faiss"),
    )
    db_session.add(mf)
    db_session.commit()
    db_session.refresh(mf)

    r = client.get(f"/upload/file/{mf.id}", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200
    assert b"FAKEAUDIO" in r.content


def test_download_file_missing_on_disk(client: TestClient, user_and_token: tuple[User, str], db_session, tmp_path) -> None:
    """If the DB row exists but the file was deleted, return 404."""
    user, token = user_and_token
    missing = tmp_path / "gone.mp3"
    mf = MediaFile(
        owner_id=user.id,
        original_name="gone.mp3",
        stored_path=str(missing),
        mime_type="audio/mpeg",
        kind="audio",
        status="ready",
        extracted_text="t",
        faiss_index_path=str(tmp_path / "faiss"),
    )
    db_session.add(mf)
    db_session.commit()
    db_session.refresh(mf)

    r = client.get(f"/upload/file/{mf.id}", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 404


def test_download_file_not_found(client: TestClient, user_and_token: tuple[User, str]) -> None:
    """Downloading someone else's id should 404."""
    _, token = user_and_token
    r = client.get("/upload/file/999999", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 404


def test_upload_rejects_bad_extension(client: TestClient, user_and_token: tuple[User, str]) -> None:
    """Unknown extensions should be rejected early."""
    _, token = user_and_token
    files = {"file": ("x.exe", BytesIO(b"abc"), "application/octet-stream")}
    r = client.post("/upload", files=files, headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 400


@patch("routers.upload.build_pdf_index")
@patch("routers.upload.extract_pdf_text")
def test_upload_list(
    mock_extract,
    mock_index,
    client: TestClient,
    user_and_token: tuple[User, str],
) -> None:
    """/upload/list should return metadata for the caller's files."""
    _, token = user_and_token
    mock_extract.return_value = "txt"

    files = {"file": ("doc.pdf", BytesIO(b"%PDF-1.4"), "application/pdf")}
    assert (
        client.post("/upload", files=files, headers={"Authorization": f"Bearer {token}"}).status_code == 200
    )

    r = client.get("/upload/list", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200
    assert isinstance(r.json(), list)
    assert len(r.json()) == 1


@patch("routers.upload.invalidate_summary_cache_for_file")
def test_delete_upload_removes_disk_and_db(
    _mock_inv: object,
    client: TestClient,
    user_and_token: tuple[User, str],
    db_session: Session,
) -> None:
    """DELETE /upload/{id} removes DB row and deletes stored file + FAISS folder."""
    user, token = user_and_token
    user_dir = Path(os.environ["UPLOAD_DIR"]) / str(user.id)
    user_dir.mkdir(parents=True, exist_ok=True)
    disk_path = user_dir / "del.mp3"
    disk_path.write_bytes(b"x")
    idx_dir = user_dir / "faiss_del_test"
    idx_dir.mkdir()

    mf = MediaFile(
        owner_id=user.id,
        original_name="del.mp3",
        stored_path=str(disk_path.resolve()),
        mime_type="audio/mpeg",
        kind="audio",
        status="ready",
        extracted_text="hi",
        faiss_index_path=str(idx_dir.resolve()),
        transcript_json="[]",
    )
    db_session.add(mf)
    db_session.commit()
    db_session.refresh(mf)

    r = client.delete(f"/upload/{mf.id}", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200
    assert r.json().get("ok") is True
    assert db_session.query(MediaFile).filter(MediaFile.id == mf.id).first() is None
    assert not disk_path.exists()
    assert not idx_dir.exists()


def test_delete_upload_requires_auth(client: TestClient) -> None:
    """Deleting uploads requires JWT."""
    r = client.delete("/upload/1")
    assert r.status_code == 403 or r.status_code == 401


def test_delete_upload_not_found(client: TestClient, user_and_token: tuple[User, str]) -> None:
    """Deleting another user's id should 404."""
    _, token = user_and_token
    r = client.delete("/upload/999999", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 404
