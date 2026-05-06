# Test report — silent video + summary cache

**Date:** 2026-05-06  
**Command:** `cd backend && python -m pytest --cov=. --cov-config=.coveragerc -q`  
**Outcome:** **112** tests passed; total line coverage **~96.6%** (`backend/.coveragerc`, `fail_under = 95`).

## Automated suite (backend)

| Area | Notes |
|------|--------|
| **Coverage gate** | Total **~96%** line coverage on application code (excluding `tests/` per `.coveragerc`). |
| **PDF upload path** | Covered via mocked PDF extraction + `build_pdf_index` (`test_upload.py`). |
| **Audio upload path** | Covered via mocked transcription + transcript index (`test_upload.py`). |
| **Video + speech path** | Covered via mocked `transcribe_with_openai` when ffprobe reports audio (`test_upload.py` transcribe fallback test). |
| **Video, no / useless audio** | Covered via mocked `video_has_audio_stream` + `process_video_visual` (`test_upload.py`). |
| **Summarize + cache** | Redis-backed summary cache hit/miss + `regenerate` bypass (`test_chat.py`, `test_services.py`). |
| **Silent-video internals** | Frame probe helpers, caption parsing, segment building, ffmpeg error paths (`test_video_probe.py`, `test_video_visual.py`). |

## Feature checklist (manual / exploratory)

Use these when validating in Docker or local stack with a real `OPENAI_API_KEY`:

| Feature | How to verify |
|---------|----------------|
| **PDF Q&A + summary** | Upload PDF → Summarize → Chat; answers grounded in text. |
| **Audio timestamps + Play** | Upload audio → ask about content → confirm meta timestamp → Play seeks. |
| **Video with speech** | Upload MP4 with clear speech → transcription → Q&A → Play. |
| **Silent video / no audio** | Upload MP4 with **no audio track** (or blank audio) → processing completes → summary describes visuals → ask “what objects appear?” → Play seeks near listed frame times (~± interval). |
| **Summary cache** | Summarize twice without changing the file → second response fast, `cached: true` in API / UI hint; **Regenerate** forces a new summary. |

## Logs / artifacts

- CI or local run: terminal shows `pytest` progress and a coverage table; failure below **95%** fails the job.
