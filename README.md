# AI Document & Multimedia Q&A

This is a full-stack web app where you sign in, upload a PDF or media file, ask questions about it, get streaming answers, summarize the content, and (for audio/video) jump the player to a suggested timestamp.

## Technologies (and why they’re here)

- **FastAPI + Uvicorn**: a modern Python API framework that is easy to test and document.
- **PostgreSQL + SQLAlchemy**: reliable relational storage for users, file metadata, and transcripts.
- **Redis**: caches repeated chat answers and enforces per-user rate limits.
- **LangChain + OpenAI**: retrieval-augmented answers and summaries.
- **OpenAI Embeddings**: vector embeddings for FAISS retrieval.
- **OpenAI Transcription (`whisper-1`)**: transcribes audio/video with timestamps.
- **OpenAI Chat (vision)**: for **MP4 with no audio** (or no speech after transcription), the backend samples video frames with **ffmpeg** (~one frame every 2s, capped), captions them, aggregates a narrative, and indexes segments with **per-frame timestamps** for Q&A, summary, and the **Play** control (same metadata path as speech).
- **FAISS (`faiss-cpu`)**: vector search over PDF chunks, transcript chunks, and visual segment text.
- **React 18 + Vite**: fast frontend tooling (assignment explicitly avoids `create-react-app`).
- **Tailwind CSS v3**: quick, consistent UI styling.
- **Axios**: HTTP calls with interceptors for JWT.
- **react-dropzone**: drag-and-drop uploads with progress.
- **Docker + Docker Compose**: one-command local deployment with Postgres + Redis.
- **GitHub Actions**: CI runs tests and fails if coverage drops below **95%** (application code; see `backend/.coveragerc`).

## Prerequisites

Install these on your machine:

- Docker Desktop (includes Docker Compose)
- (Optional for local dev without Docker) Python 3.10+ and Node.js 18+

## Configure secrets (`.env`)

1. Copy `/.env.example` to `/.env` next to `docker-compose.yml`.
2. Fill in:
   - `OPENAI_API_KEY` (required)
   - `OPENAI_CHAT_MODEL` (optional; default `gpt-4o-mini`)
   - `OPENAI_EMBED_MODEL` (optional; default `text-embedding-3-small`)
   - `OPENAI_TRANSCRIBE_MODEL` (optional; default `whisper-1`)
   - Optional for silent video: `OPENAI_VISION_MODEL` (defaults to `OPENAI_CHAT_MODEL` if unset), and tuning keys `VISUAL_FRAME_INTERVAL_SEC`, `VISUAL_MAX_FRAMES`, `VISUAL_CAPTION_BATCH_SIZE` (see `.env.example`)
   - `JWT_SECRET` (use a long random string)

Never commit real secrets.

## Run everything with Docker Compose (recommended)

From the `ai-qa-app` folder (the same folder as `docker-compose.yml`):

```bash
docker compose up --build
```

Then open:

- Frontend: `http://localhost:5173`
- Backend API docs: `http://localhost:8000/docs`

## Run only the backend (local, without Docker)

Requirements: Python 3.10+, PostgreSQL, Redis (or expect rate limit/cache to “fail open” if Redis is down).

```bash
cd backend
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Set environment variables (PowerShell example):

```powershell
$env:DATABASE_URL="postgresql://aiapp:aiapp@localhost:5432/aiapp"
$env:REDIS_URL="redis://localhost:6379/0"
$env:JWT_SECRET="dev-secret-change-me"
$env:OPENAI_API_KEY="sk-..."
$env:OPENAI_CHAT_MODEL="gpt-4o-mini"
$env:OPENAI_EMBED_MODEL="text-embedding-3-small"
$env:OPENAI_TRANSCRIBE_MODEL="whisper-1"
$env:UPLOAD_DIR="./storage/uploads"
uvicorn main:app --reload --port 8000
```

## Run only the frontend (local, without Docker)

```bash
cd frontend
npm install
$env:VITE_API_URL="http://localhost:8000"
npm run dev
```

Vite prints a local URL (typically `http://localhost:5173`).

## API documentation (all endpoints)

Base URL: `http://localhost:8000` (or your deployed host)

### `GET /health`

- **Purpose**: liveness check for monitoring.
- **Auth**: none
- **Returns**: `{ "status": "ok" }`

### `POST /auth/register`

- **Purpose**: create a user account.
- **Auth**: none
- **JSON body**:
  - `email` (string)
  - `password` (string, min length 8)
- **Returns**:
  - `{ "access_token": "<jwt>", "token_type": "bearer" }`

### `POST /auth/login`

- **Purpose**: log in and get a JWT.
- **Auth**: none
- **JSON body**:
  - `email` (string)
  - `password` (string)
- **Returns**:
  - `{ "access_token": "<jwt>", "token_type": "bearer" }`

### `GET /auth/me`

- **Purpose**: verify the token resolves to a user.
- **Auth**: Bearer JWT
- **Returns**:
  - `{ "id": <int>, "email": "<string>" }`

### `POST /upload`

- **Purpose**: upload `pdf`, `mp3`, `wav`, or `mp4`.
- **Auth**: Bearer JWT
- **Body**: `multipart/form-data` with field name `file`
- **Returns**:
  - `{ "id": <int>, "original_name": "<string>", "kind": "pdf|audio|video", "status": "ready|processing|error" }`

### `GET /upload/list`

- **Purpose**: list your uploads (newest first).
- **Auth**: Bearer JWT
- **Returns**: array of:
  - `{ "id", "original_name", "kind", "status", "created_at" }`

### `GET /upload/file/{file_id}`

- **Purpose**: download the original uploaded bytes (used by the media player via authenticated `fetch` + Blob URLs).
- **Auth**: Bearer JWT
- **Returns**: file bytes (`FileResponse`)

### `POST /chat/stream`

- **Purpose**: ask a question about a **ready** uploaded file; streams tokens as **SSE**.
- **Auth**: Bearer JWT
- **JSON body**:
  - `file_id` (int)
  - `message` (string)
- **Returns**: `text/event-stream` with events:
  - `event: meta` → `data: {"timestamp":"m:ss" | null}`
  - `event: token` → `data: {"t":"partial text"}`
  - `event: error` → `data: {"error":"..."}` (if something went wrong)
  - `event: done` → end

**Rate limit**: this endpoint counts toward **20 requests/minute/user** (Redis).

### `POST /summarize`

- **Purpose**: summarize extracted PDF text or a media transcript.
- **Auth**: Bearer JWT
- **JSON body**:
  - `file_id` (int)
- **Returns**:
  - `{ "summary": "<string>" }`

**Rate limit**: counts toward **20 requests/minute/user** (Redis).

## Tests and coverage (backend)

From `backend/`:

```bash
pytest --cov=. --cov-config=.coveragerc --cov-report=term-missing
```

Coverage is enforced at **>= 95%** for application modules (tests are excluded via `backend/.coveragerc`).

## Walkthrough video (assignment deliverable)

Record a walkthrough explaining functionality and code, then paste your link here:

- **Video link**: `https://www.youtube.com/REPLACE_ME` (or Google Drive)

## Repository layout note (important for CI)

The included GitHub Actions workflow assumes the **git repository root is the `ai-qa-app/` folder** (the folder that contains `backend/`, `frontend/`, and `docker-compose.yml`). If you instead commit a parent folder, update `working-directory` in `.github/workflows/ci.yml`.
