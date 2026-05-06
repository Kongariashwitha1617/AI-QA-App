"""
main.py — creates the FastAPI application and starts background wiring.

What: configures CORS, connects routers, ensures DB tables exist on startup.
Why: this is the entrypoint Uvicorn runs (`uvicorn main:app`).
"""
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import get_settings
from database import init_db
from routers import auth, chat, upload

settings = get_settings()
# Ensure upload directory exists before any file writes.
os.makedirs(settings.upload_dir, exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Run startup work once, before accepting traffic."""
    init_db()
    yield


app = FastAPI(title="AI Document & Multimedia Q&A API", version="1.0.0", lifespan=lifespan)

# Allow the Vite dev server (and Docker frontend) to call this API from a browser.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(upload.router)
app.include_router(chat.router)


@app.get("/health")
def health() -> dict:
    """Simple liveness probe for Docker and CI."""
    return {"status": "ok"}
