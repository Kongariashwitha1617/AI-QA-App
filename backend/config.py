"""
config.py — central place for environment variables.

What: reads settings from a .env file and the process environment.
Why: beginners should never paste API keys into code; one file loads secrets safely.
"""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment / .env."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # OpenAI API key used for chat, embeddings, and transcription.
    openai_api_key: str = ""
    # SQLAlchemy URL; PostgreSQL in Docker, SQLite optional for local tests.
    database_url: str = "postgresql://aiapp:aiapp@localhost:5432/aiapp"
    # Used to sign JWT tokens; must be a long random string in production.
    jwt_secret: str = "change-me-in-production-use-long-random"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60
    # Redis connection string for cache + rate limiting.
    redis_url: str = "redis://localhost:6379/0"
    # Where uploaded files and FAISS indexes are stored on disk.
    upload_dir: str = "./storage/uploads"
    # Max upload size in bytes (about 50 MB).
    max_upload_bytes: int = 50 * 1024 * 1024
    # OpenAI chat model for Q&A + summarize.
    openai_chat_model: str = "gpt-4o-mini"
    # OpenAI embedding model used by FAISS.
    openai_embed_model: str = "text-embedding-3-small"
    # OpenAI speech-to-text model for audio/video transcription.
    openai_transcribe_model: str = "whisper-1"
    # Vision model for silent-video frame captions (defaults to chat model if empty).
    openai_vision_model: str = ""
    # Sample one frame every N seconds; cap total frames for latency/cost.
    visual_frame_interval_sec: float = 2.0
    visual_max_frames: int = 28
    visual_caption_batch_size: int = 5


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance so we only parse env once."""
    return Settings()
