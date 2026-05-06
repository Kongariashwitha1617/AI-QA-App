"""
schemas.py — Pydantic models for request/response bodies.

What: validates JSON from clients so bad input never reaches business logic.
Why: FastAPI uses these to auto-generate OpenAPI docs and return clear 422 errors.
"""
from pydantic import BaseModel, EmailStr, Field


class RegisterRequest(BaseModel):
    """Body for POST /auth/register."""

    email: EmailStr
    password: str = Field(min_length=8, description="Minimum length for basic security.")


class LoginRequest(BaseModel):
    """Body for POST /auth/login."""

    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    """OAuth-style token payload returned after login."""

    access_token: str
    token_type: str = "bearer"


class ChatRequest(BaseModel):
    """Body for streaming chat."""

    file_id: int = Field(..., description="Which uploaded file to ask about.")
    message: str = Field(..., min_length=1, description="User question text.")


class SummarizeRequest(BaseModel):
    """Body for summarize endpoint."""

    file_id: int
    regenerate: bool = False


class UploadResponse(BaseModel):
    """Metadata returned right after an upload is accepted."""

    id: int
    original_name: str
    kind: str
    status: str


class FileMetaResponse(BaseModel):
    """Public metadata for one stored file."""

    id: int
    original_name: str
    kind: str
    status: str
    created_at: str
    error_message: str | None = None
