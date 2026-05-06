"""
auth.py — register and login endpoints.

What: creates users and returns JWT bearer tokens.
Why: bonus requirement — only authenticated users may upload or chat.
"""
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from database import get_db
from deps import get_current_user
from models import User
from schemas import LoginRequest, RegisterRequest, TokenResponse
from security import create_access_token, hash_password, verify_password

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register", response_model=TokenResponse)
def register(body: RegisterRequest, db: Session = Depends(get_db)) -> TokenResponse:
    """Create a new user and immediately return a token (optional convenience)."""
    try:
        existing = db.query(User).filter(User.email == body.email.lower()).first()
        if existing:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Email already registered")

        user = User(email=body.email.lower(), hashed_password=hash_password(body.password))
        db.add(user)
        db.commit()
        db.refresh(user)
        token = create_access_token(user.id)
        return TokenResponse(access_token=token)
    except HTTPException:
        raise
    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Registration failed: {exc}",
        ) from exc


@router.post("/login", response_model=TokenResponse)
def login(body: LoginRequest, db: Session = Depends(get_db)) -> TokenResponse:
    """Verify email/password and return a JWT."""
    try:
        user = db.query(User).filter(User.email == body.email.lower()).first()
        if user is None or not verify_password(body.password, user.hashed_password):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")
        token = create_access_token(user.id)
        return TokenResponse(access_token=token)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Login failed: {exc}",
        ) from exc


@router.get("/me")
def me(user: User = Depends(get_current_user)) -> dict:
    """Debug-friendly endpoint to confirm the token maps to a user."""
    return {"id": user.id, "email": user.email}
