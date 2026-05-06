"""
security.py — password hashing and JWT creation.

What: bcrypt via passlib for passwords; HS256 JWTs for session tokens.
Why: never store raw passwords; never put JWT secrets in source control.
"""
from datetime import datetime, timedelta, timezone

from jose import JWTError, jwt
from passlib.context import CryptContext

from config import Settings, get_settings

# CryptContext picks bcrypt as the active algorithm.
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def hash_password(plain_password: str) -> str:
    """Hash a password for storage in the database."""
    return pwd_context.hash(plain_password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Return True if the password matches the stored hash."""
    return pwd_context.verify(plain_password, hashed_password)


def create_access_token(subject_user_id: int, settings: Settings | None = None) -> str:
    """Create a signed JWT whose subject is the user's numeric id."""
    cfg = settings or get_settings()
    expire = datetime.now(timezone.utc) + timedelta(minutes=cfg.jwt_expire_minutes)
    payload = {"sub": str(subject_user_id), "exp": expire}
    return jwt.encode(payload, cfg.jwt_secret, algorithm=cfg.jwt_algorithm)


def decode_token(token: str, settings: Settings | None = None) -> str:
    """
    Validate a JWT and return its subject (user id as string).

    Raises JWTError if invalid or expired.
    """
    cfg = settings or get_settings()
    payload = jwt.decode(token, cfg.jwt_secret, algorithms=[cfg.jwt_algorithm])
    sub = payload.get("sub")
    if sub is None:
        raise JWTError("missing subject")
    return str(sub)
