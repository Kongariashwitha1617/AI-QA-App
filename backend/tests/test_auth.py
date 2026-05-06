"""
test_auth.py — tests for /auth/register, /auth/login, and /auth/me.

What: verifies password hashing boundaries and JWT-protected profile reads.
Why: authentication is required for uploads/chat in the assignment.
"""
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from models import User


def test_register_and_login(client: TestClient) -> None:
    """A new user can register and then log in with the same password."""
    r = client.post("/auth/register", json={"email": "a@example.com", "password": "password123"})
    assert r.status_code == 200
    assert "access_token" in r.json()

    r2 = client.post("/auth/login", json={"email": "a@example.com", "password": "password123"})
    assert r2.status_code == 200
    assert r2.json()["token_type"] == "bearer"


def test_login_invalid_password(client: TestClient, db_session: Session) -> None:
    """Wrong password must not issue a token."""
    from security import hash_password

    db_session.add(User(email="b@example.com", hashed_password=hash_password("rightpass")))
    db_session.commit()

    r = client.post("/auth/login", json={"email": "b@example.com", "password": "wrongpass"})
    assert r.status_code == 401


def test_register_duplicate_email(client: TestClient) -> None:
    """Duplicate registration should be rejected."""
    body = {"email": "dup@example.com", "password": "password123"}
    assert client.post("/auth/register", json=body).status_code == 200
    assert client.post("/auth/register", json=body).status_code == 400


def test_me_requires_auth(client: TestClient) -> None:
    """/auth/me without Authorization header should fail."""
    r = client.get("/auth/me")
    assert r.status_code == 401


def test_me_with_token(client: TestClient, user_and_token: tuple[User, str]) -> None:
    """A valid token should resolve to the user's email."""
    _, token = user_and_token
    r = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200
    assert r.json()["email"] == "test@example.com"
