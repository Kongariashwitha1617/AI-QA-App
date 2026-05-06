"""
database.py — connects SQLAlchemy to PostgreSQL (or SQLite in tests).

What: creates the engine, session factory, and FastAPI dependency `get_db`.
Why: routes get a database session per request without managing connections manually.
"""
from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from config import get_settings


class Base(DeclarativeBase):
    """Base class for all ORM models (tables)."""


settings = get_settings()
# pool_pre_ping avoids using stale connections after idle timeouts.
engine = create_engine(settings.database_url, pool_pre_ping=True)
# SessionLocal is a factory that creates new Session objects.
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Generator:
    """
    Yield a database session and always close it after the request ends.

    `yield` turns this into a generator FastAPI can use as a dependency.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create all tables if they do not exist yet."""
    # Imported here to avoid circular imports: models register tables on Base.metadata.
    import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
