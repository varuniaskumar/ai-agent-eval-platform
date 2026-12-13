import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

load_dotenv()

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


class DatabaseUnavailableError(RuntimeError):
    """Raised when the configured database cannot be reached."""


def get_database_url() -> str | None:
    value = os.getenv("DATABASE_URL", "").strip()
    if not value or "YOUR_PASSWORD" in value:
        return None
    if not value.startswith("mysql+asyncmy://"):
        raise DatabaseUnavailableError(
            "DATABASE_URL must use the mysql+asyncmy async driver."
        )
    return value


def get_engine() -> AsyncEngine | None:
    global _engine, _session_factory
    if _engine is not None:
        return _engine

    database_url = get_database_url()
    if database_url is None:
        return None

    _engine = create_async_engine(
        database_url,
        pool_pre_ping=True,
        pool_recycle=1800,
        future=True,
    )
    _session_factory = async_sessionmaker(
        bind=_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    return _engine


@asynccontextmanager
async def get_async_session() -> AsyncIterator[AsyncSession | None]:
    engine = get_engine()
    if engine is None:
        yield None
        return

    if _session_factory is None:
        raise DatabaseUnavailableError("Database session factory is unavailable.")

    async with _session_factory() as session:
        yield session


async def close_database() -> None:
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
    _engine = None
    _session_factory = None
