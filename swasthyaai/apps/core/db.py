import os
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from sqlalchemy.pool import NullPool

# -------------------------------------
# Base Model
# -------------------------------------
Base = declarative_base()

# -------------------------------------
# Database URL (SQLite async by default)
# -------------------------------------
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite+aiosqlite:///./swasthyaai.db")

# -------------------------------------
# Async Engine
# -------------------------------------
engine = create_async_engine(
    DATABASE_URL,
    echo=False,               # You can enable for debugging
    future=True,
    poolclass=NullPool        # REQUIRED for SQLite to avoid "database is locked"
)

# -------------------------------------
# Async Session maker
# -------------------------------------
async_session = sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)

# -------------------------------------
# Dependency for FastAPI
# -------------------------------------
async def get_db() -> AsyncSession:
    async with async_session() as session:
        yield session
