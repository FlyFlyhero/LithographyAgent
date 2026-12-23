"""PostgreSQL + pgvector access: SQLAlchemy engine and RAG vector stores."""
from __future__ import annotations

import threading

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from .log import get_logger
from .settings import get_settings

logger = get_logger("db")


def _sqlalchemy_url(url: str) -> str:
    # Use the psycopg 3 driver; a bare "postgresql://" would require psycopg2.
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://"):]
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://"):]
    return url


class Database:
    """Lazily connects on first use; safe to import without a running database."""

    def __init__(self) -> None:
        self._engine: Engine | None = None
        self._stores: dict = {}
        self._ready = False
        self._lock = threading.Lock()

    @property
    def engine(self) -> Engine:
        if self._engine is None:
            with self._lock:
                if self._engine is None:
                    url = _sqlalchemy_url(get_settings().database_url)
                    self._engine = create_engine(url, pool_pre_ping=True)
        return self._engine

    def ensure_ready(self) -> None:
        """Create the pgvector extension and the experiment history table (idempotent)."""
        if self._ready:
            return
        from .search.memory.models import Base

        with self.engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        Base.metadata.create_all(bind=self.engine)
        self._ready = True
        logger.info("数据库就绪")

    def vector_store(self, collection: str | None = None):
        """Return the PGVector store for a collection (namespace suffix applied)."""
        from langchain_postgres import PGVector

        from .llm import get_embedding_model

        name = get_settings().memory.collection_name(collection)
        if name not in self._stores:
            with self._lock:
                if name not in self._stores:
                    self._stores[name] = PGVector(
                        embeddings=get_embedding_model(),
                        collection_name=name,
                        connection=self.engine,
                        use_jsonb=True,
                    )
        return self._stores[name]

    def ping(self) -> None:
        with self.engine.connect() as conn:
            conn.execute(text("SELECT 1"))

    def close(self) -> None:
        if self._engine is not None:
            self._engine.dispose()
            self._engine = None
        self._stores.clear()
        self._ready = False


db = Database()
