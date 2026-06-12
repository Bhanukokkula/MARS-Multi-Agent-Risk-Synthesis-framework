"""Cache-first storage for ingestion responses.

Every ingestion client checks this before making a network call. Backed by
SQLite so the cache survives across runs without an extra service. Values
are stored as opaque strings (typically `model.model_dump_json()`); callers
own deserialization.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from mars.config.settings import get_env

DEFAULT_CACHE_PATH = Path(get_env("CACHE_DB_PATH", "data/cache.db"))


def make_key(source: str, ticker: str, as_of: str, doc_type: str) -> str:
    return f"{source}:{ticker}:{as_of}:{doc_type}"


class Cache:
    def __init__(self, path: str | Path = DEFAULT_CACHE_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        self._conn.commit()

    def get(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)", (key, value)
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()
