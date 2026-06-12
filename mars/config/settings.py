"""Environment loading for MARS.

Loads `.env` once at import time. Read individual values via `get_env` so
secrets are never hardcoded and values always reflect the current process
environment (and remain monkeypatch-able in tests).
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()


def get_env(key: str, default: str | None = None) -> str | None:
    return os.environ.get(key, default)
