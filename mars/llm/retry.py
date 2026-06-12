"""Exponential backoff + jitter for transient (429/5xx) LLM API errors."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
MAX_RETRIES = 5
BASE_DELAY_SECONDS = 1.0
MAX_DELAY_SECONDS = 30.0


def _status_code(exc: BaseException) -> int | None:
    """Best-effort extraction of an HTTP status code from a provider exception."""
    for attr in ("code", "status_code", "status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    return None


async def with_retry(
    call: Callable[[], Awaitable[T]],
    *,
    max_retries: int = MAX_RETRIES,
    base_delay: float = BASE_DELAY_SECONDS,
    max_delay: float = MAX_DELAY_SECONDS,
) -> T:
    """Run `call`, retrying on 429/5xx with exponential backoff + jitter.

    Non-retryable errors (and the final attempt) are re-raised immediately.
    """
    for attempt in range(max_retries + 1):
        try:
            return await call()
        except Exception as exc:
            status = _status_code(exc)
            if status not in RETRYABLE_STATUS_CODES or attempt == max_retries:
                raise
            delay = min(base_delay * (2**attempt), max_delay)
            delay += random.uniform(0, delay * 0.5)
            await asyncio.sleep(delay)

    raise AssertionError("unreachable")
