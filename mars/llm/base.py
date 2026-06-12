"""LLM provider abstraction.

Agents call this Protocol exclusively - never a vendor SDK directly. The
active implementation is selected by `mars.llm.factory.get_provider()` based
on the `LLM_PROVIDER` env var, so swapping models touches nothing else.
"""

from __future__ import annotations

from enum import Enum
from typing import Protocol, TypeVar

from pydantic import BaseModel

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class Tier(str, Enum):
    """Model size/cost tier. LIGHT for cheap, fast tasks; HEAVY for harder reasoning."""

    LIGHT = "light"
    HEAVY = "heavy"


class LLMProvider(Protocol):
    async def structured_call(
        self,
        system: str,
        user: str,
        schema: type[SchemaT],
        tier: Tier,
    ) -> SchemaT:
        """Call the model and return a validated instance of `schema`."""
        ...
