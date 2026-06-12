"""Shared base class for specialist agents.

Each agent fetches its own domain-specific evidence, then asks the LLM
provider to fill an `AgentSignalDraft`. If `fetch` finds nothing usable, the
agent returns `None` without ever sending an empty context to the model -
this is the entry point for graceful degradation (M5).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any

import httpx

from mars.ingestion.cache import Cache
from mars.llm.base import LLMProvider, Tier
from mars.schemas.core import AgentSignal, AgentSignalDraft, EvidenceType


class BaseAgent(ABC):
    agent_id: str
    tier: Tier

    def __init__(self, provider: LLMProvider, cache: Cache | None = None) -> None:
        self.provider = provider
        self.cache = cache or Cache()

    @abstractmethod
    async def fetch(self, ticker: str, as_of: str | None = None) -> Any:
        """Fetch this agent's domain-specific evidence for `ticker`.

        If `as_of` (an ISO date) is given, only evidence available on or
        before that date is used - enforcing as-of discipline for backtests.
        Returns a falsy value (`None` or empty container) if no usable data
        is available for `ticker`.
        """

    @abstractmethod
    def system_prompt(self) -> str:
        """The system prompt encoding this agent's domain focus."""

    @abstractmethod
    def build_context(self, ticker: str, data: Any) -> str:
        """Render fetched data into the user-message sent to the model."""

    @abstractmethod
    def evidence_type(self, data: Any) -> EvidenceType:
        """The EvidenceType for the signal produced from `data`."""

    async def analyze(self, ticker: str, as_of: str | None = None) -> AgentSignal | None:
        """Fetch evidence and produce an AgentSignal, or None if no evidence exists.

        `fetch` is always called first; if it returns nothing usable, the
        model is never called - agents must not reason over empty context.
        A data-availability error from `fetch` (unknown ticker, no data for
        this date range, upstream API error) is itself treated as "no usable
        evidence": this agent abstains rather than failing the whole
        assessment.
        """
        try:
            data = await self.fetch(ticker, as_of=as_of)
        except (ValueError, httpx.HTTPError):
            return None
        if not data:
            return None

        draft = await self.provider.structured_call(
            self.system_prompt(),
            self.build_context(ticker, data),
            AgentSignalDraft,
            self.tier,
        )

        return AgentSignal(
            agent_id=self.agent_id,
            ticker=ticker,
            risk_direction=draft.risk_direction,
            confidence=draft.confidence,
            time_horizon=draft.time_horizon,
            evidence_type=self.evidence_type(data),
            findings=draft.findings,
            reasoning_chain=draft.reasoning_chain,
            timestamp=datetime.now(timezone.utc),
        )
