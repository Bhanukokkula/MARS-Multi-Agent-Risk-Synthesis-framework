from datetime import datetime, timezone

import pytest

from mars.llm.base import Tier
from mars.schemas.core import (
    AgentSignal,
    AgentSignalDraft,
    EvidenceType,
    Finding,
    RiskDirection,
    Severity,
    TimeHorizon,
)


class FakeProvider:
    """Test double for LLMProvider: returns a fixed draft and records calls."""

    def __init__(self, draft: AgentSignalDraft) -> None:
        self.draft = draft
        self.calls: list[tuple[str, str, type, Tier]] = []

    async def structured_call(self, system, user, schema, tier):
        self.calls.append((system, user, schema, tier))
        return self.draft


@pytest.fixture
def make_draft():
    """Factory for building AgentSignalDraft fixtures with sensible defaults."""

    def _make(
        risk_direction: RiskDirection = RiskDirection.STABLE,
        confidence: float = 0.6,
        time_horizon: TimeHorizon = TimeHorizon.MEDIUM_TERM,
        findings: list[Finding] | None = None,
        reasoning_chain: list[str] | None = None,
    ) -> AgentSignalDraft:
        return AgentSignalDraft(
            risk_direction=risk_direction,
            confidence=confidence,
            time_horizon=time_horizon,
            findings=findings
            or [Finding(dimension="test", finding="a test finding", severity=Severity.LOW, evidence="test evidence")],
            reasoning_chain=reasoning_chain or ["test reasoning"],
        )

    return _make


@pytest.fixture
def make_signal():
    """Factory for building AgentSignal fixtures with sensible defaults."""

    def _make(
        agent_id: str,
        risk_direction: RiskDirection,
        confidence: float,
        evidence_type: EvidenceType,
        ticker: str = "ACME",
        time_horizon: TimeHorizon = TimeHorizon.MEDIUM_TERM,
        findings: list | None = None,
        reasoning_chain: list[str] | None = None,
    ) -> AgentSignal:
        return AgentSignal(
            agent_id=agent_id,
            ticker=ticker,
            risk_direction=risk_direction,
            confidence=confidence,
            time_horizon=time_horizon,
            evidence_type=evidence_type,
            findings=findings or [],
            reasoning_chain=reasoning_chain or ["test fixture reasoning"],
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
        )

    return _make
