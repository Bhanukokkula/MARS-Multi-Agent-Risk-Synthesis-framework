"""Core data contract for MARS.

These models are the shared vocabulary between agents, the resolution engine,
persistence, and the API. Nothing in this module talks to a model or a
network.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class RiskDirection(str, Enum):
    INCREASING = "increasing"
    DECREASING = "decreasing"
    STABLE = "stable"

    @property
    def polarity(self) -> int:
        """Sign convention used throughout the resolution engine."""
        return {
            RiskDirection.INCREASING: 1,
            RiskDirection.DECREASING: -1,
            RiskDirection.STABLE: 0,
        }[self]


class TimeHorizon(str, Enum):
    SHORT_TERM = "short_term"
    MEDIUM_TERM = "medium_term"
    LONG_TERM = "long_term"


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class EvidenceType(str, Enum):
    AUDITED_FILING = "audited_filing"
    MACRO_DATA = "macro_data"
    UNAUDITED_FILING = "unaudited_filing"
    EARNINGS_TRANSCRIPT = "earnings_transcript"
    HARD_NEWS = "hard_news"
    SOFT_NEWS = "soft_news"


EVIDENCE_WEIGHTS: dict[EvidenceType, float] = {
    EvidenceType.AUDITED_FILING: 1.0,
    EvidenceType.MACRO_DATA: 0.9,
    EvidenceType.UNAUDITED_FILING: 0.85,
    EvidenceType.EARNINGS_TRANSCRIPT: 0.8,
    EvidenceType.HARD_NEWS: 0.7,
    EvidenceType.SOFT_NEWS: 0.5,
}


class Finding(BaseModel):
    dimension: str
    finding: str
    severity: Severity
    evidence: str


class AgentSignalDraft(BaseModel):
    """The model-facing subset of an AgentSignal.

    The LLM fills exactly this shape. The agent then wraps a draft into a
    full AgentSignal, injecting agent_id, ticker, evidence_type, and
    timestamp - the model must never set those four fields.
    """

    risk_direction: RiskDirection
    confidence: float = Field(ge=0.0, le=1.0)
    time_horizon: TimeHorizon
    findings: list[Finding]
    reasoning_chain: list[str]


class AgentSignal(BaseModel):
    agent_id: str
    ticker: str
    risk_direction: RiskDirection
    confidence: float = Field(ge=0.0, le=1.0)
    time_horizon: TimeHorizon
    evidence_type: EvidenceType
    findings: list[Finding]
    reasoning_chain: list[str]
    timestamp: datetime

    @property
    def quality_weight(self) -> float:
        """Evidence-quality weight for this signal, independent of confidence."""
        return EVIDENCE_WEIGHTS[self.evidence_type]


class DissentReport(BaseModel):
    dissenting_agent: str
    dissent_basis: str
    recommendation: str


class RiskAssessment(BaseModel):
    ticker: str
    composite_score: float = Field(ge=-1.0, le=1.0)
    composite_confidence: float = Field(ge=0.0, le=1.0)
    risk_direction: RiskDirection
    conflict_detected: bool
    resolution_method: str
    reasoning_chain: list[str]
    agent_signals: list[AgentSignal]
    dissent_reports: list[DissentReport]
    assessment_summary: str
    uncertainty_flag: bool
