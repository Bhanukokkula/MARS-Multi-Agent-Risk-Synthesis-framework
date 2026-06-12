import pytest
from pydantic import ValidationError

from mars.schemas.core import (
    EVIDENCE_WEIGHTS,
    AgentSignalDraft,
    EvidenceType,
    Finding,
    RiskAssessment,
    RiskDirection,
    Severity,
    TimeHorizon,
)


def test_risk_direction_polarity():
    assert RiskDirection.INCREASING.polarity == 1
    assert RiskDirection.DECREASING.polarity == -1
    assert RiskDirection.STABLE.polarity == 0


def test_evidence_weights_cover_every_evidence_type():
    assert set(EVIDENCE_WEIGHTS) == set(EvidenceType)
    assert EVIDENCE_WEIGHTS[EvidenceType.AUDITED_FILING] == 1.0
    assert EVIDENCE_WEIGHTS[EvidenceType.MACRO_DATA] == 0.9
    assert EVIDENCE_WEIGHTS[EvidenceType.UNAUDITED_FILING] == 0.85
    assert EVIDENCE_WEIGHTS[EvidenceType.EARNINGS_TRANSCRIPT] == 0.8
    assert EVIDENCE_WEIGHTS[EvidenceType.HARD_NEWS] == 0.7
    assert EVIDENCE_WEIGHTS[EvidenceType.SOFT_NEWS] == 0.5


def test_quality_weight_property(make_signal):
    audited = make_signal("filing_analyst", RiskDirection.INCREASING, 0.8, EvidenceType.AUDITED_FILING)
    soft_news = make_signal("news_sentinel", RiskDirection.STABLE, 0.5, EvidenceType.SOFT_NEWS)

    assert audited.quality_weight == 1.0
    assert soft_news.quality_weight == 0.5


@pytest.mark.parametrize("confidence", [-0.1, 1.5])
def test_agent_signal_draft_rejects_confidence_outside_unit_interval(confidence):
    with pytest.raises(ValidationError):
        AgentSignalDraft(
            risk_direction=RiskDirection.STABLE,
            confidence=confidence,
            time_horizon=TimeHorizon.SHORT_TERM,
            findings=[],
            reasoning_chain=[],
        )


def test_agent_signal_draft_excludes_agent_assigned_fields():
    draft_fields = set(AgentSignalDraft.model_fields)

    assert draft_fields == {
        "risk_direction",
        "confidence",
        "time_horizon",
        "findings",
        "reasoning_chain",
    }


def test_finding_requires_a_valid_severity():
    finding = Finding(
        dimension="liquidity",
        finding="Cash reserves declined 20% YoY.",
        severity=Severity.HIGH,
        evidence="10-K Item 7, FY2023",
    )
    assert finding.severity == Severity.HIGH

    with pytest.raises(ValidationError):
        Finding(
            dimension="liquidity",
            finding="Cash reserves declined 20% YoY.",
            severity="extreme",
            evidence="10-K Item 7, FY2023",
        )


@pytest.mark.parametrize("composite_score", [-1.5, 1.5])
def test_risk_assessment_rejects_composite_score_outside_unit_interval(composite_score):
    with pytest.raises(ValidationError):
        RiskAssessment(
            ticker="ACME",
            composite_score=composite_score,
            composite_confidence=0.5,
            risk_direction=RiskDirection.STABLE,
            conflict_detected=False,
            resolution_method="weighted_average",
            reasoning_chain=["..."],
            agent_signals=[],
            dissent_reports=[],
            assessment_summary="...",
            uncertainty_flag=False,
        )
