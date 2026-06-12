import pytest

from mars.orchestrator.resolution_protocol import resolve_signals
from mars.schemas.core import EvidenceType, RiskDirection


def test_no_signals_yields_uncertain_stable_assessment():
    assessment = resolve_signals([], ticker="ACME")

    assert assessment.ticker == "ACME"
    assert assessment.composite_score == 0.0
    assert assessment.composite_confidence == 0.0
    assert assessment.risk_direction == RiskDirection.STABLE
    assert assessment.conflict_detected is False
    assert assessment.resolution_method == "no_signals"
    assert assessment.uncertainty_flag is True
    assert assessment.agent_signals == []
    assert assessment.reasoning_chain


def test_single_signal_drives_composite_score(make_signal):
    signal = make_signal("filing_analyst", RiskDirection.INCREASING, 0.8, EvidenceType.AUDITED_FILING)

    assessment = resolve_signals([signal], ticker="ACME")

    assert assessment.composite_score == pytest.approx(1.0)
    assert assessment.risk_direction == RiskDirection.INCREASING
    assert assessment.composite_confidence == pytest.approx(0.8)
    assert assessment.conflict_detected is False
    assert assessment.resolution_method == "weighted_average"
    assert assessment.dissent_reports == []


def test_all_stable_signals_yield_stable_with_no_conflict(make_signal):
    signals = [
        make_signal("filing_analyst", RiskDirection.STABLE, 0.5, EvidenceType.AUDITED_FILING),
        make_signal("macro_monitor", RiskDirection.STABLE, 0.6, EvidenceType.MACRO_DATA),
    ]

    assessment = resolve_signals(signals, ticker="ACME")

    assert assessment.composite_score == pytest.approx(0.0)
    assert assessment.risk_direction == RiskDirection.STABLE
    assert assessment.conflict_detected is False
    assert assessment.uncertainty_flag is False
    assert assessment.resolution_method == "weighted_average"
    # weighted_avg_confidence = (1.0*0.5 + 0.9*0.6) / (1.0+0.9) = 1.04/1.9
    assert assessment.composite_confidence == pytest.approx((1.04 / 1.9) * 0.5)


def test_conflict_resolved_by_quant_priority_with_single_quant_signal(make_signal):
    quant = make_signal("filing_analyst", RiskDirection.INCREASING, 0.8, EvidenceType.AUDITED_FILING)
    qual = make_signal("news_sentinel", RiskDirection.DECREASING, 0.7, EvidenceType.SOFT_NEWS)

    assessment = resolve_signals([quant, qual], ticker="ACME")

    assert assessment.conflict_detected is True
    assert assessment.resolution_method == "quant_priority"
    assert assessment.composite_score == pytest.approx(1.0)
    assert assessment.risk_direction == RiskDirection.INCREASING
    assert assessment.composite_confidence == pytest.approx(0.8)
    assert assessment.uncertainty_flag is False

    assert len(assessment.dissent_reports) == 1
    assert assessment.dissent_reports[0].dissenting_agent == "news_sentinel"


def test_conflicting_quant_signals_can_resolve_to_stable_band(make_signal):
    audited = make_signal("filing_analyst", RiskDirection.INCREASING, 0.6, EvidenceType.AUDITED_FILING)
    macro = make_signal("macro_monitor", RiskDirection.DECREASING, 0.6, EvidenceType.MACRO_DATA)

    assessment = resolve_signals([audited, macro], ticker="ACME")

    # numerator = 1.0*0.6*1 + 0.9*0.6*-1 = 0.06; denom = 1.0*0.6 + 0.9*0.6 = 1.14
    expected_score = 0.06 / 1.14

    assert assessment.conflict_detected is True
    assert assessment.resolution_method == "quant_priority"
    assert assessment.composite_score == pytest.approx(expected_score)
    assert assessment.risk_direction == RiskDirection.STABLE
    assert assessment.uncertainty_flag is False

    # Both agents disagree with the resolved STABLE call and clear the dissent threshold.
    dissenting_agents = {d.dissenting_agent for d in assessment.dissent_reports}
    assert dissenting_agents == {"filing_analyst", "macro_monitor"}


def test_low_confidence_conflict_flags_uncertainty(make_signal):
    signals = [
        make_signal("news_sentinel", RiskDirection.INCREASING, 0.3, EvidenceType.HARD_NEWS),
        make_signal("earnings_analyst", RiskDirection.DECREASING, 0.2, EvidenceType.EARNINGS_TRANSCRIPT),
    ]

    assessment = resolve_signals(signals, ticker="ACME")

    assert assessment.conflict_detected is True
    assert assessment.resolution_method == "uncertainty_low_confidence_conflict"
    assert assessment.composite_score == 0.0
    assert assessment.risk_direction == RiskDirection.STABLE
    assert assessment.uncertainty_flag is True
    # Neither agent clears the dissent confidence threshold.
    assert assessment.dissent_reports == []


def test_conflict_without_quant_evidence_falls_back_to_weighted_average(make_signal):
    hard_news = make_signal("news_sentinel", RiskDirection.INCREASING, 0.7, EvidenceType.HARD_NEWS)
    soft_news = make_signal("earnings_analyst", RiskDirection.DECREASING, 0.6, EvidenceType.SOFT_NEWS)

    assessment = resolve_signals([hard_news, soft_news], ticker="ACME")

    # numerator = 0.7*0.7*1 + 0.5*0.6*-1 = 0.19; denom = 0.7*0.7 + 0.5*0.6 = 0.79
    expected_score = 0.19 / 0.79

    assert assessment.conflict_detected is True
    assert assessment.resolution_method == "weighted_average_no_quant"
    assert assessment.composite_score == pytest.approx(expected_score)
    assert assessment.risk_direction == RiskDirection.INCREASING

    assert len(assessment.dissent_reports) == 1
    assert assessment.dissent_reports[0].dissenting_agent == "earnings_analyst"


def test_dissent_requires_minimum_confidence(make_signal):
    quant = make_signal("filing_analyst", RiskDirection.INCREASING, 0.8, EvidenceType.AUDITED_FILING)
    low_confidence_qual = make_signal("news_sentinel", RiskDirection.DECREASING, 0.3, EvidenceType.SOFT_NEWS)

    assessment = resolve_signals([quant, low_confidence_qual], ticker="ACME")

    assert assessment.risk_direction == RiskDirection.INCREASING
    # 0.3 confidence is below the 0.40 dissent threshold.
    assert assessment.dissent_reports == []
