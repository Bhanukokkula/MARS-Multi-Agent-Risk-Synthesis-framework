from datetime import date

import pytest

from mars.orchestrator.resolution_protocol import STABLE_BAND
from mars.schemas.core import EvidenceType, RiskAssessment, RiskDirection

from eval.ablation import (
    full_mars_result,
    naive_average_direction,
    naive_average_result,
    run_ablation,
    single_agent_results,
)
from eval.backtest import BacktestResult
from eval.events import Event


def test_naive_average_direction_empty_signals_is_stable():
    assert naive_average_direction([]) == RiskDirection.STABLE


def test_naive_average_direction_unweighted_majority_wins(make_signal):
    signals = [
        make_signal("filing_analyst", RiskDirection.INCREASING, 0.9, EvidenceType.AUDITED_FILING),
        make_signal("news_sentinel", RiskDirection.STABLE, 0.5, EvidenceType.SOFT_NEWS),
    ]

    # avg polarity = (1 + 0) / 2 = 0.5, |0.5| >= STABLE_BAND -> INCREASING.
    assert naive_average_direction(signals) == RiskDirection.INCREASING


def test_naive_average_direction_within_stable_band(make_signal):
    signals = [
        make_signal("filing_analyst", RiskDirection.INCREASING, 0.9, EvidenceType.AUDITED_FILING),
        make_signal("news_sentinel", RiskDirection.DECREASING, 0.5, EvidenceType.SOFT_NEWS),
        make_signal("macro_monitor", RiskDirection.STABLE, 0.5, EvidenceType.MACRO_DATA),
    ]

    # avg polarity = (1 - 1 + 0) / 3 = 0.0, within +/- STABLE_BAND -> STABLE.
    assert abs(0.0) < STABLE_BAND
    assert naive_average_direction(signals) == RiskDirection.STABLE


@pytest.fixture
def ablation_results(make_signal):
    """Two events designed so full-MARS, naive-average, and per-agent accuracy all differ."""

    # Event 1 (ACME, label=INCREASING): both agents agree-ish; full MARS, naive
    # average, and both single agents all get it right.
    acme_signals = [
        make_signal("filing_analyst", RiskDirection.INCREASING, 0.9, EvidenceType.AUDITED_FILING, ticker="ACME"),
        make_signal("news_sentinel", RiskDirection.STABLE, 0.5, EvidenceType.SOFT_NEWS, ticker="ACME"),
    ]
    acme_assessment = RiskAssessment(
        ticker="ACME",
        composite_score=0.9,
        composite_confidence=0.8,
        risk_direction=RiskDirection.INCREASING,
        conflict_detected=False,
        resolution_method="weighted_average",
        reasoning_chain=["test"],
        agent_signals=acme_signals,
        dissent_reports=[],
        assessment_summary="test",
        uncertainty_flag=False,
    )

    # Event 2 (WIDGE, label=DECREASING): both agents say DECREASING (naive
    # average and both single agents get it right), but the full-MARS
    # resolution (as actually run) called it STABLE - wrong.
    widge_signals = [
        make_signal("filing_analyst", RiskDirection.DECREASING, 0.8, EvidenceType.AUDITED_FILING, ticker="WIDGE"),
        make_signal("news_sentinel", RiskDirection.DECREASING, 0.6, EvidenceType.SOFT_NEWS, ticker="WIDGE"),
    ]
    widge_assessment = RiskAssessment(
        ticker="WIDGE",
        composite_score=0.0,
        composite_confidence=0.3,
        risk_direction=RiskDirection.STABLE,
        conflict_detected=False,
        resolution_method="weighted_average",
        reasoning_chain=["test"],
        agent_signals=widge_signals,
        dissent_reports=[],
        assessment_summary="test",
        uncertainty_flag=False,
    )

    return [
        BacktestResult(
            event=Event(ticker="ACME", as_of=date(2024, 1, 1), label=RiskDirection.INCREASING),
            assessment=acme_assessment,
        ),
        BacktestResult(
            event=Event(ticker="WIDGE", as_of=date(2024, 1, 1), label=RiskDirection.DECREASING),
            assessment=widge_assessment,
        ),
    ]


def test_full_mars_result(ablation_results):
    result = full_mars_result(ablation_results)

    assert result.name == "full_mars"
    assert result.n == 2
    assert result.accuracy == 0.5  # ACME correct, WIDGE (STABLE != DECREASING) wrong.


def test_naive_average_result(ablation_results):
    result = naive_average_result(ablation_results)

    assert result.name == "naive_average"
    assert result.n == 2
    assert result.accuracy == 1.0  # Both events: unweighted average matches the label.


def test_single_agent_results(ablation_results):
    results = single_agent_results(ablation_results)

    assert set(results) == {"filing_analyst", "news_sentinel"}

    # filing_analyst alone: INCREASING (ACME, correct) and DECREASING (WIDGE, correct).
    assert results["filing_analyst"].n == 2
    assert results["filing_analyst"].accuracy == 1.0

    # news_sentinel alone: STABLE (ACME, wrong - label is INCREASING) and DECREASING (WIDGE, correct).
    assert results["news_sentinel"].n == 2
    assert results["news_sentinel"].accuracy == 0.5


def test_run_ablation_bundles_results_and_deltas(ablation_results):
    ablation = run_ablation(ablation_results)

    assert ablation["full_mars"].accuracy == 0.5
    assert ablation["naive_average"].accuracy == 1.0
    assert ablation["best_single_agent"].name == "filing_analyst"
    assert ablation["best_single_agent"].accuracy == 1.0

    assert ablation["full_vs_best_single_delta"] == pytest.approx(0.5 - 1.0)
    assert ablation["full_vs_naive_average_delta"] == pytest.approx(0.5 - 1.0)


def test_run_ablation_handles_no_signals():
    ablation = run_ablation([])

    assert ablation["full_mars"].accuracy == 0.0
    assert ablation["full_mars"].n == 0
    assert ablation["naive_average"].accuracy == 0.0
    assert ablation["single_agents"] == {}
    assert ablation["best_single_agent"] is None
    assert ablation["full_vs_best_single_delta"] is None
    assert ablation["full_vs_naive_average_delta"] == 0.0
