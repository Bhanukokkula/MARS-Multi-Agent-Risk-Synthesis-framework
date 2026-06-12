from datetime import date

import pytest

from mars.schemas.core import RiskAssessment, RiskDirection

from eval.backtest import BacktestResult
from eval.events import Event
from eval.metrics import confidence_calibration, confusion_matrix, directional_accuracy, per_direction_metrics


def _assessment(risk_direction, confidence, ticker="ACME"):
    return RiskAssessment(
        ticker=ticker,
        composite_score=risk_direction.polarity * confidence,
        composite_confidence=confidence,
        risk_direction=risk_direction,
        conflict_detected=False,
        resolution_method="weighted_average",
        reasoning_chain=["test reasoning"],
        agent_signals=[],
        dissent_reports=[],
        assessment_summary="test summary",
        uncertainty_flag=False,
    )


def _result(label, predicted, confidence, ticker="ACME", as_of=date(2024, 1, 1)):
    return BacktestResult(
        event=Event(ticker=ticker, as_of=as_of, label=label),
        assessment=_assessment(predicted, confidence, ticker),
    )


def test_directional_accuracy_empty_results():
    assert directional_accuracy([]) == 0.0


def test_directional_accuracy_computes_fraction_correct():
    results = [
        _result(RiskDirection.INCREASING, RiskDirection.INCREASING, 0.8),
        _result(RiskDirection.DECREASING, RiskDirection.DECREASING, 0.7),
        _result(RiskDirection.STABLE, RiskDirection.INCREASING, 0.6),
        _result(RiskDirection.INCREASING, RiskDirection.STABLE, 0.5),
    ]

    assert directional_accuracy(results) == 0.5


def test_confusion_matrix_counts_actual_vs_predicted():
    results = [
        _result(RiskDirection.INCREASING, RiskDirection.INCREASING, 0.8),
        _result(RiskDirection.INCREASING, RiskDirection.INCREASING, 0.6),
        _result(RiskDirection.INCREASING, RiskDirection.STABLE, 0.4),
        _result(RiskDirection.DECREASING, RiskDirection.DECREASING, 0.9),
        _result(RiskDirection.STABLE, RiskDirection.STABLE, 0.5),
    ]

    matrix = confusion_matrix(results)

    assert matrix[RiskDirection.INCREASING][RiskDirection.INCREASING] == 2
    assert matrix[RiskDirection.INCREASING][RiskDirection.STABLE] == 1
    assert matrix[RiskDirection.INCREASING][RiskDirection.DECREASING] == 0
    assert matrix[RiskDirection.DECREASING][RiskDirection.DECREASING] == 1
    assert matrix[RiskDirection.STABLE][RiskDirection.STABLE] == 1


def test_per_direction_metrics_precision_recall_support():
    results = [
        # 2 events are actually INCREASING, MARS predicts INCREASING for one and STABLE for the other.
        _result(RiskDirection.INCREASING, RiskDirection.INCREASING, 0.8),
        _result(RiskDirection.INCREASING, RiskDirection.STABLE, 0.4),
        # 1 event is actually STABLE, but MARS predicts INCREASING for it (a false positive for INCREASING).
        _result(RiskDirection.STABLE, RiskDirection.INCREASING, 0.5),
    ]

    metrics = {m.direction: m for m in per_direction_metrics(results)}

    increasing = metrics[RiskDirection.INCREASING]
    assert increasing.support == 2
    # tp=1, fp=1 -> precision = 1/2; tp=1, fn=1 -> recall = 1/2.
    assert increasing.precision == 0.5
    assert increasing.recall == 0.5

    decreasing = metrics[RiskDirection.DECREASING]
    assert decreasing.support == 0
    # No predictions and no actuals -> precision/recall undefined.
    assert decreasing.precision is None
    assert decreasing.recall is None


def test_confidence_calibration_buckets_and_hit_rates():
    results = [
        _result(RiskDirection.INCREASING, RiskDirection.INCREASING, 0.85),  # bucket [0.8, 1.0], correct
        _result(RiskDirection.DECREASING, RiskDirection.INCREASING, 0.95),  # bucket [0.8, 1.0], wrong
        _result(RiskDirection.STABLE, RiskDirection.STABLE, 0.1),  # bucket [0.0, 0.2), correct
    ]

    buckets = confidence_calibration(results, n_buckets=5)

    assert len(buckets) == 5

    low_bucket = buckets[0]
    assert (low_bucket.lower, low_bucket.upper) == (0.0, 0.2)
    assert low_bucket.n == 1
    assert low_bucket.avg_confidence == 0.1
    assert low_bucket.hit_rate == 1.0

    high_bucket = buckets[-1]
    assert (high_bucket.lower, high_bucket.upper) == (0.8, 1.0)
    assert high_bucket.n == 2
    assert high_bucket.avg_confidence == pytest.approx(0.9)
    assert high_bucket.hit_rate == 0.5

    empty_bucket = buckets[1]
    assert empty_bucket.n == 0
    assert empty_bucket.avg_confidence is None
    assert empty_bucket.hit_rate is None
