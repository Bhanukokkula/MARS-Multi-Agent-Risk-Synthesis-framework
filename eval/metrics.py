"""Metrics computed from BacktestResult lists.

Every number here is derived from an actual list of `BacktestResult`s
produced by `eval.backtest.run_backtest` against events loaded from
`eval/events.json`. Nothing is hardcoded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mars.schemas.core import RiskDirection

if TYPE_CHECKING:
    from eval.backtest import BacktestResult

DIRECTIONS = [RiskDirection.INCREASING, RiskDirection.DECREASING, RiskDirection.STABLE]


def directional_accuracy(results: list[BacktestResult]) -> float:
    """Fraction of events where the predicted direction matches the label."""
    if not results:
        return 0.0
    return sum(1 for r in results if r.correct) / len(results)


def confusion_matrix(results: list[BacktestResult]) -> dict[RiskDirection, dict[RiskDirection, int]]:
    """`matrix[actual][predicted] = count`, over all RiskDirection values."""
    matrix = {actual: {predicted: 0 for predicted in DIRECTIONS} for actual in DIRECTIONS}
    for r in results:
        matrix[r.event.label][r.predicted] += 1
    return matrix


@dataclass
class DirectionMetrics:
    direction: RiskDirection
    precision: float | None
    recall: float | None
    support: int


def per_direction_metrics(results: list[BacktestResult]) -> list[DirectionMetrics]:
    """Precision, recall, and support for each RiskDirection.

    Precision/recall are `None` (rather than 0) when their denominator is
    zero - e.g. a direction MARS never predicted has undefined precision.
    """
    metrics = []
    for direction in DIRECTIONS:
        tp = sum(1 for r in results if r.predicted == direction and r.event.label == direction)
        fp = sum(1 for r in results if r.predicted == direction and r.event.label != direction)
        fn = sum(1 for r in results if r.predicted != direction and r.event.label == direction)
        support = sum(1 for r in results if r.event.label == direction)
        precision = tp / (tp + fp) if (tp + fp) else None
        recall = tp / (tp + fn) if (tp + fn) else None
        metrics.append(
            DirectionMetrics(direction=direction, precision=precision, recall=recall, support=support)
        )
    return metrics


@dataclass
class CalibrationBucket:
    lower: float
    upper: float
    n: int
    avg_confidence: float | None
    hit_rate: float | None


def confidence_calibration(results: list[BacktestResult], n_buckets: int = 5) -> list[CalibrationBucket]:
    """Bucket events by `composite_confidence` and report each bucket's hit rate.

    Good calibration means a bucket's `hit_rate` tracks its `avg_confidence`
    (e.g. events where MARS was ~80% confident should be correct ~80% of the
    time). Buckets are half-open `[lower, upper)`, except the last bucket,
    which also includes its upper bound (to capture confidence == 1.0).
    """
    width = 1.0 / n_buckets
    buckets = []
    for i in range(n_buckets):
        lower = i * width
        upper = (i + 1) * width
        if i == n_buckets - 1:
            in_bucket = [r for r in results if lower <= r.assessment.composite_confidence <= upper]
        else:
            in_bucket = [r for r in results if lower <= r.assessment.composite_confidence < upper]

        if in_bucket:
            avg_confidence = sum(r.assessment.composite_confidence for r in in_bucket) / len(in_bucket)
            hit_rate = sum(1 for r in in_bucket if r.correct) / len(in_bucket)
        else:
            avg_confidence = None
            hit_rate = None

        buckets.append(
            CalibrationBucket(
                lower=lower, upper=upper, n=len(in_bucket), avg_confidence=avg_confidence, hit_rate=hit_rate
            )
        )
    return buckets
