"""Run MARS as-of historical dates and score predictions against labeled events.

For each `Event`, runs `run_mars(event.ticker, ..., as_of=event.as_of.isoformat())`
so agents only use data available on or before `as_of` (as-of discipline -
see the `as_of` plumbing in `mars.ingestion.*` and `mars.agents.*`), then
compares the resulting `RiskAssessment.risk_direction` to `event.label`.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass

from mars.ingestion.cache import Cache
from mars.llm.base import LLMProvider
from mars.llm.factory import get_provider
from mars.orchestrator.graph import run_mars
from mars.schemas.core import RiskAssessment, RiskDirection

from eval.ablation import run_ablation
from eval.events import DEFAULT_EVENTS_PATH, Event, load_events
from eval.metrics import confidence_calibration, confusion_matrix, directional_accuracy, per_direction_metrics


@dataclass
class BacktestResult:
    event: Event
    assessment: RiskAssessment

    @property
    def predicted(self) -> RiskDirection:
        return self.assessment.risk_direction

    @property
    def correct(self) -> bool:
        return self.predicted == self.event.label


async def run_backtest(
    events: list[Event],
    provider: LLMProvider | None = None,
    cache: Cache | None = None,
) -> list[BacktestResult]:
    """Run MARS as-of each event's date and pair the result with its label.

    A single `provider`/`cache` is shared across events (constructed once if
    not given), so repeated runs benefit from the ingestion cache.
    """
    provider = provider or get_provider()
    cache = cache or Cache()

    results = []
    for event in events:
        assessment = await run_mars(
            event.ticker, provider=provider, cache=cache, as_of=event.as_of.isoformat()
        )
        results.append(BacktestResult(event=event, assessment=assessment))
    return results


def print_report(results: list[BacktestResult]) -> None:
    """Print accuracy, confusion matrix, per-direction metrics, calibration, and ablation.

    Every figure printed here is computed from `results` - nothing is
    hardcoded.
    """
    print(f"\n{len(results)} event(s) evaluated.\n")

    print("Per-event results:")
    for r in results:
        mark = "correct" if r.correct else "WRONG"
        print(
            f"  {r.event.ticker:<6} as_of={r.event.as_of}  "
            f"label={r.event.label.value:<10} predicted={r.predicted.value:<10} "
            f"confidence={r.assessment.composite_confidence:.2f}  [{mark}]"
        )

    accuracy = directional_accuracy(results)
    n_correct = sum(1 for r in results if r.correct)
    print(f"\nDirectional accuracy: {accuracy:.1%} ({n_correct}/{len(results)})")

    print("\nConfusion matrix (rows = actual label, columns = predicted):")
    matrix = confusion_matrix(results)
    directions = [RiskDirection.INCREASING, RiskDirection.DECREASING, RiskDirection.STABLE]
    header = "actual\\predicted".ljust(18) + "".join(d.value.ljust(12) for d in directions)
    print("  " + header)
    for actual in directions:
        row = actual.value.ljust(18) + "".join(
            str(matrix[actual][predicted]).ljust(12) for predicted in directions
        )
        print("  " + row)

    print("\nPer-direction precision / recall / support:")
    for m in per_direction_metrics(results):
        precision = f"{m.precision:.2f}" if m.precision is not None else "n/a"
        recall = f"{m.recall:.2f}" if m.recall is not None else "n/a"
        print(f"  {m.direction.value:<12} precision={precision:<6} recall={recall:<6} support={m.support}")

    print("\nConfidence calibration (predicted confidence vs. hit rate):")
    for bucket in confidence_calibration(results):
        if bucket.n == 0:
            print(f"  [{bucket.lower:.1f}, {bucket.upper:.1f}): n=0")
        else:
            print(
                f"  [{bucket.lower:.1f}, {bucket.upper:.1f}): n={bucket.n}  "
                f"avg_confidence={bucket.avg_confidence:.2f}  hit_rate={bucket.hit_rate:.2f}"
            )

    print("\nAblation (full MARS vs. single agents vs. naive average):")
    ablation = run_ablation(results)
    print(f"  {'full_mars':<15} accuracy={ablation['full_mars'].accuracy:.1%}  (n={ablation['full_mars'].n})")
    for agent_id, result in sorted(ablation["single_agents"].items()):
        print(f"  {agent_id:<15} accuracy={result.accuracy:.1%}  (n={result.n})")
    print(
        f"  {'naive_average':<15} accuracy={ablation['naive_average'].accuracy:.1%}  "
        f"(n={ablation['naive_average'].n})"
    )

    best = ablation["best_single_agent"]
    if best is not None:
        print(
            f"\n  full_mars vs. best single agent ({best.name}, {best.accuracy:.1%}): "
            f"{ablation['full_vs_best_single_delta']:+.1%}"
        )
    print(f"  full_mars vs. naive_average: {ablation['full_vs_naive_average_delta']:+.1%}")


async def _main(events_path: str) -> None:
    events = load_events(events_path)

    if any(e.example for e in events):
        print("=" * 70)
        print("PIPELINE TEST ON PLACEHOLDER DATA - NOT A REAL EVALUATION")
        print(f"One or more events in {events_path} are marked \"example\": true.")
        print("Replace them with real, independently verified events before")
        print("drawing any conclusions from the numbers below.")
        print("=" * 70)

    results = await run_backtest(events)
    print_report(results)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the MARS backtest harness.")
    parser.add_argument(
        "--events",
        default=str(DEFAULT_EVENTS_PATH),
        help="Path to an events JSON fixture (default: eval/events.json).",
    )
    args = parser.parse_args()
    asyncio.run(_main(args.events))


if __name__ == "__main__":
    main()
