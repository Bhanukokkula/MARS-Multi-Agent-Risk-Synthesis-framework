"""Ablation variants: single-agent-only and naive-average resolution.

Both variants are computed from the `AgentSignal`s already present on each
`BacktestResult.assessment` (produced by the full MARS run) - no additional
LLM calls are made. This keeps the full-MARS vs. best-single-agent and
full-MARS vs. naive-average comparisons apples-to-apples: same signals, same
events, different resolution logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mars.orchestrator.resolution_protocol import STABLE_BAND, resolve_signals
from mars.schemas.core import AgentSignal, RiskDirection

if TYPE_CHECKING:
    from eval.backtest import BacktestResult


def naive_average_direction(signals: list[AgentSignal]) -> RiskDirection:
    """Unweighted average polarity across `signals`, mapped via STABLE_BAND.

    Unlike `resolve_signals`, this ignores evidence-quality weights and
    per-signal confidence: every contributing agent counts equally.
    """
    if not signals:
        return RiskDirection.STABLE
    avg = sum(s.risk_direction.polarity for s in signals) / len(signals)
    if abs(avg) < STABLE_BAND:
        return RiskDirection.STABLE
    return RiskDirection.INCREASING if avg > 0 else RiskDirection.DECREASING


@dataclass
class AblationResult:
    name: str
    accuracy: float
    n: int


def full_mars_result(results: list[BacktestResult]) -> AblationResult:
    """Accuracy of the full MARS pipeline (as already run for each event)."""
    n = len(results)
    correct = sum(1 for r in results if r.correct)
    return AblationResult(name="full_mars", accuracy=correct / n if n else 0.0, n=n)


def naive_average_result(results: list[BacktestResult]) -> AblationResult:
    """Accuracy if the unweighted-average direction had been used instead."""
    n = len(results)
    correct = sum(
        1 for r in results if naive_average_direction(r.assessment.agent_signals) == r.event.label
    )
    return AblationResult(name="naive_average", accuracy=correct / n if n else 0.0, n=n)


def single_agent_results(results: list[BacktestResult]) -> dict[str, AblationResult]:
    """Accuracy of each agent's signal alone, resolved via `resolve_signals`.

    Only counts events where that agent actually contributed a signal, so an
    agent's `n` may be lower than `len(results)` if it sometimes abstained.
    """
    by_agent: dict[str, list[tuple[BacktestResult, AgentSignal]]] = {}
    for r in results:
        for signal in r.assessment.agent_signals:
            by_agent.setdefault(signal.agent_id, []).append((r, signal))

    out = {}
    for agent_id, pairs in by_agent.items():
        n = len(pairs)
        correct = sum(
            1
            for r, signal in pairs
            if resolve_signals([signal], r.event.ticker).risk_direction == r.event.label
        )
        out[agent_id] = AblationResult(name=agent_id, accuracy=correct / n if n else 0.0, n=n)
    return out


def run_ablation(results: list[BacktestResult]) -> dict:
    """Bundle full-MARS, per-agent, and naive-average results plus deltas."""
    full = full_mars_result(results)
    naive = naive_average_result(results)
    singles = single_agent_results(results)

    best_single = max(singles.values(), key=lambda a: a.accuracy) if singles else None

    return {
        "full_mars": full,
        "naive_average": naive,
        "single_agents": singles,
        "best_single_agent": best_single,
        "full_vs_best_single_delta": (
            full.accuracy - best_single.accuracy if best_single is not None else None
        ),
        "full_vs_naive_average_delta": full.accuracy - naive.accuracy,
    }
