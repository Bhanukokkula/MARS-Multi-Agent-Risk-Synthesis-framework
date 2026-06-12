from datetime import date

import pytest

from mars.schemas.core import RiskAssessment, RiskDirection

from eval import backtest
from eval.backtest import BacktestResult, run_backtest
from eval.events import Event


def _assessment(ticker, risk_direction):
    return RiskAssessment(
        ticker=ticker,
        composite_score=risk_direction.polarity * 0.7,
        composite_confidence=0.7,
        risk_direction=risk_direction,
        conflict_detected=False,
        resolution_method="weighted_average",
        reasoning_chain=["test reasoning"],
        agent_signals=[],
        dissent_reports=[],
        assessment_summary="test summary",
        uncertainty_flag=False,
    )


@pytest.mark.asyncio
async def test_run_backtest_passes_as_of_and_scores_predictions(monkeypatch):
    calls = []

    async def fake_run_mars(ticker, provider=None, cache=None, as_of=None):
        calls.append((ticker, as_of))
        direction = RiskDirection.INCREASING if ticker == "ACME" else RiskDirection.STABLE
        return _assessment(ticker, direction)

    monkeypatch.setattr(backtest, "run_mars", fake_run_mars)

    events = [
        Event(ticker="ACME", as_of=date(2024, 1, 15), label=RiskDirection.INCREASING),
        Event(ticker="WIDGE", as_of=date(2024, 2, 1), label=RiskDirection.DECREASING),
    ]

    results = await run_backtest(events, provider=object(), cache=object())

    # as_of is passed through as an ISO date string, enforcing as-of discipline.
    assert calls == [("ACME", "2024-01-15"), ("WIDGE", "2024-02-01")]

    assert len(results) == 2
    assert results[0].predicted == RiskDirection.INCREASING
    assert results[0].correct is True
    assert results[1].predicted == RiskDirection.STABLE
    assert results[1].correct is False  # label is DECREASING


def test_print_report_covers_all_sections(capsys):
    results = [
        BacktestResult(
            event=Event(ticker="ACME", as_of=date(2024, 1, 15), label=RiskDirection.INCREASING),
            assessment=_assessment("ACME", RiskDirection.INCREASING),
        ),
        BacktestResult(
            event=Event(ticker="WIDGE", as_of=date(2024, 2, 1), label=RiskDirection.DECREASING),
            assessment=_assessment("WIDGE", RiskDirection.STABLE),
        ),
    ]

    backtest.print_report(results)

    output = capsys.readouterr().out
    assert "Directional accuracy" in output
    assert "Confusion matrix" in output
    assert "Per-direction precision" in output
    assert "Confidence calibration" in output
    assert "Ablation" in output
