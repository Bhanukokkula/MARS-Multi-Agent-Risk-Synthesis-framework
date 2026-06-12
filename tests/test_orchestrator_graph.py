import asyncio
import time

import pytest

from mars.orchestrator.graph import build_graph
from mars.schemas.core import EvidenceType, RiskDirection


class FakeAgent:
    """Test double matching the BaseAgent interface used by graph nodes."""

    def __init__(self, agent_id, signal=None, delay: float = 0.0):
        self.agent_id = agent_id
        self._signal = signal
        self._delay = delay
        self.received_as_of: list[str | None] = []

    async def analyze(self, ticker, as_of=None):
        self.received_as_of.append(as_of)
        if self._delay:
            await asyncio.sleep(self._delay)
        return self._signal


async def _run(agents, ticker="ACME", as_of=None):
    graph = build_graph(agents)
    result = await graph.ainvoke({"ticker": ticker, "as_of": as_of, "signals": [], "assessment": None})
    return result


@pytest.mark.asyncio
async def test_all_agents_contribute_signals(make_signal):
    filing_signal = make_signal("filing_analyst", RiskDirection.INCREASING, 0.8, EvidenceType.AUDITED_FILING)
    news_signal = make_signal("news_sentinel", RiskDirection.STABLE, 0.6, EvidenceType.SOFT_NEWS)
    macro_signal = make_signal("macro_monitor", RiskDirection.STABLE, 0.7, EvidenceType.MACRO_DATA)

    agents = [
        FakeAgent("filing_analyst", signal=filing_signal),
        FakeAgent("news_sentinel", signal=news_signal),
        FakeAgent("macro_monitor", signal=macro_signal),
    ]

    result = await _run(agents)

    assert len(result["signals"]) == 3
    assert {s.agent_id for s in result["signals"]} == {"filing_analyst", "news_sentinel", "macro_monitor"}

    assessment = result["assessment"]
    assert assessment is not None
    assert assessment.ticker == "ACME"
    assert assessment.resolution_method != "no_signals"
    assert len(assessment.agent_signals) == 3
    assert assessment.reasoning_chain


@pytest.mark.asyncio
async def test_abstaining_agent_contributes_no_signal(make_signal):
    filing_signal = make_signal("filing_analyst", RiskDirection.INCREASING, 0.8, EvidenceType.AUDITED_FILING)

    agents = [
        FakeAgent("filing_analyst", signal=filing_signal),
        FakeAgent("earnings_analyst", signal=None),  # no transcript -> abstains
    ]

    result = await _run(agents)

    assert len(result["signals"]) == 1
    assert result["signals"][0].agent_id == "filing_analyst"

    assessment = result["assessment"]
    assert len(assessment.agent_signals) == 1
    assert assessment.resolution_method == "weighted_average"


@pytest.mark.asyncio
async def test_all_agents_abstain_yields_no_assessment_possible():
    agents = [
        FakeAgent("filing_analyst", signal=None),
        FakeAgent("news_sentinel", signal=None),
        FakeAgent("macro_monitor", signal=None),
        FakeAgent("earnings_analyst", signal=None),
    ]

    result = await _run(agents)

    assert result["signals"] == []

    assessment = result["assessment"]
    assert assessment is not None
    assert assessment.resolution_method == "no_signals"
    assert assessment.uncertainty_flag is True
    assert assessment.agent_signals == []


@pytest.mark.asyncio
async def test_as_of_is_passed_through_to_each_agent(make_signal):
    filing_signal = make_signal("filing_analyst", RiskDirection.INCREASING, 0.8, EvidenceType.AUDITED_FILING)
    agents = [FakeAgent("filing_analyst", signal=filing_signal)]

    await _run(agents, as_of="2024-01-15")

    assert agents[0].received_as_of == ["2024-01-15"]


@pytest.mark.asyncio
async def test_as_of_defaults_to_none_when_omitted_from_state(make_signal):
    filing_signal = make_signal("filing_analyst", RiskDirection.INCREASING, 0.8, EvidenceType.AUDITED_FILING)
    agent = FakeAgent("filing_analyst", signal=filing_signal)

    graph = build_graph([agent])
    await graph.ainvoke({"ticker": "ACME", "signals": [], "assessment": None})

    assert agent.received_as_of == [None]


@pytest.mark.asyncio
async def test_agent_nodes_run_in_parallel_not_sequentially():
    delay = 0.2
    agents = [FakeAgent(f"agent_{i}", signal=None, delay=delay) for i in range(4)]

    start = time.monotonic()
    await _run(agents)
    elapsed = time.monotonic() - start

    # If nodes ran sequentially this would take >= 4 * delay (0.8s).
    # Running in parallel, it should take roughly one delay.
    assert elapsed < delay * 2
