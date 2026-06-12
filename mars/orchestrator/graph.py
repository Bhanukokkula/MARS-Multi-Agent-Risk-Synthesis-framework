"""LangGraph orchestration: parallel agent fan-out -> evidence-weighted synthesis.

START fans out to one node per specialist agent, which run concurrently. Each
agent node contributes at most one AgentSignal (or none, if its agent has no
usable evidence - graceful degradation). All branches fan in to a synthesis
node that calls `resolve_signals` to produce the final RiskAssessment.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from mars.agents.base import BaseAgent
from mars.agents.earnings_analyst import EarningsAnalyst
from mars.agents.filing_analyst import FilingAnalyst
from mars.agents.macro_monitor import MacroMonitor
from mars.agents.news_sentinel import NewsSentinel
from mars.ingestion.cache import Cache
from mars.llm.base import LLMProvider
from mars.llm.factory import get_provider
from mars.orchestrator.resolution_protocol import resolve_signals
from mars.schemas.core import AgentSignal, RiskAssessment


class MARSState(TypedDict):
    ticker: str
    as_of: str | None
    signals: Annotated[list[AgentSignal], operator.add]
    assessment: RiskAssessment | None


def _agent_node(agent: BaseAgent):
    """Build a graph node that runs `agent.analyze` and contributes its signal.

    If the agent abstains (returns None - no usable evidence), the node
    contributes no signal: it must not append None and must not raise.
    """

    async def node(state: MARSState) -> dict:
        signal = await agent.analyze(state["ticker"], as_of=state.get("as_of"))
        return {"signals": [signal] if signal is not None else []}

    return node


async def _synthesis_node(state: MARSState) -> dict:
    """Reconcile whatever signals were produced (possibly zero) into an assessment.

    `resolve_signals` already handles an empty signal list by returning a
    clear, uncertain "no_signals" assessment rather than raising, so a fully
    abstaining agent set still produces a usable result.
    """
    assessment = resolve_signals(state["signals"], state["ticker"])
    return {"assessment": assessment}


def build_graph(agents: list[BaseAgent]):
    """Build the MARS graph: agents fan out from START, fan in to synthesis."""
    graph = StateGraph(MARSState)

    graph.add_node("synthesis", _synthesis_node)
    for agent in agents:
        graph.add_node(agent.agent_id, _agent_node(agent))
        graph.add_edge(START, agent.agent_id)
        graph.add_edge(agent.agent_id, "synthesis")

    graph.add_edge("synthesis", END)
    return graph.compile()


def _build_default_agents(provider: LLMProvider, cache: Cache) -> list[BaseAgent]:
    return [
        FilingAnalyst(provider, cache),
        NewsSentinel(provider, cache),
        MacroMonitor(provider, cache),
        EarningsAnalyst(provider, cache),
    ]


async def run_mars(
    ticker: str,
    provider: LLMProvider | None = None,
    cache: Cache | None = None,
    as_of: str | None = None,
) -> RiskAssessment:
    """Run all specialist agents in parallel and synthesize a RiskAssessment for `ticker`.

    If `as_of` (an ISO date) is given, agents only use data available on or
    before that date - enforcing as-of discipline for backtests.
    """
    provider = provider or get_provider()
    cache = cache or Cache()

    agents = _build_default_agents(provider, cache)
    graph = build_graph(agents)

    result = await graph.ainvoke(
        {"ticker": ticker, "as_of": as_of, "signals": [], "assessment": None}
    )
    return result["assessment"]
