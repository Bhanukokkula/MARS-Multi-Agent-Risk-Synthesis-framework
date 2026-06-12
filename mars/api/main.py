"""FastAPI app exposing MARS risk assessments.

POST /assess runs a fresh multi-agent assessment for a ticker, persists it,
ingests its evidence into the RAG store, and returns it. GET /assess/{ticker}
returns the most recently persisted assessment for a ticker.

This module is presentation-only: it reuses `run_mars`, `AssessmentStore`,
and `ingest_run_evidence` as-is and does not change agent, graph, resolution,
storage, or RAG logic.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from mars.agents.earnings_analyst import EarningsAnalyst
from mars.agents.filing_analyst import FilingAnalyst
from mars.agents.macro_monitor import MacroMonitor
from mars.agents.news_sentinel import NewsSentinel
from mars.ingestion.cache import Cache
from mars.llm.factory import get_provider
from mars.orchestrator.graph import run_mars
from mars.rag.store import EvidenceStore, ingest_run_evidence
from mars.schemas.core import RiskAssessment
from mars.storage.db import AssessmentStore

app = FastAPI(title="MARS", description="Multi-Agent Risk Synthesis")


class AssessRequest(BaseModel):
    ticker: str


def _default_agents(provider, cache):
    return [
        FilingAnalyst(provider, cache),
        NewsSentinel(provider, cache),
        MacroMonitor(provider, cache),
        EarningsAnalyst(provider, cache),
    ]


@app.post("/assess", response_model=RiskAssessment)
async def assess(request: AssessRequest) -> RiskAssessment:
    """Run a fresh assessment, persist it, and ingest its evidence for RAG."""
    ticker = request.ticker.strip().upper()
    provider = get_provider()
    cache = Cache()

    assessment = await run_mars(ticker, provider=provider, cache=cache)

    AssessmentStore().save_assessment(assessment)

    agents = _default_agents(provider, cache)
    await ingest_run_evidence(agents, ticker, EvidenceStore())

    return assessment


@app.get("/assess/{ticker}", response_model=RiskAssessment)
def get_assessment(ticker: str) -> RiskAssessment:
    """Return the most recently persisted assessment for `ticker`."""
    ticker = ticker.strip().upper()
    assessment = AssessmentStore().latest(ticker)
    if assessment is None:
        raise HTTPException(status_code=404, detail=f"No assessment found for {ticker}")
    return assessment
