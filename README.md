# MARS — Multi-Agent Risk Synthesis

MARS estimates whether a public company's credit/operational risk is
**increasing**, **decreasing**, or **stable**, by running several specialist
LLM agents over independent evidence sources in parallel and reconciling
their signals through a deterministic, evidence-weighted resolution engine.

Given a ticker (and optionally an `as_of` date), MARS produces a
`RiskAssessment`: a composite score and direction, a composite confidence,
a step-by-step reasoning chain, every agent's underlying signal and
findings, and any dissenting views.

## How it works

```
                 ┌────────────────┐
   ticker ──────▶│   LangGraph     │
   as_of         │   fan-out       │
                 └────────┬────────┘
                           │
        ┌──────────┬───────┴───────┬──────────┐
        ▼          ▼               ▼          ▼
 FilingAnalyst NewsSentinel   MacroMonitor EarningsAnalyst
  (SEC 10-K/    (recent news)  (FRED macro  (earnings call
   10-Q)                        indicators)  transcripts)
        │          │               │          │
        └──────────┴───────┬───────┴──────────┘
                            ▼
                  resolve_signals()
              (evidence-weighted synthesis,
               conflict handling, dissent)
                            │
                            ▼
                     RiskAssessment
```

- **Specialist agents** (`mars/agents/`) each fetch their own domain
  evidence and ask an LLM to fill a structured `AgentSignalDraft`
  (direction, confidence, time horizon, findings, reasoning). An agent that
  can't find usable evidence **abstains** (returns `None`) rather than
  guessing or crashing the run.
- **Resolution engine** (`mars/orchestrator/resolution_protocol.py`) is a
  pure function with no LLM calls: it combines signals into a composite
  score weighted by each signal's confidence and its evidence type's
  reliability (audited filings > macro data > unaudited filings > earnings
  transcripts > hard news > soft news), detects conflicts between
  increasing/decreasing signals, prioritizes quantitative evidence when
  agents disagree, and records dissenting agents.
- **Orchestration** (`mars/orchestrator/graph.py`) is a LangGraph that fans
  out to all agents in parallel and fans in to synthesis.
- **`as_of`** plumbing runs through ingestion, agents, and the orchestrator
  so a run only uses data available on or before a given date — required for
  honest backtesting (see [Evaluation](#evaluation)).

## Project layout

```
mars/
  agents/        FilingAnalyst, NewsSentinel, MacroMonitor, EarningsAnalyst
  ingestion/     EDGAR, FRED, NewsAPI, Finnhub clients + SQLite cache
  llm/           Provider abstraction (Gemini live, Claude), retry, factory
  orchestrator/  LangGraph wiring + resolution engine
  schemas/       Shared Pydantic data contracts (AgentSignal, RiskAssessment, ...)
  storage/       SQLite persistence of past assessments
  rag/           ChromaDB evidence store (local embeddings) for traceability
  api/           FastAPI service (POST /assess, GET /assess/{ticker})
app.py           Streamlit UI (talks to the FastAPI service)
eval/            Backtest harness, metrics, ablation, labeled events
tests/           Unit + integration tests
```

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,llm,orchestration,ingestion,storage,api]"
```

Create a `.env` file in the project root with:

```bash
# LLM provider (defaults to "gemini"; "claude" also supported)
LLM_PROVIDER=gemini
GEMINI_API_KEY=...
# ANTHROPIC_API_KEY=...        # only needed if LLM_PROVIDER=claude

# Ingestion sources
FRED_API_KEY=...               # https://fred.stlouisfed.org/docs/api/api_key.html
NEWSAPI_KEY=...                 # https://newsapi.org
FINNHUB_API_KEY=...             # https://finnhub.io
EDGAR_USER_AGENT="YourApp you@example.com"   # required by SEC EDGAR

# Optional overrides (defaults shown)
# CACHE_DB_PATH=data/cache.db
# MARS_DB_PATH=data/mars.db
# CHROMA_DB_PATH=data/chroma
# MARS_API_URL=http://localhost:8000   # used by the Streamlit UI
```

## Running MARS

**As a library:**

```python
import asyncio
from mars.orchestrator.graph import run_mars

assessment = asyncio.run(run_mars("AAPL"))
print(assessment.risk_direction, assessment.composite_score)
```

**As a service + UI:**

```bash
uvicorn mars.api.main:app --reload
streamlit run app.py
```

`POST /assess` runs a fresh assessment for a ticker, persists it to SQLite,
and ingests its evidence into the RAG store. `GET /assess/{ticker}` returns
the most recently persisted assessment.

## Evaluation

`eval/` is a backtesting harness that runs MARS *as of* historical dates and
scores its predicted direction against independently verified outcomes:

```bash
python -m eval.backtest                       # uses eval/events.json
python -m eval.backtest --events path/to.json # run against a custom event set
```

This reports directional accuracy, a confusion matrix, per-direction
precision/recall/support, confidence calibration, and an ablation comparing
full MARS against single agents and a naive unweighted average.

`eval/events.json` contains 20 independently-verified real events (companies
whose risk direction over a window is a matter of public record — bankruptcies,
turnarounds, going-concern filings, and calm baseline periods). Its `notes`
field documents known coverage caveats with the current free-tier API plans
(e.g. NewsSentinel and EarningsAnalyst abstain on this historical dataset).

**Note:** the Gemini free tier caps `generate_content` at 20 requests/day,
and a full MARS run uses ~4 (one per agent) — so a full 20-event backtest
needs ~80 requests. Run a subset at a time, or use a paid plan / a different
`LLM_PROVIDER`.

## Testing

```bash
python -m pytest -q
```
