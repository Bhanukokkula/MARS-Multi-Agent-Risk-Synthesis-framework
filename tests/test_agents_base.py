import httpx
import pytest

from mars.agents.base import BaseAgent
from mars.ingestion.cache import Cache
from mars.llm.base import Tier
from mars.schemas.core import AgentSignal, EvidenceType, RiskDirection
from tests.conftest import FakeProvider


class FakeAgent(BaseAgent):
    agent_id = "fake_agent"
    tier = Tier.LIGHT

    def __init__(self, provider, cache, fetch_result, evidence_type=EvidenceType.SOFT_NEWS, fetch_error=None):
        super().__init__(provider, cache)
        self._fetch_result = fetch_result
        self._evidence_type = evidence_type
        self._fetch_error = fetch_error

    async def fetch(self, ticker, as_of=None):
        if self._fetch_error is not None:
            raise self._fetch_error
        return self._fetch_result

    def system_prompt(self):
        return "fake system prompt"

    def build_context(self, ticker, data):
        return f"context for {ticker}: {data}"

    def evidence_type(self, data):
        return self._evidence_type


@pytest.fixture
def cache(tmp_path):
    return Cache(tmp_path / "cache.db")


@pytest.mark.asyncio
async def test_analyze_returns_none_when_fetch_returns_none(cache, make_draft):
    provider = FakeProvider(make_draft())
    agent = FakeAgent(provider, cache, fetch_result=None)

    signal = await agent.analyze("ACME")

    assert signal is None
    assert provider.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        ValueError("No CIK found for ticker 'ALPHABET'"),
        httpx.ConnectError("connection refused"),
    ],
)
async def test_analyze_returns_none_when_fetch_raises_data_unavailable_error(cache, make_draft, error):
    provider = FakeProvider(make_draft())
    agent = FakeAgent(provider, cache, fetch_result=None, fetch_error=error)

    signal = await agent.analyze("ACME")

    assert signal is None
    assert provider.calls == []


@pytest.mark.asyncio
async def test_analyze_returns_none_when_fetch_returns_empty_container(cache, make_draft):
    provider = FakeProvider(make_draft())
    agent = FakeAgent(provider, cache, fetch_result=[])

    signal = await agent.analyze("ACME")

    assert signal is None
    assert provider.calls == []


@pytest.mark.asyncio
async def test_analyze_wraps_draft_into_agent_signal(cache, make_draft):
    draft = make_draft(risk_direction=RiskDirection.INCREASING, confidence=0.75)
    provider = FakeProvider(draft)
    agent = FakeAgent(provider, cache, fetch_result="some data", evidence_type=EvidenceType.HARD_NEWS)

    signal = await agent.analyze("ACME")

    assert isinstance(signal, AgentSignal)
    assert signal.agent_id == "fake_agent"
    assert signal.ticker == "ACME"
    assert signal.evidence_type == EvidenceType.HARD_NEWS
    assert signal.risk_direction == RiskDirection.INCREASING
    assert signal.confidence == 0.75
    assert signal.findings == draft.findings
    assert signal.reasoning_chain == draft.reasoning_chain
    assert signal.timestamp is not None

    # provider was called with the agent's system prompt and rendered context
    assert len(provider.calls) == 1
    system, user, schema, tier = provider.calls[0]
    assert system == "fake system prompt"
    assert user == "context for ACME: some data"
    assert tier == Tier.LIGHT
