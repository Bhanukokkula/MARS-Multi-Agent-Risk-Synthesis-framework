import pytest

from mars.agents import earnings_analyst
from mars.agents.earnings_analyst import EarningsAnalyst
from mars.ingestion.cache import Cache
from mars.ingestion.finnhub import EarningsTranscript, TranscriptSpeech
from mars.schemas.core import EvidenceType
from tests.conftest import FakeProvider


@pytest.fixture
def cache(tmp_path):
    return Cache(tmp_path / "cache.db")


def _transcript():
    return EarningsTranscript(
        ticker="AAPL",
        transcript_id="123",
        title="AAPL Q4 2023 Earnings Call",
        quarter=4,
        year=2023,
        speakers=[
            TranscriptSpeech(name="Operator", speech=["Welcome to the call."]),
            TranscriptSpeech(name="CEO", speech=["Guidance for next quarter is strong."]),
        ],
    )


@pytest.mark.asyncio
async def test_analyze_returns_none_when_no_transcript(monkeypatch, cache, make_draft):
    async def fake_fetch_transcript(client, ticker, cache, quarter=None, year=None, as_of=None):
        return None

    monkeypatch.setattr(earnings_analyst.finnhub, "fetch_transcript", fake_fetch_transcript)

    agent = EarningsAnalyst(FakeProvider(make_draft()), cache)

    assert await agent.fetch("AAPL") is None
    assert await agent.analyze("AAPL") is None


@pytest.mark.asyncio
async def test_evidence_type_is_earnings_transcript(cache, make_draft):
    agent = EarningsAnalyst(FakeProvider(make_draft()), cache)

    assert agent.evidence_type(_transcript()) == EvidenceType.EARNINGS_TRANSCRIPT


@pytest.mark.asyncio
async def test_analyze_produces_signal_from_transcript(monkeypatch, cache, make_draft):
    transcript = _transcript()

    async def fake_fetch_transcript(client, ticker, cache, quarter=None, year=None, as_of=None):
        return transcript

    monkeypatch.setattr(earnings_analyst.finnhub, "fetch_transcript", fake_fetch_transcript)

    agent = EarningsAnalyst(FakeProvider(make_draft()), cache)
    signal = await agent.analyze("AAPL")

    assert signal is not None
    assert signal.agent_id == "earnings_analyst"
    assert signal.evidence_type == EvidenceType.EARNINGS_TRANSCRIPT

    context = agent.build_context("AAPL", transcript)
    assert "Guidance for next quarter is strong." in context
    assert "CEO" in context
