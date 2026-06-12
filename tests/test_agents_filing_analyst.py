import pytest

from mars.agents import filing_analyst
from mars.agents.filing_analyst import FilingAnalyst
from mars.ingestion.cache import Cache
from mars.ingestion.edgar import Filing
from mars.schemas.core import EvidenceType, RiskDirection
from tests.conftest import FakeProvider


@pytest.fixture
def cache(tmp_path):
    return Cache(tmp_path / "cache.db")


def _filing(form_type, filing_date, risk_factors="", mda=""):
    evidence_type = filing_analyst.edgar.FORM_EVIDENCE_TYPES[form_type]
    return Filing(
        ticker="AAPL",
        cik="0000320193",
        form_type=form_type,
        evidence_type=evidence_type,
        filing_date=filing_date,
        accession_number="0000320193-23-000106",
        risk_factors=risk_factors,
        mda=mda,
        source_url="https://example.com/doc.htm",
    )


@pytest.mark.asyncio
async def test_fetch_picks_most_recent_filing_with_content(monkeypatch, cache, make_draft):
    ten_k = _filing("10-K", "2023-11-03", risk_factors="10-K risk factors", mda="10-K mda")
    ten_q = _filing("10-Q", "2024-02-01", risk_factors="10-Q risk factors", mda="")

    async def fake_fetch_filings(client, ticker, cache, as_of=None):
        return {"10-K": ten_k, "10-Q": ten_q}

    monkeypatch.setattr(filing_analyst.edgar, "fetch_filings", fake_fetch_filings)

    agent = FilingAnalyst(FakeProvider(make_draft()), cache)
    filing = await agent.fetch("AAPL")

    assert filing is ten_q  # later filing_date wins


@pytest.mark.asyncio
async def test_fetch_returns_none_when_no_filing_has_content(monkeypatch, cache, make_draft):
    ten_k = _filing("10-K", "2023-11-03")
    ten_q = _filing("10-Q", "2024-02-01")

    async def fake_fetch_filings(client, ticker, cache, as_of=None):
        return {"10-K": ten_k, "10-Q": None}

    monkeypatch.setattr(filing_analyst.edgar, "fetch_filings", fake_fetch_filings)

    agent = FilingAnalyst(FakeProvider(make_draft()), cache)

    assert await agent.fetch("AAPL") is None
    assert await agent.analyze("AAPL") is None


@pytest.mark.asyncio
async def test_analyze_handles_10q_with_empty_mda(monkeypatch, cache, make_draft):
    ten_q = _filing("10-Q", "2024-02-01", risk_factors="Our 10-Q risk factors text", mda="")

    async def fake_fetch_filings(client, ticker, cache, as_of=None):
        return {"10-K": None, "10-Q": ten_q}

    monkeypatch.setattr(filing_analyst.edgar, "fetch_filings", fake_fetch_filings)

    draft = make_draft(risk_direction=RiskDirection.INCREASING)
    agent = FilingAnalyst(FakeProvider(draft), cache)

    signal = await agent.analyze("AAPL")

    assert signal is not None
    assert signal.evidence_type == EvidenceType.UNAUDITED_FILING

    context = agent.build_context("AAPL", ten_q)
    assert "Our 10-Q risk factors text" in context
    assert "Item 7" not in context


@pytest.mark.asyncio
async def test_evidence_type_matches_filing_form_type(cache, make_draft):
    agent = FilingAnalyst(FakeProvider(make_draft()), cache)

    ten_k = _filing("10-K", "2023-11-03", risk_factors="risk")
    assert agent.evidence_type(ten_k) == EvidenceType.AUDITED_FILING

    ten_q = _filing("10-Q", "2024-02-01", risk_factors="risk")
    assert agent.evidence_type(ten_q) == EvidenceType.UNAUDITED_FILING
