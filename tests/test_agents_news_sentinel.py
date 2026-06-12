import pytest

from mars.agents import news_sentinel
from mars.agents.news_sentinel import NewsSentinel
from mars.ingestion.cache import Cache
from mars.ingestion.news import NewsArticle
from mars.schemas.core import EvidenceType
from tests.conftest import FakeProvider


@pytest.fixture
def cache(tmp_path):
    return Cache(tmp_path / "cache.db")


def _article(source, title="Some headline"):
    return NewsArticle(
        title=title, snippet="snippet text", source=source, published="2024-01-01T00:00:00Z", url="https://example.com"
    )


@pytest.mark.asyncio
async def test_analyze_returns_none_for_no_news(monkeypatch, cache, make_draft):
    async def fake_fetch_news(client, ticker, company_name, cache, as_of=None):
        return []

    monkeypatch.setattr(news_sentinel.news, "fetch_news", fake_fetch_news)

    agent = NewsSentinel(FakeProvider(make_draft()), cache)

    assert await agent.fetch("AAPL") == []
    assert await agent.analyze("AAPL") is None


@pytest.mark.asyncio
async def test_evidence_type_hard_news_when_majority_hard_sources(cache, make_draft):
    agent = NewsSentinel(FakeProvider(make_draft()), cache)

    articles = [_article("Reuters"), _article("Bloomberg"), _article("Some Random Blog")]

    assert agent.evidence_type(articles) == EvidenceType.HARD_NEWS


@pytest.mark.asyncio
async def test_evidence_type_soft_news_when_majority_soft_sources(cache, make_draft):
    agent = NewsSentinel(FakeProvider(make_draft()), cache)

    articles = [_article("Some Random Blog"), _article("Motley Fool"), _article("Reuters")]

    assert agent.evidence_type(articles) == EvidenceType.SOFT_NEWS


@pytest.mark.asyncio
async def test_analyze_produces_signal_from_articles(monkeypatch, cache, make_draft):
    articles = [_article("Reuters", title="Company beats earnings expectations")]

    async def fake_fetch_news(client, ticker, company_name, cache, as_of=None):
        return articles

    monkeypatch.setattr(news_sentinel.news, "fetch_news", fake_fetch_news)

    agent = NewsSentinel(FakeProvider(make_draft()), cache)
    signal = await agent.analyze("AAPL")

    assert signal is not None
    assert signal.agent_id == "news_sentinel"
    assert signal.evidence_type == EvidenceType.HARD_NEWS

    context = agent.build_context("AAPL", articles)
    assert "Company beats earnings expectations" in context
    assert "Reuters" in context
