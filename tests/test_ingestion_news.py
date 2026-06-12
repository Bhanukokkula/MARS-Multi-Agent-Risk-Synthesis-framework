import httpx
import pytest

from mars.ingestion import news
from mars.ingestion.cache import Cache

ARTICLES_RESPONSE = {
    "status": "ok",
    "totalResults": 2,
    "articles": [
        {
            "source": {"id": None, "name": "Reuters"},
            "title": "Apple unveils new product line",
            "description": "Apple Inc announced a new lineup today.",
            "url": "https://example.com/apple-1",
            "publishedAt": "2024-01-02T12:00:00Z",
        },
        {
            "source": {"id": None, "name": "Bloomberg"},
            "title": "Apple supply chain update",
            "description": None,
            "url": "https://example.com/apple-2",
            "publishedAt": "2024-01-01T08:00:00Z",
        },
    ],
}


@pytest.fixture
def cache(tmp_path):
    return Cache(tmp_path / "cache.db")


def _make_client(monkeypatch, counts=None):
    monkeypatch.setenv("NEWSAPI_KEY", "test-key")
    counts = counts if counts is not None else {"calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        counts["calls"] += 1
        return httpx.Response(200, json=ARTICLES_RESPONSE)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler)), counts


@pytest.mark.asyncio
async def test_fetch_news_returns_articles(monkeypatch, cache):
    client, _ = _make_client(monkeypatch)

    articles = await news.fetch_news(client, "AAPL", "Apple", cache)

    assert len(articles) == 2
    assert articles[0].title == "Apple unveils new product line"
    assert articles[0].source == "Reuters"
    assert articles[0].snippet == "Apple Inc announced a new lineup today."
    # Missing description becomes an empty snippet rather than None.
    assert articles[1].snippet == ""


@pytest.mark.asyncio
async def test_fetch_news_uses_cache_on_second_call(monkeypatch, cache):
    client, counts = _make_client(monkeypatch)

    await news.fetch_news(client, "AAPL", "Apple", cache)
    await news.fetch_news(client, "AAPL", "Apple", cache)

    assert counts["calls"] == 1


@pytest.mark.asyncio
async def test_fetch_news_uses_as_of_as_to_date(monkeypatch, cache):
    monkeypatch.setenv("NEWSAPI_KEY", "test-key")
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["from"] = request.url.params["from"]
        seen["to"] = request.url.params["to"]
        return httpx.Response(200, json=ARTICLES_RESPONSE)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    await news.fetch_news(client, "AAPL", "Apple", cache, as_of="2024-01-10")

    assert seen["to"] == "2024-01-10"
    assert seen["from"] == "2024-01-03"  # default 7-day lookback


@pytest.mark.asyncio
async def test_fetch_news_caches_separately_per_as_of(monkeypatch, cache):
    client, counts = _make_client(monkeypatch)

    await news.fetch_news(client, "AAPL", "Apple", cache, as_of="2024-01-10")
    await news.fetch_news(client, "AAPL", "Apple", cache, as_of="2024-02-10")
    await news.fetch_news(client, "AAPL", "Apple", cache, as_of="2024-01-10")  # cached, no new call

    assert counts["calls"] == 2


@pytest.mark.asyncio
async def test_fetch_news_requires_api_key(monkeypatch, cache):
    monkeypatch.delenv("NEWSAPI_KEY", raising=False)
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=ARTICLES_RESPONSE)))

    with pytest.raises(ValueError):
        await news.fetch_news(client, "AAPL", "Apple", cache)
