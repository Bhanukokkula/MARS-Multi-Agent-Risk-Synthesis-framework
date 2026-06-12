"""NewsAPI ingestion: company + ticker news over a lookback window."""

from __future__ import annotations

from datetime import date, timedelta

import httpx
from pydantic import BaseModel

from mars.config.settings import get_env
from mars.ingestion.cache import Cache, make_key

EVERYTHING_URL = "https://newsapi.org/v2/everything"
DEFAULT_LOOKBACK_DAYS = 7
PAGE_SIZE = 20


class NewsArticle(BaseModel):
    title: str
    snippet: str
    source: str
    published: str
    url: str


class NewsResult(BaseModel):
    articles: list[NewsArticle]


async def fetch_news(
    client: httpx.AsyncClient,
    ticker: str,
    company_name: str,
    cache: Cache,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    as_of: str | None = None,
) -> list[NewsArticle]:
    """Fetch news mentioning `company_name` or `ticker` in the `lookback_days` before `as_of`.

    `as_of` (an ISO date) defaults to today. Only articles published on or
    before `as_of` are requested, enforcing as-of discipline for backtests.

    Note: NewsAPI's free tier only serves articles from roughly the past
    month, so `as_of` dates further back than that will return no articles.
    """
    to_date = date.fromisoformat(as_of) if as_of else date.today()
    key = make_key("news", ticker, to_date.isoformat(), f"lookback_{lookback_days}")

    cached = cache.get(key)
    if cached is not None:
        return NewsResult.model_validate_json(cached).articles

    api_key = get_env("NEWSAPI_KEY")
    if not api_key:
        raise ValueError("NEWSAPI_KEY is not set")

    from_date = to_date - timedelta(days=lookback_days)
    resp = await client.get(
        EVERYTHING_URL,
        params={
            "q": f'"{company_name}" OR {ticker}',
            "from": from_date.isoformat(),
            "to": to_date.isoformat(),
            "sortBy": "publishedAt",
            "language": "en",
            "pageSize": PAGE_SIZE,
            "apiKey": api_key,
        },
    )
    resp.raise_for_status()
    data = resp.json()

    articles = [
        NewsArticle(
            title=a.get("title") or "",
            snippet=a.get("description") or "",
            source=a["source"]["name"],
            published=a["publishedAt"],
            url=a["url"],
        )
        for a in data.get("articles", [])
    ]

    cache.set(key, NewsResult(articles=articles).model_dump_json())
    return articles
