"""News Sentinel: recent news coverage, classified as predominantly hard or soft."""

from __future__ import annotations

import httpx

from mars.agents.base import BaseAgent
from mars.ingestion import news
from mars.ingestion.news import NewsArticle
from mars.llm.base import Tier
from mars.schemas.core import EvidenceType

SYSTEM_PROMPT = """\
You are the News Sentinel in a multi-agent risk assessment system. You \
analyze a set of recent news articles about a single company.

Focus on:
- Separating hard news (earnings results, regulatory or legal actions, \
M&A, executive changes, credit-rating actions, guidance updates) from soft \
news (opinion, speculation, sentiment-driven commentary, rumor), and \
weighting hard news and credible, established sources more heavily in your \
assessment.
- Flagging shifts in the prevailing narrative - for example a run of \
negative headlines following a period of positive coverage, or vice versa - \
and what that shift implies about emerging risk.

Return your assessment as the requested structured output: an overall risk \
direction, confidence, time horizon, a list of specific findings (each with \
dimension, finding, severity, and evidence drawn from specific articles - \
cite the source and headline), and a reasoning chain.\
"""

# Outlets whose reporting is treated as "hard news" - wire services and
# major financial press, as opposed to opinion/aggregator sites.
_HARD_NEWS_SOURCES = {
    "reuters",
    "bloomberg",
    "associated press",
    "ap news",
    "wall street journal",
    "cnbc",
    "marketwatch",
    "financial times",
    "business wire",
    "pr newswire",
    "barron's",
    "the economist",
    "axios",
}


def _is_hard_source(source: str) -> bool:
    source_lower = source.lower()
    return any(hard in source_lower for hard in _HARD_NEWS_SOURCES)


class NewsSentinel(BaseAgent):
    agent_id = "news_sentinel"
    tier = Tier.LIGHT

    async def fetch(self, ticker: str, as_of: str | None = None) -> list[NewsArticle]:
        async with httpx.AsyncClient() as client:
            return await news.fetch_news(client, ticker, ticker, self.cache, as_of=as_of)

    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    def build_context(self, ticker: str, data: list[NewsArticle]) -> str:
        lines = [f"Ticker: {ticker}", "", f"{len(data)} recent articles:"]
        for article in data:
            lines.append("")
            lines.append(f"Title: {article.title}")
            lines.append(f"Source: {article.source}")
            lines.append(f"Published: {article.published}")
            lines.append(f"Snippet: {article.snippet}")
        return "\n".join(lines)

    def evidence_type(self, data: list[NewsArticle]) -> EvidenceType:
        hard_count = sum(1 for article in data if _is_hard_source(article.source))
        return EvidenceType.HARD_NEWS if hard_count >= len(data) / 2 else EvidenceType.SOFT_NEWS
