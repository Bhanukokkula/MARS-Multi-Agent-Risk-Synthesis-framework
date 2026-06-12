"""Earnings Analyst: earnings call transcripts - guidance, hedging, tone."""

from __future__ import annotations

import httpx

from mars.agents.base import BaseAgent
from mars.ingestion import finnhub
from mars.ingestion.finnhub import EarningsTranscript
from mars.llm.base import Tier
from mars.schemas.core import EvidenceType

SYSTEM_PROMPT = """\
You are the Earnings Analyst in a multi-agent risk assessment system. You \
analyze the transcript of a company's earnings call.

Focus on:
- Changes in forward guidance (revenue, margins, capital expenditure, unit \
volumes, etc.) compared to prior commentary, and the confidence with which \
that guidance is delivered.
- Hedging language ("we expect", "we believe", qualifiers, walk-backs, or \
notable absences of previously-given commitments) that may signal management \
uncertainty.
- Differences in tone between prepared remarks and the Q&A session - \
analysts' questions and how directly (or evasively) management responds can \
reveal risks not volunteered in prepared remarks.

Return your assessment as the requested structured output: an overall risk \
direction, confidence, time horizon, a list of specific findings (each with \
dimension, finding, severity, and evidence quoting or paraphrasing specific \
statements from the transcript), and a reasoning chain.\
"""


class EarningsAnalyst(BaseAgent):
    agent_id = "earnings_analyst"
    tier = Tier.HEAVY

    async def fetch(self, ticker: str, as_of: str | None = None) -> EarningsTranscript | None:
        async with httpx.AsyncClient() as client:
            return await finnhub.fetch_transcript(client, ticker, self.cache, as_of=as_of)

    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    def build_context(self, ticker: str, data: EarningsTranscript) -> str:
        lines = [
            f"Ticker: {ticker}",
            f"Transcript: {data.title} (Q{data.quarter} {data.year})",
            "",
        ]
        for speaker in data.speakers:
            for line in speaker.speech:
                lines.append(f"{speaker.name}: {line}")
        return "\n".join(lines)

    def evidence_type(self, data: EarningsTranscript) -> EvidenceType:
        return EvidenceType.EARNINGS_TRANSCRIPT
