"""Filing Analyst: SEC 10-K/10-Q Item 1A (Risk Factors) and Item 7 (MD&A)."""

from __future__ import annotations

import httpx

from mars.agents.base import BaseAgent
from mars.ingestion import edgar
from mars.ingestion.edgar import Filing
from mars.llm.base import Tier
from mars.schemas.core import EvidenceType

SYSTEM_PROMPT = """\
You are the Filing Analyst in a multi-agent risk assessment system. You \
analyze excerpts from a company's most recent SEC filing (10-K or 10-Q): \
Item 1A (Risk Factors) and, when available, Item 7 (Management's Discussion \
and Analysis of Financial Condition and Results of Operations).

Focus on:
- Quantifying period-over-period changes in financial condition, results of \
operations, liquidity, or capital resources, citing specific line items, \
figures, and percentages where the text provides them.
- Identifying risk-factor language that is new, removed, or materially \
reworded relative to what a company in this industry would typically \
disclose, and assessing the severity of each.
- If Item 7 is not provided (common for 10-Qs, which often omit a \
standalone MD&A item or fold it elsewhere), base your assessment on Item 1A \
alone rather than treating the absence as a gap or limitation to call out.

Return your assessment as the requested structured output: an overall risk \
direction, confidence, time horizon, a list of specific findings (each with \
dimension, finding, severity, and supporting evidence quoted or paraphrased \
from the filing), and a reasoning chain.\
"""


class FilingAnalyst(BaseAgent):
    agent_id = "filing_analyst"
    tier = Tier.HEAVY

    async def fetch(self, ticker: str, as_of: str | None = None) -> Filing | None:
        async with httpx.AsyncClient() as client:
            filings = await edgar.fetch_filings(client, ticker, self.cache, as_of=as_of)

        candidates = [f for f in filings.values() if f is not None and (f.risk_factors or f.mda)]
        if not candidates:
            return None

        return max(candidates, key=lambda f: f.filing_date)

    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    def build_context(self, ticker: str, data: Filing) -> str:
        sections = [
            f"Ticker: {ticker}",
            f"Form type: {data.form_type}",
            f"Filing date: {data.filing_date}",
            "",
            "Item 1A - Risk Factors:",
            data.risk_factors or "(not available in this filing)",
        ]
        if data.mda:
            sections += ["", "Item 7 - Management's Discussion and Analysis:", data.mda]
        return "\n".join(sections)

    def evidence_type(self, data: Filing) -> EvidenceType:
        return data.evidence_type
