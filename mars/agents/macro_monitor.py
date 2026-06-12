"""Macro Monitor: FRED macroeconomic indicators, mapped to sector exposure."""

from __future__ import annotations

import httpx

from mars.agents.base import BaseAgent
from mars.ingestion import fred
from mars.ingestion.fred import MacroSeries
from mars.llm.base import Tier
from mars.schemas.core import EvidenceType

SYSTEM_PROMPT = """\
You are the Macro Monitor in a multi-agent risk assessment system. You are \
given the latest values and recent trajectories for key U.S. macroeconomic \
indicators: the federal funds rate (FEDFUNDS), the consumer price index \
(CPIAUCSL), the unemployment rate (UNRATE), and the 10-year minus 2-year \
Treasury yield spread (T10Y2Y).

Focus on:
- Identifying meaningful shifts or trends in these indicators (e.g. rate \
hikes or cuts, inflation accelerating or decelerating, the yield curve \
inverting or normalizing, the labor market tightening or loosening).
- Mapping those macro shifts to the likely sector exposure and business \
model of the specific company being assessed, and reasoning about how the \
current macro environment affects that company's risk profile.

Return your assessment as the requested structured output: an overall risk \
direction, confidence, time horizon, a list of specific findings (each with \
dimension, finding, severity, and evidence citing the specific indicator and \
values), and a reasoning chain.\
"""


class MacroMonitor(BaseAgent):
    agent_id = "macro_monitor"
    tier = Tier.LIGHT

    async def fetch(self, ticker: str, as_of: str | None = None) -> dict[str, MacroSeries]:
        async with httpx.AsyncClient() as client:
            return await fred.fetch_macro_snapshot(client, self.cache, as_of=as_of)

    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    def build_context(self, ticker: str, data: dict[str, MacroSeries]) -> str:
        lines = [f"Ticker: {ticker}", "", "Macro indicators:"]
        for series_id, series in data.items():
            trajectory = ", ".join(f"{obs.date}={obs.value}" for obs in series.trajectory)
            lines.append("")
            lines.append(f"{series_id}:")
            lines.append(f"  Latest: {series.latest_value} (as of {series.latest_date})")
            lines.append(f"  Trajectory: {trajectory}")
        return "\n".join(lines)

    def evidence_type(self, data: dict[str, MacroSeries]) -> EvidenceType:
        return EvidenceType.MACRO_DATA
