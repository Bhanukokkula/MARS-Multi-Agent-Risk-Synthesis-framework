import pytest

from mars.agents import macro_monitor
from mars.agents.macro_monitor import MacroMonitor
from mars.ingestion.cache import Cache
from mars.ingestion.fred import MacroObservation, MacroSeries
from mars.schemas.core import EvidenceType
from tests.conftest import FakeProvider


@pytest.fixture
def cache(tmp_path):
    return Cache(tmp_path / "cache.db")


def _series(series_id, latest_value, latest_date):
    return MacroSeries(
        series_id=series_id,
        latest_value=latest_value,
        latest_date=latest_date,
        trajectory=[MacroObservation(date=latest_date, value=latest_value)],
    )


@pytest.mark.asyncio
async def test_analyze_returns_none_for_empty_snapshot(monkeypatch, cache, make_draft):
    async def fake_fetch_macro_snapshot(client, cache, as_of=None):
        return {}

    monkeypatch.setattr(macro_monitor.fred, "fetch_macro_snapshot", fake_fetch_macro_snapshot)

    agent = MacroMonitor(FakeProvider(make_draft()), cache)

    assert await agent.fetch("AAPL") == {}
    assert await agent.analyze("AAPL") is None


@pytest.mark.asyncio
async def test_evidence_type_is_macro_data(cache, make_draft):
    agent = MacroMonitor(FakeProvider(make_draft()), cache)

    snapshot = {"FEDFUNDS": _series("FEDFUNDS", 5.33, "2024-01-01")}

    assert agent.evidence_type(snapshot) == EvidenceType.MACRO_DATA


@pytest.mark.asyncio
async def test_analyze_produces_signal_from_snapshot(monkeypatch, cache, make_draft):
    snapshot = {
        "FEDFUNDS": _series("FEDFUNDS", 5.33, "2024-01-01"),
        "UNRATE": _series("UNRATE", 4.1, "2024-01-01"),
    }

    async def fake_fetch_macro_snapshot(client, cache, as_of=None):
        return snapshot

    monkeypatch.setattr(macro_monitor.fred, "fetch_macro_snapshot", fake_fetch_macro_snapshot)

    agent = MacroMonitor(FakeProvider(make_draft()), cache)
    signal = await agent.analyze("AAPL")

    assert signal is not None
    assert signal.agent_id == "macro_monitor"
    assert signal.evidence_type == EvidenceType.MACRO_DATA

    context = agent.build_context("AAPL", snapshot)
    assert "FEDFUNDS" in context
    assert "5.33" in context
    assert "UNRATE" in context
