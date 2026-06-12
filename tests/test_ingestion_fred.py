import httpx
import pytest

from mars.ingestion import fred
from mars.ingestion.cache import Cache

OBSERVATIONS = {
    "observations": [
        {"date": "2024-01-01", "value": "5.33"},
        {"date": "2023-12-01", "value": "."},
        {"date": "2023-11-01", "value": "5.33"},
        {"date": "2023-10-01", "value": "5.25"},
    ]
}


@pytest.fixture
def cache(tmp_path):
    return Cache(tmp_path / "cache.db")


def _make_client(monkeypatch, counts=None):
    monkeypatch.setenv("FRED_API_KEY", "test-key")
    counts = counts if counts is not None else {"calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        counts["calls"] += 1
        assert request.url.params["series_id"] in fred.FRED_SERIES
        return httpx.Response(200, json=OBSERVATIONS)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler)), counts


@pytest.mark.asyncio
async def test_fetch_series_filters_missing_values_and_orders_chronologically(monkeypatch, cache):
    client, _ = _make_client(monkeypatch)

    series = await fred.fetch_series(client, "FEDFUNDS", cache)

    assert series is not None
    assert series.series_id == "FEDFUNDS"
    assert [obs.value for obs in series.trajectory] == [5.25, 5.33, 5.33]
    assert [obs.date for obs in series.trajectory] == ["2023-10-01", "2023-11-01", "2024-01-01"]
    assert series.latest_value == 5.33
    assert series.latest_date == "2024-01-01"


@pytest.mark.asyncio
async def test_fetch_series_uses_cache_on_second_call(monkeypatch, cache):
    client, counts = _make_client(monkeypatch)

    await fred.fetch_series(client, "FEDFUNDS", cache)
    await fred.fetch_series(client, "FEDFUNDS", cache)

    assert counts["calls"] == 1


@pytest.mark.asyncio
async def test_fetch_series_passes_as_of_as_observation_end(monkeypatch, cache):
    monkeypatch.setenv("FRED_API_KEY", "test-key")
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["observation_end"] = request.url.params["observation_end"]
        return httpx.Response(200, json=OBSERVATIONS)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    await fred.fetch_series(client, "FEDFUNDS", cache, as_of="2023-12-01")

    assert seen["observation_end"] == "2023-12-01"


@pytest.mark.asyncio
async def test_fetch_series_caches_separately_per_as_of(monkeypatch, cache):
    client, counts = _make_client(monkeypatch)

    await fred.fetch_series(client, "FEDFUNDS", cache, as_of="2023-12-01")
    await fred.fetch_series(client, "FEDFUNDS", cache, as_of="2024-01-01")
    await fred.fetch_series(client, "FEDFUNDS", cache, as_of="2023-12-01")  # cached, no new call

    assert counts["calls"] == 2


@pytest.mark.asyncio
async def test_fetch_series_requires_api_key(monkeypatch, cache):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=OBSERVATIONS)))

    with pytest.raises(ValueError):
        await fred.fetch_series(client, "FEDFUNDS", cache)


@pytest.mark.asyncio
async def test_fetch_macro_snapshot_covers_all_fixed_series(monkeypatch, cache):
    client, counts = _make_client(monkeypatch)

    snapshot = await fred.fetch_macro_snapshot(client, cache)

    assert set(snapshot) == set(fred.FRED_SERIES)
    assert counts["calls"] == len(fred.FRED_SERIES)
