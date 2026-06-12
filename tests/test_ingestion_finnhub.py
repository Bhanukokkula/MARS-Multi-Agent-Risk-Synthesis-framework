import httpx
import pytest

from mars.ingestion import finnhub
from mars.ingestion.cache import Cache

LISTING_RESPONSE = {
    "transcripts": [
        {"id": "123", "title": "AAPL Q4 2023 Earnings Call", "quarter": 4, "year": 2023},
    ]
}

DETAIL_RESPONSE = {
    "id": "123",
    "title": "AAPL Q4 2023 Earnings Call",
    "quarter": 4,
    "year": 2023,
    "transcript": [
        {"name": "Operator", "speech": ["Welcome to the call."]},
        {"name": "CEO", "speech": ["Thanks everyone for joining."]},
    ],
}

LISTING_RESPONSE_MULTI = {
    "transcripts": [
        {"id": "123", "title": "AAPL Q4 2023 Earnings Call", "quarter": 4, "year": 2023, "time": "2023-11-02 21:00:00"},
        {"id": "124", "title": "AAPL Q3 2023 Earnings Call", "quarter": 3, "year": 2023, "time": "2023-08-03 21:00:00"},
    ]
}


@pytest.fixture
def cache(tmp_path):
    return Cache(tmp_path / "cache.db")


def _make_client(monkeypatch, list_response, detail_response, list_status=200, detail_status=200, counts=None):
    monkeypatch.setenv("FINNHUB_API_KEY", "test-key")
    counts = counts if counts is not None else {"list": 0, "detail": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).startswith(finnhub.TRANSCRIPTS_LIST_URL):
            counts["list"] += 1
            return httpx.Response(list_status, json=list_response)
        if str(request.url).startswith(finnhub.TRANSCRIPT_URL):
            counts["detail"] += 1
            return httpx.Response(detail_status, json=detail_response)
        return httpx.Response(404)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler)), counts


@pytest.mark.asyncio
async def test_fetch_latest_transcript_returns_populated_transcript(monkeypatch, cache):
    client, _ = _make_client(monkeypatch, LISTING_RESPONSE, DETAIL_RESPONSE)

    transcript = await finnhub.fetch_transcript(client, "AAPL", cache)

    assert transcript is not None
    assert transcript.transcript_id == "123"
    assert transcript.quarter == 4
    assert transcript.year == 2023
    assert [s.name for s in transcript.speakers] == ["Operator", "CEO"]


@pytest.mark.asyncio
async def test_fetch_latest_transcript_returns_none_for_empty_listing(monkeypatch, cache):
    client, _ = _make_client(monkeypatch, {"transcripts": []}, DETAIL_RESPONSE)

    transcript = await finnhub.fetch_transcript(client, "ZZZZ", cache)

    assert transcript is None


@pytest.mark.asyncio
async def test_fetch_latest_transcript_returns_none_when_listing_endpoint_errors(monkeypatch, cache):
    client, _ = _make_client(monkeypatch, LISTING_RESPONSE, DETAIL_RESPONSE, list_status=403)

    transcript = await finnhub.fetch_transcript(client, "AAPL", cache)

    assert transcript is None


@pytest.mark.asyncio
async def test_fetch_latest_transcript_returns_none_when_detail_endpoint_errors(monkeypatch, cache):
    client, _ = _make_client(monkeypatch, LISTING_RESPONSE, DETAIL_RESPONSE, detail_status=403)

    transcript = await finnhub.fetch_transcript(client, "AAPL", cache)

    assert transcript is None


@pytest.mark.asyncio
async def test_fetch_transcript_returns_none_for_unmatched_quarter(monkeypatch, cache):
    client, _ = _make_client(monkeypatch, LISTING_RESPONSE, DETAIL_RESPONSE)

    transcript = await finnhub.fetch_transcript(client, "AAPL", cache, quarter=1, year=1990)

    assert transcript is None


@pytest.mark.asyncio
async def test_fetch_transcript_as_of_picks_latest_on_or_before(monkeypatch, cache):
    client, _ = _make_client(monkeypatch, LISTING_RESPONSE_MULTI, DETAIL_RESPONSE)

    transcript = await finnhub.fetch_transcript(client, "AAPL", cache, as_of="2023-09-01")

    assert transcript is not None
    assert transcript.transcript_id == "124"


@pytest.mark.asyncio
async def test_fetch_transcript_as_of_returns_none_when_none_qualify(monkeypatch, cache):
    client, _ = _make_client(monkeypatch, LISTING_RESPONSE_MULTI, DETAIL_RESPONSE)

    transcript = await finnhub.fetch_transcript(client, "AAPL", cache, as_of="2023-01-01")

    assert transcript is None


@pytest.mark.asyncio
async def test_fetch_transcript_as_of_skips_entries_without_time_field(monkeypatch, cache):
    client, _ = _make_client(monkeypatch, LISTING_RESPONSE, DETAIL_RESPONSE)

    transcript = await finnhub.fetch_transcript(client, "AAPL", cache, as_of="2024-01-01")

    assert transcript is None


@pytest.mark.asyncio
async def test_fetch_latest_transcript_uses_cache_on_second_call(monkeypatch, cache):
    client, counts = _make_client(monkeypatch, LISTING_RESPONSE, DETAIL_RESPONSE)

    await finnhub.fetch_transcript(client, "AAPL", cache)
    await finnhub.fetch_transcript(client, "AAPL", cache)

    assert counts["list"] == 1
    assert counts["detail"] == 1
