"""Finnhub earnings call transcripts.

Transcript availability is inconsistent (plan tier, ticker coverage, timing),
so this module returns `None` whenever a transcript isn't available rather
than raising - callers (agents) must be able to skip gracefully.
"""

from __future__ import annotations

import json
from datetime import date

import httpx
from pydantic import BaseModel

from mars.config.settings import get_env
from mars.ingestion.cache import Cache, make_key

TRANSCRIPTS_LIST_URL = "https://finnhub.io/api/v1/stock/transcripts/list"
TRANSCRIPT_URL = "https://finnhub.io/api/v1/stock/transcripts"


class TranscriptSpeech(BaseModel):
    name: str
    speech: list[str]


class EarningsTranscript(BaseModel):
    ticker: str
    transcript_id: str
    title: str
    quarter: int
    year: int
    speakers: list[TranscriptSpeech]


def _api_key() -> str:
    api_key = get_env("FINNHUB_API_KEY")
    if not api_key:
        raise ValueError("FINNHUB_API_KEY is not set")
    return api_key


async def _list_transcripts(client: httpx.AsyncClient, ticker: str, cache: Cache) -> list[dict]:
    key = make_key("finnhub", ticker, date.today().isoformat(), "transcript_list")
    cached = cache.get(key)
    if cached is not None:
        return json.loads(cached)

    resp = await client.get(TRANSCRIPTS_LIST_URL, params={"symbol": ticker, "token": _api_key()})
    if resp.status_code != 200:
        cache.set(key, "[]")
        return []

    listing = resp.json().get("transcripts") or []
    cache.set(key, json.dumps(listing))
    return listing


async def fetch_transcript(
    client: httpx.AsyncClient,
    ticker: str,
    cache: Cache,
    quarter: int | None = None,
    year: int | None = None,
    as_of: str | None = None,
) -> EarningsTranscript | None:
    """Fetch an earnings call transcript for `ticker`, or `None` if unavailable.

    With no `quarter`/`year`, returns the most recent transcript on or before
    `as_of` (an ISO date; default: no cutoff, i.e. the most recent overall).
    Listing entries with no usable date are excluded when `as_of` is given,
    rather than risk selecting a transcript published after `as_of` -
    enforcing as-of discipline for backtests. If `quarter`/`year` are given
    but no matching transcript exists, returns `None` rather than raising -
    a missing transcript is an expected, gracefully-handled case.
    """
    listing = await _list_transcripts(client, ticker, cache)
    if not listing:
        return None

    if quarter is not None and year is not None:
        match = next(
            (t for t in listing if t.get("quarter") == quarter and t.get("year") == year), None
        )
        if match is None:
            return None
    elif as_of is not None:
        dated = [(str(t["time"])[:10], t) for t in listing if t.get("time") and str(t["time"])[:10] <= as_of]
        if not dated:
            return None
        match = max(dated, key=lambda d: d[0])[1]
    else:
        match = listing[0]

    transcript_id = str(match["id"])
    detail_key = make_key("finnhub", ticker, date.today().isoformat(), f"transcript_{transcript_id}")

    cached_detail = cache.get(detail_key)
    if cached_detail is not None:
        return EarningsTranscript.model_validate_json(cached_detail)

    resp = await client.get(TRANSCRIPT_URL, params={"id": transcript_id, "token": _api_key()})
    if resp.status_code != 200:
        return None

    data = resp.json()
    raw_transcript = data.get("transcript")
    if not raw_transcript:
        return None

    transcript = EarningsTranscript(
        ticker=ticker,
        transcript_id=transcript_id,
        title=data.get("title", ""),
        quarter=data.get("quarter", 0),
        year=data.get("year", 0),
        speakers=[TranscriptSpeech(name=s["name"], speech=s["speech"]) for s in raw_transcript],
    )
    cache.set(detail_key, transcript.model_dump_json())
    return transcript
