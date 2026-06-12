"""FRED macro data: fixed series, latest value + short trajectory."""

from __future__ import annotations

from datetime import date

import httpx
from pydantic import BaseModel

from mars.config.settings import get_env
from mars.ingestion.cache import Cache, make_key

FRED_SERIES = ["FEDFUNDS", "CPIAUCSL", "UNRATE", "T10Y2Y"]
OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"
TRAJECTORY_LENGTH = 6


class MacroObservation(BaseModel):
    date: str
    value: float


class MacroSeries(BaseModel):
    series_id: str
    latest_value: float
    latest_date: str
    trajectory: list[MacroObservation]


async def fetch_series(
    client: httpx.AsyncClient, series_id: str, cache: Cache, as_of: str | None = None
) -> MacroSeries | None:
    """Fetch the latest trajectory for `series_id`, as of `as_of` (default: today).

    `as_of` (an ISO date) is passed as FRED's `observation_end`, so only
    observations on or before that date are returned - enforcing as-of
    discipline for backtests.
    """
    cutoff = as_of or date.today().isoformat()
    key = make_key("fred", "_macro", cutoff, series_id)
    cached = cache.get(key)
    if cached is not None:
        return MacroSeries.model_validate_json(cached)

    api_key = get_env("FRED_API_KEY")
    if not api_key:
        raise ValueError("FRED_API_KEY is not set")

    resp = await client.get(
        OBSERVATIONS_URL,
        params={
            "series_id": series_id,
            "api_key": api_key,
            "file_type": "json",
            "sort_order": "desc",
            "limit": TRAJECTORY_LENGTH,
            "observation_end": cutoff,
        },
    )
    resp.raise_for_status()
    data = resp.json()

    observations = [
        MacroObservation(date=o["date"], value=float(o["value"]))
        for o in data.get("observations", [])
        if o["value"] != "."
    ]
    if not observations:
        return None

    observations.reverse()  # chronological order, oldest -> newest
    series = MacroSeries(
        series_id=series_id,
        latest_value=observations[-1].value,
        latest_date=observations[-1].date,
        trajectory=observations,
    )
    cache.set(key, series.model_dump_json())
    return series


async def fetch_macro_snapshot(
    client: httpx.AsyncClient, cache: Cache, as_of: str | None = None
) -> dict[str, MacroSeries]:
    """Fetch the snapshot for all fixed FRED series as of `as_of` (default: today).

    Series with no observations on or before `as_of` are skipped.
    """
    snapshot: dict[str, MacroSeries] = {}
    for series_id in FRED_SERIES:
        series = await fetch_series(client, series_id, cache, as_of=as_of)
        if series is not None:
            snapshot[series_id] = series
    return snapshot
