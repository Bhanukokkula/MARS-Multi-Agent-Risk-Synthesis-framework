"""SEC EDGAR ingestion: ticker -> CIK, latest 10-K/10-Q, Item 1A + Item 7 extraction.

All requests send the `User-Agent` header from `EDGAR_USER_AGENT` (required by
SEC's fair-access policy) and are throttled to stay under 10 requests/second.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from datetime import date

import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel

from mars.config.settings import get_env
from mars.ingestion.cache import Cache, make_key
from mars.schemas.core import EvidenceType

TICKER_LOOKUP_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"

FORM_EVIDENCE_TYPES: dict[str, EvidenceType] = {
    "10-K": EvidenceType.AUDITED_FILING,
    "10-Q": EvidenceType.UNAUDITED_FILING,
}

# Item 1A (Risk Factors) ends at 1B/1C/2; Item 7 (MD&A) ends at 7A/8.
ITEM_BOUNDS: dict[str, tuple[str, list[str]]] = {
    "1A": ("1A", ["1B", "1C", "2"]),
    "7": ("7", ["7A", "8"]),
}

_HEADING_STRIP_CHARS = " \t\n.:-–—"
_MAX_HEADING_TITLE_LENGTH = 100

# Stay comfortably under SEC's 10 requests/second fair-access limit.
_MIN_REQUEST_INTERVAL = 1.0 / 8
_last_request_at = 0.0
_throttle_lock = asyncio.Lock()


async def _throttle() -> None:
    global _last_request_at
    async with _throttle_lock:
        now = time.monotonic()
        wait = _last_request_at + _MIN_REQUEST_INTERVAL - now
        if wait > 0:
            await asyncio.sleep(wait)
        _last_request_at = time.monotonic()


def _headers() -> dict[str, str]:
    user_agent = get_env("EDGAR_USER_AGENT")
    if not user_agent:
        raise ValueError("EDGAR_USER_AGENT is not set")
    return {"User-Agent": user_agent}


async def _get_json(client: httpx.AsyncClient, url: str, cache: Cache, key: str) -> dict:
    cached = cache.get(key)
    if cached is not None:
        return json.loads(cached)

    await _throttle()
    resp = await client.get(url, headers=_headers())
    resp.raise_for_status()
    data = resp.json()
    cache.set(key, json.dumps(data))
    return data


async def _get_text(client: httpx.AsyncClient, url: str, cache: Cache, key: str) -> str:
    cached = cache.get(key)
    if cached is not None:
        return cached

    await _throttle()
    resp = await client.get(url, headers=_headers())
    resp.raise_for_status()
    text = resp.text
    cache.set(key, text)
    return text


async def lookup_cik(client: httpx.AsyncClient, ticker: str, cache: Cache) -> str:
    key = make_key("edgar", "_lookup", date.today().isoformat(), "ticker_cik_map")
    data = await _get_json(client, TICKER_LOOKUP_URL, cache, key)

    ticker_upper = ticker.upper()
    for entry in data.values():
        if entry["ticker"].upper() == ticker_upper:
            return f"{entry['cik_str']:010d}"

    raise ValueError(f"No CIK found for ticker {ticker!r}")


def _is_item_heading(text: str, match: re.Match[str]) -> bool:
    """Whether `match` ("Item N") is followed by a heading-style title.

    Genuine headings and table-of-contents entries are followed by a short,
    capitalized title before the next line break (e.g. "Risk Factors",
    "Management's Discussion and Analysis..."). Cross-references in prose
    continue with lowercase connector words ("...of this Form 10-K under
    the heading...") or run on well past a plausible title length, and are
    filtered out.
    """
    rest = text[match.end() : match.end() + 200].lstrip(_HEADING_STRIP_CHARS)
    if not rest or rest[0].islower():
        return False
    title = rest.split("\n", 1)[0]
    return len(title) <= _MAX_HEADING_TITLE_LENGTH


def _extract_item(text: str, item_number: str, next_item_numbers: list[str]) -> str:
    """Extract the section starting at the `Item {item_number}` heading.

    Filings repeat item numbers as table-of-contents entries and as
    cross-references in surrounding prose. Genuine headings (and TOC
    entries) are distinguished from cross-references by `_is_item_heading`;
    among genuine headings, the real section is the one with the longest
    span before the next genuine heading - the table of contents is dense,
    the body is not.
    """
    start_pattern = re.compile(rf"item\s+{re.escape(item_number)}\b", re.IGNORECASE)
    starts = [m.start() for m in start_pattern.finditer(text) if _is_item_heading(text, m)]
    if not starts:
        return ""

    ends: list[int] = []
    for next_item in next_item_numbers:
        next_pattern = re.compile(rf"item\s+{re.escape(next_item)}\b", re.IGNORECASE)
        ends.extend(m.start() for m in next_pattern.finditer(text) if _is_item_heading(text, m))

    best = ""
    for start in starts:
        later_ends = [e for e in ends if e > start]
        end = min(later_ends) if later_ends else len(text)
        section = text[start:end].strip()
        if len(section) > len(best):
            best = section

    return best


class Filing(BaseModel):
    ticker: str
    cik: str
    form_type: str
    evidence_type: EvidenceType
    filing_date: str
    accession_number: str
    risk_factors: str
    mda: str
    source_url: str


async def fetch_latest_filing(
    client: httpx.AsyncClient, ticker: str, form_type: str, cache: Cache, as_of: str | None = None
) -> Filing | None:
    """Fetch the most recently filed `form_type` ("10-K" or "10-Q") for `ticker`.

    If `as_of` (an ISO date) is given, only filings filed on or before that
    date are considered - enforcing as-of discipline for backtests.
    """
    cutoff = as_of or date.today().isoformat()
    cik = await lookup_cik(client, ticker, cache)

    submissions_key = make_key("edgar", ticker, date.today().isoformat(), "submissions")
    submissions = await _get_json(client, SUBMISSIONS_URL.format(cik=cik), cache, submissions_key)

    recent = submissions["filings"]["recent"]
    candidates = [
        (filed, acc, doc)
        for form, acc, doc, filed in zip(
            recent["form"], recent["accessionNumber"], recent["primaryDocument"], recent["filingDate"]
        )
        if form == form_type and filed <= cutoff
    ]

    if not candidates:
        return None

    filing_date, accession, primary_doc = max(candidates, key=lambda c: c[0])

    accession_no_dashes = accession.replace("-", "")
    doc_url = ARCHIVES_URL.format(cik=int(cik), accession=accession_no_dashes, document=primary_doc)
    doc_key = make_key("edgar", ticker, filing_date, f"{form_type}_document")
    html = await _get_text(client, doc_url, cache, doc_key)

    text = BeautifulSoup(html, "html.parser").get_text("\n").replace("\xa0", " ")
    risk_item, risk_ends = ITEM_BOUNDS["1A"]
    mda_item, mda_ends = ITEM_BOUNDS["7"]

    return Filing(
        ticker=ticker,
        cik=cik,
        form_type=form_type,
        evidence_type=FORM_EVIDENCE_TYPES[form_type],
        filing_date=filing_date,
        accession_number=accession,
        risk_factors=_extract_item(text, risk_item, risk_ends),
        mda=_extract_item(text, mda_item, mda_ends),
        source_url=doc_url,
    )


async def fetch_filings(
    client: httpx.AsyncClient, ticker: str, cache: Cache, as_of: str | None = None
) -> dict[str, Filing | None]:
    """Fetch the latest 10-K and 10-Q for `ticker`, as of `as_of` (default: today)."""
    return {
        "10-K": await fetch_latest_filing(client, ticker, "10-K", cache, as_of=as_of),
        "10-Q": await fetch_latest_filing(client, ticker, "10-Q", cache, as_of=as_of),
    }
