import httpx
import pytest

from mars.ingestion import edgar
from mars.ingestion.cache import Cache
from mars.schemas.core import EvidenceType

TICKER_MAP = {
    "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
    "1": {"cik_str": 789019, "ticker": "MSFT", "title": "Microsoft Corp"},
}

SUBMISSIONS = {
    "filings": {
        "recent": {
            "form": ["10-K", "8-K", "10-Q"],
            "accessionNumber": ["0000320193-23-000106", "0000320193-23-000090", "0000320193-23-000077"],
            "primaryDocument": ["aapl-10k.htm", "aapl-8k.htm", "aapl-10q.htm"],
            "filingDate": ["2023-11-03", "2023-09-01", "2023-08-04"],
        }
    }
}

DOCUMENT_HTML = """
<html><body>
<div>Table of Contents</div>
<p>Item 1A. Risk Factors</p>
<p>Item 1B. Unresolved Staff Comments</p>
<p>Item 7. Management's Discussion and Analysis</p>
<p>Item 7A. Quantitative and Qualitative Disclosures About Market Risk</p>
<h2>Item 1A. Risk Factors</h2>
<p>Our business faces many risks including supply chain disruption and
foreign currency fluctuation that could materially affect results.</p>
<h2>Item 1B. Unresolved Staff Comments</h2>
<p>None.</p>
<h2>Item 7. Management's Discussion and Analysis</h2>
<p>Revenue increased year over year driven by strong product demand across
all geographic segments and a favorable mix shift toward services.</p>
<h2>Item 7A. Quantitative and Qualitative Disclosures About Market Risk</h2>
<p>We are exposed to market risk from changes in interest rates.</p>
</body></html>
"""


@pytest.fixture
def cache(tmp_path):
    return Cache(tmp_path / "cache.db")


def _make_client(monkeypatch, tmp_path, counts=None, submissions=None):
    monkeypatch.setenv("EDGAR_USER_AGENT", "Test Agent test@example.com")
    counts = counts if counts is not None else {"lookup": 0, "submissions": 0, "document": 0}
    submissions = submissions if submissions is not None else SUBMISSIONS

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["User-Agent"] == "Test Agent test@example.com"
        url = str(request.url)
        if url == edgar.TICKER_LOOKUP_URL:
            counts["lookup"] += 1
            return httpx.Response(200, json=TICKER_MAP)
        if url.startswith("https://data.sec.gov/submissions/"):
            counts["submissions"] += 1
            return httpx.Response(200, json=submissions)
        if url.startswith("https://www.sec.gov/Archives/edgar/data/"):
            counts["document"] += 1
            return httpx.Response(200, text=DOCUMENT_HTML)
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client, counts


SUBMISSIONS_MULTI_10K = {
    "filings": {
        "recent": {
            "form": ["10-K", "10-K", "8-K"],
            "accessionNumber": ["0000320193-23-000106", "0000320193-22-000108", "0000320193-23-000090"],
            "primaryDocument": ["aapl-10k-2023.htm", "aapl-10k-2022.htm", "aapl-8k.htm"],
            "filingDate": ["2023-11-03", "2022-10-28", "2023-09-01"],
        }
    }
}


# --- _extract_item ------------------------------------------------------------


def test_extract_item_skips_table_of_contents_entry():
    text = (
        "Item 1A. Risk Factors\n"
        "Item 1B. Unresolved Staff Comments\n"
        "...\n"
        "Item 1A. Risk Factors\n"
        "Our business faces many risks including supply chain disruption.\n"
        "Item 1B. Unresolved Staff Comments\n"
        "None.\n"
    )

    section = edgar._extract_item(text, "1A", ["1B", "1C", "2"])

    assert "supply chain disruption" in section
    assert section.count("Item 1A") == 1


def test_extract_item_returns_empty_when_not_present():
    assert edgar._extract_item("no items here", "7", ["7A", "8"]) == ""


def test_extract_item_skips_cross_reference_with_no_later_end_marker():
    # A cross-reference to "Item 1A" in prose has no later "Item 1B/1C/2"
    # heading, so under a naive "longest span" rule it would win by
    # spanning to the end of the document. The title-proximity check must
    # filter it out in favor of the real heading.
    text = (
        "Item 1A. Risk Factors\n"
        "Our business faces many risks including supply chain disruption.\n"
        "Item 1B. Unresolved Staff Comments\n"
        "None.\n"
        "...\n"
        "As described in Item 1A of this Form 10-K under the heading "
        "'Risk Factors', the Company believes gross margins may decline.\n"
    )

    section = edgar._extract_item(text, "1A", ["1B", "1C", "2"])

    assert "supply chain disruption" in section
    assert "gross margins may decline" not in section


# --- lookup_cik -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_lookup_cik_finds_matching_ticker(monkeypatch, tmp_path, cache):
    client, _ = _make_client(monkeypatch, tmp_path)

    cik = await edgar.lookup_cik(client, "AAPL", cache)

    assert cik == "0000320193"


@pytest.mark.asyncio
async def test_lookup_cik_raises_for_unknown_ticker(monkeypatch, tmp_path, cache):
    client, _ = _make_client(monkeypatch, tmp_path)

    with pytest.raises(ValueError):
        await edgar.lookup_cik(client, "NOPE", cache)


@pytest.mark.asyncio
async def test_lookup_cik_requires_user_agent(tmp_path, cache, monkeypatch):
    monkeypatch.delenv("EDGAR_USER_AGENT", raising=False)
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=TICKER_MAP)))

    with pytest.raises(ValueError):
        await edgar.lookup_cik(client, "AAPL", cache)


# --- fetch_latest_filing ----------------------------------------------------------


@pytest.mark.asyncio
async def test_fetch_latest_filing_extracts_items_and_evidence_type(monkeypatch, tmp_path, cache):
    client, _ = _make_client(monkeypatch, tmp_path)

    filing = await edgar.fetch_latest_filing(client, "AAPL", "10-K", cache)

    assert filing is not None
    assert filing.form_type == "10-K"
    assert filing.evidence_type == EvidenceType.AUDITED_FILING
    assert "supply chain disruption" in filing.risk_factors
    assert "Revenue increased year over year" in filing.mda
    assert filing.filing_date == "2023-11-03"


@pytest.mark.asyncio
async def test_fetch_latest_filing_unaudited_for_10q(monkeypatch, tmp_path, cache):
    client, _ = _make_client(monkeypatch, tmp_path)

    filing = await edgar.fetch_latest_filing(client, "AAPL", "10-Q", cache)

    assert filing is not None
    assert filing.evidence_type == EvidenceType.UNAUDITED_FILING


@pytest.mark.asyncio
async def test_fetch_latest_filing_returns_none_when_form_absent(monkeypatch, tmp_path, cache):
    client, _ = _make_client(monkeypatch, tmp_path)

    filing = await edgar.fetch_latest_filing(client, "AAPL", "10-K/A", cache)

    assert filing is None


@pytest.mark.asyncio
async def test_fetch_latest_filing_as_of_picks_latest_on_or_before(monkeypatch, tmp_path, cache):
    client, _ = _make_client(monkeypatch, tmp_path, submissions=SUBMISSIONS_MULTI_10K)

    filing = await edgar.fetch_latest_filing(client, "AAPL", "10-K", cache, as_of="2023-01-01")

    assert filing is not None
    assert filing.filing_date == "2022-10-28"


@pytest.mark.asyncio
async def test_fetch_latest_filing_as_of_returns_none_when_none_qualify(monkeypatch, tmp_path, cache):
    client, _ = _make_client(monkeypatch, tmp_path, submissions=SUBMISSIONS_MULTI_10K)

    filing = await edgar.fetch_latest_filing(client, "AAPL", "10-K", cache, as_of="2022-01-01")

    assert filing is None


@pytest.mark.asyncio
async def test_fetch_latest_filing_uses_cache_on_second_call(monkeypatch, tmp_path, cache):
    client, counts = _make_client(monkeypatch, tmp_path)

    await edgar.fetch_latest_filing(client, "AAPL", "10-K", cache)
    await edgar.fetch_latest_filing(client, "AAPL", "10-K", cache)

    assert counts["lookup"] == 1
    assert counts["submissions"] == 1
    assert counts["document"] == 1
