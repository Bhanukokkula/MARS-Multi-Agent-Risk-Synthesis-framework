import pytest

from mars.rag.store import EvidenceStore, chunk_text, ingest_run_evidence


def test_chunk_text_splits_with_overlap():
    text = "a" * 2500

    chunks = chunk_text(text, chunk_size=1000, overlap=100)

    assert len(chunks) == 3
    assert all(len(c) <= 1000 for c in chunks)


def test_chunk_text_empty_returns_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   ") == []


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    return EvidenceStore(tmp_path_factory.mktemp("chroma"))


def test_ingest_and_query_round_trip(store):
    ids = store.ingest(
        "ACME", "filing_analyst", "2024-01-01", "Our business faces significant supply chain risk in Asia."
    )

    assert ids == ["ACME:filing_analyst:2024-01-01:0"]

    results = store.query("supply chain risk", ticker="ACME", top_k=1)

    assert results[0]["id"] == "ACME:filing_analyst:2024-01-01:0"
    assert "supply chain" in results[0]["document"]
    assert results[0]["metadata"]["source"] == "filing_analyst"


def test_ingest_empty_text_returns_no_ids(store):
    assert store.ingest("ACME", "filing_analyst", "2024-01-01", "   ") == []


class _FakeAgent:
    def __init__(self, agent_id, data, context):
        self.agent_id = agent_id
        self._data = data
        self._context = context

    async def fetch(self, ticker):
        return self._data

    def build_context(self, ticker, data):
        return self._context


@pytest.mark.asyncio
async def test_ingest_run_evidence_skips_abstaining_agents(store):
    agents = [_FakeAgent("earnings_analyst", data=None, context="unused")]

    ingested = await ingest_run_evidence(agents, "ACME2", store, as_of="2024-01-01")

    assert ingested == {}


@pytest.mark.asyncio
async def test_ingest_run_evidence_ingests_agent_context(store):
    agents = [
        _FakeAgent("macro_monitor", data={"FEDFUNDS": "data"}, context="Federal funds rate is at 5.33 percent.")
    ]

    ingested = await ingest_run_evidence(agents, "ACME2", store, as_of="2024-01-01")

    assert ingested == {"macro_monitor": ["ACME2:macro_monitor:2024-01-01:0"]}

    results = store.query("federal funds rate", ticker="ACME2", top_k=1)
    assert results[0]["metadata"]["source"] == "macro_monitor"
