import pytest
from fastapi.testclient import TestClient

from mars.api import main
from mars.ingestion.cache import Cache
from mars.orchestrator.resolution_protocol import resolve_signals
from mars.schemas.core import EvidenceType, RiskDirection
from mars.storage.db import AssessmentStore


@pytest.fixture
def client(monkeypatch, tmp_path, make_signal):
    signals = [
        make_signal("filing_analyst", RiskDirection.INCREASING, 0.8, EvidenceType.AUDITED_FILING, ticker="ACME"),
    ]
    assessment = resolve_signals(signals, ticker="ACME")

    async def fake_run_mars(ticker, provider=None, cache=None):
        return assessment

    async def fake_ingest_run_evidence(agents, ticker, store, as_of=None):
        return {}

    # Each FastAPI request may run in its own thread, so build fresh
    # connections per call rather than sharing one across threads.
    monkeypatch.setattr(main, "run_mars", fake_run_mars)
    monkeypatch.setattr(main, "ingest_run_evidence", fake_ingest_run_evidence)
    monkeypatch.setattr(main, "AssessmentStore", lambda: AssessmentStore(tmp_path / "mars.db"))
    monkeypatch.setattr(main, "EvidenceStore", lambda: object())
    monkeypatch.setattr(main, "get_provider", lambda: object())
    monkeypatch.setattr(main, "Cache", lambda: Cache(tmp_path / "cache.db"))

    return TestClient(main.app)


def test_post_assess_returns_risk_assessment(client):
    response = client.post("/assess", json={"ticker": "acme"})

    assert response.status_code == 200
    body = response.json()
    assert body["ticker"] == "ACME"
    assert body["risk_direction"] == "increasing"
    assert body["agent_signals"][0]["agent_id"] == "filing_analyst"
    assert body["agent_signals"][0]["evidence_type"] == "audited_filing"


def test_post_assess_persists_assessment(client):
    client.post("/assess", json={"ticker": "ACME"})

    response = client.get("/assess/ACME")

    assert response.status_code == 200
    assert response.json()["ticker"] == "ACME"


def test_get_assess_returns_404_when_not_found(client):
    response = client.get("/assess/NOPE")

    assert response.status_code == 404


def test_get_assess_is_case_insensitive(client):
    client.post("/assess", json={"ticker": "ACME"})

    response = client.get("/assess/acme")

    assert response.status_code == 200
    assert response.json()["ticker"] == "ACME"
