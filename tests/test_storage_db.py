import pytest

from mars.orchestrator.resolution_protocol import resolve_signals
from mars.schemas.core import EvidenceType, RiskDirection
from mars.storage.db import AssessmentStore


@pytest.fixture
def store(tmp_path):
    return AssessmentStore(tmp_path / "mars.db")


def _assessment(make_signal):
    signals = [
        make_signal("filing_analyst", RiskDirection.INCREASING, 0.8, EvidenceType.AUDITED_FILING, ticker="ACME"),
        make_signal("news_sentinel", RiskDirection.DECREASING, 0.7, EvidenceType.SOFT_NEWS, ticker="ACME"),
    ]
    return resolve_signals(signals, ticker="ACME")


def test_save_and_get_assessment_round_trip(store, make_signal):
    assessment = _assessment(make_signal)

    store.save_assessment(assessment, as_of="2024-01-01")
    reloaded = store.get_assessment("ACME", "2024-01-01")

    assert reloaded == assessment


def test_round_trip_preserves_findings_and_dissents(store, make_signal):
    assessment = _assessment(make_signal)
    assert assessment.dissent_reports  # sanity check: this fixture produces dissent

    store.save_assessment(assessment, as_of="2024-01-01")
    reloaded = store.get_assessment("ACME", "2024-01-01")

    assert len(reloaded.agent_signals) == len(assessment.agent_signals)
    for original, loaded in zip(assessment.agent_signals, reloaded.agent_signals):
        assert loaded.findings == original.findings
    assert reloaded.dissent_reports == assessment.dissent_reports


def test_round_trip_no_signals_assessment(store):
    assessment = resolve_signals([], ticker="ACME")

    store.save_assessment(assessment, as_of="2024-01-01")
    reloaded = store.get_assessment("ACME", "2024-01-01")

    assert reloaded == assessment


def test_latest_returns_most_recently_saved(store, make_signal):
    first = _assessment(make_signal)
    store.save_assessment(first, as_of="2024-01-01")

    second_signals = [
        make_signal("macro_monitor", RiskDirection.STABLE, 0.5, EvidenceType.MACRO_DATA, ticker="ACME")
    ]
    second = resolve_signals(second_signals, ticker="ACME")
    store.save_assessment(second, as_of="2024-01-02")

    assert store.latest("ACME") == second


def test_get_assessment_returns_none_when_not_found(store):
    assert store.get_assessment("NOPE", "2024-01-01") is None


def test_latest_returns_none_when_no_assessments(store):
    assert store.latest("NOPE") is None
