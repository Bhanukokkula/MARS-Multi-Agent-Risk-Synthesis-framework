"""SQLite persistence for RiskAssessment runs.

Schema: assessments -> agent_signals -> findings, and assessments -> dissents.
Every `run_mars` result should be persisted via `save_assessment` so it can
be reloaded later via `get_assessment` or `latest`.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path

from mars.config.settings import get_env
from mars.schemas.core import (
    AgentSignal,
    DissentReport,
    EvidenceType,
    Finding,
    RiskAssessment,
    RiskDirection,
    Severity,
    TimeHorizon,
)

DEFAULT_DB_PATH = Path(get_env("MARS_DB_PATH", "data/mars.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS assessments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    as_of TEXT NOT NULL,
    created_at TEXT NOT NULL,
    composite_score REAL NOT NULL,
    composite_confidence REAL NOT NULL,
    risk_direction TEXT NOT NULL,
    conflict_detected INTEGER NOT NULL,
    resolution_method TEXT NOT NULL,
    reasoning_chain TEXT NOT NULL,
    assessment_summary TEXT NOT NULL,
    uncertainty_flag INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    assessment_id INTEGER NOT NULL REFERENCES assessments(id),
    agent_id TEXT NOT NULL,
    ticker TEXT NOT NULL,
    risk_direction TEXT NOT NULL,
    confidence REAL NOT NULL,
    time_horizon TEXT NOT NULL,
    evidence_type TEXT NOT NULL,
    reasoning_chain TEXT NOT NULL,
    timestamp TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS findings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_signal_id INTEGER NOT NULL REFERENCES agent_signals(id),
    dimension TEXT NOT NULL,
    finding TEXT NOT NULL,
    severity TEXT NOT NULL,
    evidence TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dissents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    assessment_id INTEGER NOT NULL REFERENCES assessments(id),
    dissenting_agent TEXT NOT NULL,
    dissent_basis TEXT NOT NULL,
    recommendation TEXT NOT NULL
);
"""


class AssessmentStore:
    def __init__(self, path: str | Path = DEFAULT_DB_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def save_assessment(self, assessment: RiskAssessment, as_of: str | None = None) -> int:
        """Persist a full RiskAssessment run. Returns the new assessment row id."""
        as_of = as_of or date.today().isoformat()
        created_at = datetime.now(timezone.utc).isoformat()

        cursor = self._conn.execute(
            """
            INSERT INTO assessments (
                ticker, as_of, created_at, composite_score, composite_confidence,
                risk_direction, conflict_detected, resolution_method,
                reasoning_chain, assessment_summary, uncertainty_flag
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                assessment.ticker,
                as_of,
                created_at,
                assessment.composite_score,
                assessment.composite_confidence,
                assessment.risk_direction.value,
                int(assessment.conflict_detected),
                assessment.resolution_method,
                json.dumps(assessment.reasoning_chain),
                assessment.assessment_summary,
                int(assessment.uncertainty_flag),
            ),
        )
        assessment_id = cursor.lastrowid

        for signal in assessment.agent_signals:
            signal_cursor = self._conn.execute(
                """
                INSERT INTO agent_signals (
                    assessment_id, agent_id, ticker, risk_direction, confidence,
                    time_horizon, evidence_type, reasoning_chain, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    assessment_id,
                    signal.agent_id,
                    signal.ticker,
                    signal.risk_direction.value,
                    signal.confidence,
                    signal.time_horizon.value,
                    signal.evidence_type.value,
                    json.dumps(signal.reasoning_chain),
                    signal.timestamp.isoformat(),
                ),
            )
            agent_signal_id = signal_cursor.lastrowid

            for finding in signal.findings:
                self._conn.execute(
                    """
                    INSERT INTO findings (agent_signal_id, dimension, finding, severity, evidence)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (agent_signal_id, finding.dimension, finding.finding, finding.severity.value, finding.evidence),
                )

        for dissent in assessment.dissent_reports:
            self._conn.execute(
                """
                INSERT INTO dissents (assessment_id, dissenting_agent, dissent_basis, recommendation)
                VALUES (?, ?, ?, ?)
                """,
                (assessment_id, dissent.dissenting_agent, dissent.dissent_basis, dissent.recommendation),
            )

        self._conn.commit()
        return assessment_id

    def get_assessment(self, ticker: str, as_of: str) -> RiskAssessment | None:
        """Reload the most recent assessment for `ticker` as of the given date (ISO format)."""
        row = self._conn.execute(
            "SELECT * FROM assessments WHERE ticker = ? AND as_of = ? ORDER BY id DESC LIMIT 1",
            (ticker, as_of),
        ).fetchone()
        return self._load_assessment(row) if row else None

    def latest(self, ticker: str) -> RiskAssessment | None:
        """Reload the most recently saved assessment for `ticker`, regardless of date."""
        row = self._conn.execute(
            "SELECT * FROM assessments WHERE ticker = ? ORDER BY id DESC LIMIT 1",
            (ticker,),
        ).fetchone()
        return self._load_assessment(row) if row else None

    def _load_assessment(self, row: sqlite3.Row) -> RiskAssessment:
        assessment_id = row["id"]

        agent_signals = []
        for signal_row in self._conn.execute(
            "SELECT * FROM agent_signals WHERE assessment_id = ? ORDER BY id", (assessment_id,)
        ).fetchall():
            findings = [
                Finding(
                    dimension=finding_row["dimension"],
                    finding=finding_row["finding"],
                    severity=Severity(finding_row["severity"]),
                    evidence=finding_row["evidence"],
                )
                for finding_row in self._conn.execute(
                    "SELECT * FROM findings WHERE agent_signal_id = ? ORDER BY id", (signal_row["id"],)
                ).fetchall()
            ]
            agent_signals.append(
                AgentSignal(
                    agent_id=signal_row["agent_id"],
                    ticker=signal_row["ticker"],
                    risk_direction=RiskDirection(signal_row["risk_direction"]),
                    confidence=signal_row["confidence"],
                    time_horizon=TimeHorizon(signal_row["time_horizon"]),
                    evidence_type=EvidenceType(signal_row["evidence_type"]),
                    findings=findings,
                    reasoning_chain=json.loads(signal_row["reasoning_chain"]),
                    timestamp=datetime.fromisoformat(signal_row["timestamp"]),
                )
            )

        dissent_reports = [
            DissentReport(
                dissenting_agent=dissent_row["dissenting_agent"],
                dissent_basis=dissent_row["dissent_basis"],
                recommendation=dissent_row["recommendation"],
            )
            for dissent_row in self._conn.execute(
                "SELECT * FROM dissents WHERE assessment_id = ? ORDER BY id", (assessment_id,)
            ).fetchall()
        ]

        return RiskAssessment(
            ticker=row["ticker"],
            composite_score=row["composite_score"],
            composite_confidence=row["composite_confidence"],
            risk_direction=RiskDirection(row["risk_direction"]),
            conflict_detected=bool(row["conflict_detected"]),
            resolution_method=row["resolution_method"],
            reasoning_chain=json.loads(row["reasoning_chain"]),
            agent_signals=agent_signals,
            dissent_reports=dissent_reports,
            assessment_summary=row["assessment_summary"],
            uncertainty_flag=bool(row["uncertainty_flag"]),
        )

    def close(self) -> None:
        self._conn.close()
