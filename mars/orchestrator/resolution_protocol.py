"""Evidence-weighted resolution engine ("the referee").

Pure function: takes the AgentSignals produced by the specialist agents and
reconciles them into a single explainable RiskAssessment. No LLM calls and
no I/O happen here - this module must be fully testable with hand-built
AgentSignal fixtures.
"""

from __future__ import annotations

from mars.schemas.core import (
    AgentSignal,
    DissentReport,
    EvidenceType,
    RiskAssessment,
    RiskDirection,
)

STABLE_BAND = 0.15
LOW_CONFIDENCE_THRESHOLD = 0.45
DISSENT_CONFIDENCE_THRESHOLD = 0.40

QUANT_EVIDENCE_TYPES = {
    EvidenceType.AUDITED_FILING,
    EvidenceType.UNAUDITED_FILING,
    EvidenceType.MACRO_DATA,
}


def _direction_from_score(score: float) -> RiskDirection:
    if abs(score) < STABLE_BAND:
        return RiskDirection.STABLE
    return RiskDirection.INCREASING if score > 0 else RiskDirection.DECREASING


def _weighted_score(signals: list[AgentSignal]) -> tuple[float, float]:
    """Compute (composite_score, weighted_avg_confidence) for a signal set.

    composite_score   = Σ(wᵢ·cᵢ·pᵢ) / Σ(wᵢ·cᵢ), clamped to [-1, 1]
    weighted_avg_conf = Σ(wᵢ·cᵢ) / Σ(wᵢ)
    where wᵢ = signal.quality_weight, cᵢ = confidence, pᵢ = direction polarity.
    """
    numerator = 0.0
    weighted_confidence_sum = 0.0
    weight_sum = 0.0
    for signal in signals:
        w = signal.quality_weight
        c = signal.confidence
        p = signal.risk_direction.polarity
        numerator += w * c * p
        weighted_confidence_sum += w * c
        weight_sum += w

    composite_score = numerator / weighted_confidence_sum if weighted_confidence_sum else 0.0
    composite_score = max(-1.0, min(1.0, composite_score))

    weighted_avg_confidence = weighted_confidence_sum / weight_sum if weight_sum else 0.0
    return composite_score, weighted_avg_confidence


def _composite_confidence(weighted_avg_confidence: float, composite_score: float) -> float:
    confidence = weighted_avg_confidence * (0.5 + 0.5 * abs(composite_score))
    return min(confidence, 1.0)


def resolve_signals(signals: list[AgentSignal], ticker: str) -> RiskAssessment:
    reasoning_chain: list[str] = []

    if not signals:
        reasoning_chain.append(
            "No agent signals were available; returning an uncertain, stable assessment."
        )
        return RiskAssessment(
            ticker=ticker,
            composite_score=0.0,
            composite_confidence=0.0,
            risk_direction=RiskDirection.STABLE,
            conflict_detected=False,
            resolution_method="no_signals",
            reasoning_chain=reasoning_chain,
            agent_signals=[],
            dissent_reports=[],
            assessment_summary=f"{ticker}: no agent signals available, assessment is uncertain.",
            uncertainty_flag=True,
        )

    reasoning_chain.append(
        f"Received {len(signals)} agent signal(s): "
        + ", ".join(
            f"{s.agent_id}={s.risk_direction.value} "
            f"(conf={s.confidence:.2f}, evidence={s.evidence_type.value})"
            for s in signals
        )
    )

    directions = {s.risk_direction for s in signals}
    conflict_detected = (
        RiskDirection.INCREASING in directions and RiskDirection.DECREASING in directions
    )

    uncertainty_flag = False

    if conflict_detected:
        reasoning_chain.append(
            "Conflict detected: both INCREASING and DECREASING directions are present "
            "among agent signals."
        )
        quant_signals = [s for s in signals if s.evidence_type in QUANT_EVIDENCE_TYPES]

        if all(s.confidence < LOW_CONFIDENCE_THRESHOLD for s in signals):
            reasoning_chain.append(
                f"All signal confidences are below {LOW_CONFIDENCE_THRESHOLD}; "
                "treating the conflict as unresolved and flagging uncertainty."
            )
            composite_score = 0.0
            _, weighted_avg_confidence = _weighted_score(signals)
            composite_confidence = _composite_confidence(weighted_avg_confidence, composite_score)
            risk_direction = RiskDirection.STABLE
            uncertainty_flag = True
            resolution_method = "uncertainty_low_confidence_conflict"
        elif quant_signals:
            reasoning_chain.append(
                "Resolving conflict by prioritizing quantitative evidence "
                "(audited/unaudited filings, macro data) over qualitative evidence: "
                f"{len(quant_signals)} quantitative signal(s) used."
            )
            composite_score, weighted_avg_confidence = _weighted_score(quant_signals)
            composite_confidence = _composite_confidence(weighted_avg_confidence, composite_score)
            risk_direction = _direction_from_score(composite_score)
            resolution_method = "quant_priority"
        else:
            reasoning_chain.append(
                "Conflict detected but no quantitative evidence is available; "
                "falling back to the evidence-weighted average across all signals."
            )
            composite_score, weighted_avg_confidence = _weighted_score(signals)
            composite_confidence = _composite_confidence(weighted_avg_confidence, composite_score)
            risk_direction = _direction_from_score(composite_score)
            resolution_method = "weighted_average_no_quant"
    else:
        reasoning_chain.append("No directional conflict detected among agent signals.")
        composite_score, weighted_avg_confidence = _weighted_score(signals)
        composite_confidence = _composite_confidence(weighted_avg_confidence, composite_score)
        risk_direction = _direction_from_score(composite_score)
        resolution_method = "weighted_average"

    reasoning_chain.append(
        f"Composite score = {composite_score:.3f} -> risk_direction = {risk_direction.value} "
        f"(stable band = +/-{STABLE_BAND})."
    )
    reasoning_chain.append(f"Composite confidence = {composite_confidence:.3f}.")

    dissent_reports = [
        DissentReport(
            dissenting_agent=s.agent_id,
            dissent_basis=(
                f"{s.agent_id} reported {s.risk_direction.value} risk with confidence "
                f"{s.confidence:.2f} (evidence: {s.evidence_type.value}), diverging from "
                f"the resolved direction {risk_direction.value}."
            ),
            recommendation=(
                f"Review {s.agent_id}'s findings before acting on the composite assessment; "
                "its evidence may warrant a different conclusion."
            ),
        )
        for s in signals
        if s.risk_direction != risk_direction and s.confidence >= DISSENT_CONFIDENCE_THRESHOLD
    ]

    if dissent_reports:
        reasoning_chain.append(
            f"{len(dissent_reports)} dissenting agent(s) recorded: "
            + ", ".join(d.dissenting_agent for d in dissent_reports)
        )

    if uncertainty_flag:
        summary = (
            f"{ticker}: assessment is uncertain - conflicting signals with low confidence "
            "yield a STABLE call pending more evidence."
        )
    else:
        summary = (
            f"{ticker}: composite risk is {risk_direction.value} "
            f"(score={composite_score:.2f}, confidence={composite_confidence:.2f})"
            + (", with dissent" if dissent_reports else "")
            + "."
        )

    return RiskAssessment(
        ticker=ticker,
        composite_score=composite_score,
        composite_confidence=composite_confidence,
        risk_direction=risk_direction,
        conflict_detected=conflict_detected,
        resolution_method=resolution_method,
        reasoning_chain=reasoning_chain,
        agent_signals=signals,
        dissent_reports=dissent_reports,
        assessment_summary=summary,
        uncertainty_flag=uncertainty_flag,
    )
