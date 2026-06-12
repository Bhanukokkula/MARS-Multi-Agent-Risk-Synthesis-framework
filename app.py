"""Streamlit UI for MARS risk assessments.

Presentation-only: triggers an assessment via the FastAPI backend
(POST /assess) and renders the resulting RiskAssessment - composite score and
direction, composite confidence, the reasoning chain as an ordered narrative,
each agent's signal with its evidence type, and any dissent reports.
"""

from __future__ import annotations

import httpx
import streamlit as st

from mars.config.settings import get_env

API_URL = get_env("MARS_API_URL", "http://localhost:8000")

st.set_page_config(page_title="MARS - Multi-Agent Risk Synthesis", layout="wide")
st.title("MARS - Multi-Agent Risk Synthesis")

ticker = st.text_input("Ticker", value="AAPL").strip().upper()
run_clicked = st.button("Run assessment", type="primary")

if run_clicked and ticker:
    with st.spinner(f"Running multi-agent risk assessment for {ticker}..."):
        try:
            response = httpx.post(f"{API_URL}/assess", json={"ticker": ticker}, timeout=300)
            response.raise_for_status()
            st.session_state["assessment"] = response.json()
        except httpx.HTTPError as exc:
            st.error(f"Assessment failed: {exc}")

assessment = st.session_state.get("assessment")

if assessment is None:
    st.info("Enter a ticker and click 'Run assessment' to generate a risk assessment.")
elif assessment["resolution_method"] == "no_signals":
    st.warning(
        f"No assessment possible for {assessment['ticker']}: "
        "every specialist agent abstained (no usable evidence). "
        f"{assessment['assessment_summary']}"
    )
else:
    direction = assessment["risk_direction"]
    score = assessment["composite_score"]
    confidence = assessment["composite_confidence"]

    st.subheader(f"{assessment['ticker']} - {direction.upper()} (score {score:+.2f})")

    col1, col2, col3 = st.columns(3)
    col1.metric("Risk direction", direction.replace("_", " ").title())
    col2.metric("Composite score", f"{score:+.2f}")
    col3.metric("Composite confidence", f"{confidence:.0%}")

    if assessment["uncertainty_flag"]:
        st.warning("Uncertainty flag set - signals conflict at low confidence.")

    st.write(assessment["assessment_summary"])

    st.markdown("### Reasoning chain")
    for i, step in enumerate(assessment["reasoning_chain"], start=1):
        st.markdown(f"{i}. {step}")

    st.markdown("### Agent signals")
    for signal in assessment["agent_signals"]:
        header = (
            f"{signal['agent_id']} - {signal['risk_direction']} "
            f"(confidence {signal['confidence']:.2f}, evidence: {signal['evidence_type']}, "
            f"horizon: {signal['time_horizon']})"
        )
        with st.expander(header):
            st.markdown("**Reasoning:**")
            for step in signal["reasoning_chain"]:
                st.markdown(f"- {step}")

            st.markdown("**Findings:**")
            for finding in signal["findings"]:
                st.markdown(f"- **[{finding['severity'].upper()}] {finding['dimension']}**: {finding['finding']}")
                st.caption(finding["evidence"])

    if assessment["dissent_reports"]:
        st.markdown("### Dissenting views")
        for dissent in assessment["dissent_reports"]:
            with st.container(border=True):
                st.markdown(f"**{dissent['dissenting_agent']}** dissents from the composite assessment")
                st.write(dissent["dissent_basis"])
                st.write(f"Recommendation: {dissent['recommendation']}")
    else:
        st.caption("No dissenting agents.")
