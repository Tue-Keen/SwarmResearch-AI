"""Side-by-side comparison of two runs."""

from __future__ import annotations

import streamlit as st

from app.components.common import status_badge, when
from services.research_service import ResearchService


def render(service: ResearchService) -> None:
    st.title("Compare runs")
    runs = [r for r in service.repository.list_runs(200) if r.status.finished]
    if len(runs) < 2:
        st.info("Finish at least two runs to compare them.")
        return
    columns = st.columns(2)

    def label(run) -> str:
        return f"{run.topic} · {when(run.created_at)}"

    left = columns[0].selectbox("First run", runs, format_func=label)
    right = columns[1].selectbox("Second run", [r for r in runs if r.id != left.id], format_func=label)
    result = service.compare(left.id, right.id)
    for column, run, only in (
        (columns[0], result.left, result.left_only_sources),
        (columns[1], result.right, result.right_only_sources),
    ):
        column.write(run.question)
        cells = column.columns(3)
        cells[0].metric("Quality", "–" if run.quality_score is None else run.quality_score)
        cells[1].metric("Sources", run.progress.sources_found)
        cells[2].metric("Verified", f"{run.progress.claims_verified} of {run.progress.claims_total}")
        with column.expander(f"Sources only in this run ({len(only)})"):
            for url in only:
                st.write(url)

    st.subheader(f"Claims in both ({len(result.shared_claims)})")
    if not result.shared_claims:
        st.caption("Only claims with nearly the same wording and numbers are matched.")
    for claim in result.shared_claims:
        st.markdown(f"- {claim.text} {status_badge(claim.left_status)} → {status_badge(claim.right_status)}")
    with st.expander(f"Sources in both ({len(result.shared_sources)})"):
        for url in result.shared_sources:
            st.write(url)
    columns = st.columns(2)
    for column, title, claims in (
        (columns[0], "Only in the first run", result.left_only_claims),
        (columns[1], "Only in the second run", result.right_only_claims),
    ):
        column.subheader(f"{title} ({len(claims)})")
        for text in claims:
            column.write(f"- {text}")
