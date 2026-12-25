"""Live view of a run, read from the state the workflow records."""

from __future__ import annotations

import streamlit as st

from agents import (
    academic_researcher,
    coordinator,
    critical_analyst,
    data_analyst,
    fact_checker,
    quality_reviewer,
    report_writer,
    researcher,
)
from app.components.common import AGENT_TEXT, STAGE_TEXT, duration_since
from database.repository import RunNotFound
from models.research import AgentState, RunStatus
from services.research_service import ResearchService

TEAM = [
    m.name
    for m in (
        coordinator.PLANNER,
        researcher.SPEC,
        academic_researcher.SPEC,
        data_analyst.SPEC,
        fact_checker.SPEC,
        critical_analyst.SPEC,
        report_writer.SPEC,
        quality_reviewer.SPEC,
    )
]


@st.fragment(run_every=2)
def render_live(service: ResearchService, run_id: str) -> None:
    try:
        run = service.repository.summary(run_id)
    except RunNotFound:
        st.rerun(scope="app")
        return
    if run.status.finished:
        st.rerun(scope="app")
    progress = run.progress
    heading, action = st.columns([5, 1], vertical_alignment="center")
    revision = f" (revision {progress.revision})" if progress.revision else ""
    heading.subheader("Cancelling" if run.cancelling else STAGE_TEXT[progress.stage] + revision)
    if action.button("Cancel", width="stretch", disabled=run.cancelling):
        service.cancel(run_id)
        st.rerun(scope="app")
    if run.cancelling:
        st.info("The run will stop when the current model call returns.")
    elif run.status == RunStatus.QUEUED:
        ahead = {0: "It is next", 1: "One run is ahead of it"}.get(
            run.runs_ahead, f"{run.runs_ahead} runs are ahead of it"
        )
        st.caption(f"Waiting for a free place. {ahead}.")
    else:
        st.caption(
            f"Running for {duration_since(progress.started_at)} · this step for "
            f"{duration_since(progress.stage_started_at)}. You can close this page; keep the application running."
        )

    cells = st.columns(4)
    cells[0].metric("Sources found", progress.sources_found)
    cells[1].metric("Claims checked", f"{progress.claims_checked} of {progress.claims_total}")
    cells[2].metric("Claims verified", progress.claims_verified)
    cost = f" · ${progress.cost_usd:.3f}" if progress.cost_usd else ""
    cells[3].metric("Model calls started", progress.llm_calls, help=f"{progress.tokens_used:,} tokens{cost}")

    st.markdown("**Agents**")
    for row in range(0, len(TEAM), 4):
        for cell, name in zip(st.columns(4), TEAM[row : row + 4], strict=False):
            with cell.container(border=True):
                st.markdown(f"**{name.replace('-', ' ')}**")
                st.markdown(AGENT_TEXT[progress.agents.get(name, AgentState.IDLE)])
    if progress.warnings:
        with st.expander(f"Warnings ({len(progress.warnings)})", expanded=True):
            for warning in progress.warnings:
                st.write(f"- {warning}")
