"""Page layout and navigation."""

from __future__ import annotations

import streamlit as st

from app.components import comparison, monitor, research_form, results
from app.components.common import STATUS_TEXT, when
from database.repository import RunNotFound, RunSummary
from services.research_service import ResearchService, get_service


def go(view: str, run_id: str | None = None) -> None:
    st.query_params.clear()
    st.query_params["view"] = view
    if run_id:
        st.query_params["run"] = run_id


def render() -> None:
    st.set_page_config(page_title="SwarmResearch AI", page_icon=":material/travel_explore:", layout="wide")
    service = get_service()
    view = st.query_params.get("view", "home")
    run_id = st.query_params.get("run")
    _sidebar(service)
    if view == "new":
        research_form.render(service, go)
    elif view == "compare":
        comparison.render(service)
    elif view == "run" and run_id:
        _run_page(service, run_id)
    else:
        _home(service)


def _sidebar(service: ResearchService) -> None:
    with st.sidebar:
        st.subheader("SwarmResearch AI")
        st.button("New research", icon=":material/add:", type="primary", width="stretch", on_click=go, args=("new",))
        st.button("All research", icon=":material/history:", width="stretch", on_click=go, args=("home",))
        st.button("Compare runs", icon=":material/compare_arrows:", width="stretch", on_click=go, args=("compare",))
        st.divider()
        _system_status(service)


def _system_status(service: ResearchService) -> None:
    settings = service.settings
    problems = settings.problems()
    st.markdown("**System status**")
    if problems:
        st.error("Not ready:\n" + "\n".join(f"- {p}" for p in problems))
    else:
        st.success("Ready", icon=":material/check:")
    if not problems and st.button("Test the model", icon=":material/network_check:", width="stretch"):
        with st.spinner("Asking the model a question..."):
            check = service.check_model()
        (st.success if check.ok else st.error)(check.message)
    for notice in settings.notices():
        st.caption(notice)
    web = settings.search_provider if settings.web_search_ready else "off"
    st.caption(f"Model: {settings.openai_model or 'not set'}")
    st.caption(f"Web search: {web}")
    st.caption(f"Academic: {', '.join(settings.academic_provider_list) or 'off'}")


def _home(service: ResearchService) -> None:
    st.title("SwarmResearch AI")
    st.write(
        "A team of AI agents plans the research, reads sources, checks each claim against them, "
        "and writes a cited report."
    )
    runs = service.repository.list_runs(200)
    if not runs:
        st.info("No research yet. Choose **New research** to start.")
        return
    needle = st.text_input("Search your research", placeholder="Topic or question", key="history_search").lower()
    shown = [r for r in runs if needle in f"{r.topic} {r.question}".lower()]
    recent, older = (shown[:5], shown[5:]) if not needle else (shown, [])
    st.subheader("Recent research" if not needle else f"Matches ({len(shown)})")
    for run in recent:
        _run_card(run)
    if older:
        st.subheader("Research history")
        for run in older:
            _run_card(run)


def _run_card(run: RunSummary) -> None:
    with st.container(border=True):
        text, action = st.columns([6, 1], vertical_alignment="center")
        text.markdown(f"**{_plain(run.topic)}**")
        text.write(_plain(run.question))
        score = f" · Quality {run.quality_score}/100" if run.quality_score is not None else ""
        text.caption(f"{STATUS_TEXT[run.status]} · {when(run.created_at)} · {run.depth}{score}")
        action.button("Open", key=f"open-{run.id}", width="stretch", on_click=go, args=("run", run.id))


def _plain(text: str) -> str:
    """Show user text literally instead of as Markdown."""
    for char in "\\`*_[]<>#$|~:":
        text = text.replace(char, "\\" + char)
    return text


def _run_page(service: ResearchService, run_id: str) -> None:
    try:
        run = service.repository.summary(run_id)
    except RunNotFound:
        st.warning("This research no longer exists.")
        return
    st.title(_plain(run.topic))
    st.write(_plain(run.question))
    if not run.status.finished:
        monitor.render_live(service, run_id)
        return
    st.caption(f"{STATUS_TEXT[run.status]} · started {when(run.created_at)} · {run.depth}")
    if run.progress.error:
        st.error(run.progress.error)
    results.render(service, run, go)
