"""Page layout and navigation."""

from __future__ import annotations

import streamlit as st

from app.components import comparison, monitor, research_form, results
from app.components.common import STATUS_TEXT, status_text, when
from app.components.login import allowed
from database.repository import RunNotFound, RunSummary
from models.research import RunStatus
from services.research_service import NotConfigured, NotResumable, QueueFull, ResearchService, get_service


def go(view: str, run_id: str | None = None) -> None:
    st.query_params.clear()
    st.query_params["view"] = view
    if run_id:
        st.query_params["run"] = run_id


PAGE = 20


def render() -> None:
    st.set_page_config(page_title="tueswarm", page_icon=":material/travel_explore:", layout="wide")
    service = get_service()
    if not allowed(service.settings):
        return
    view = st.query_params.get("view", "home")
    run_id = st.query_params.get("run")
    with st.sidebar:
        _system_status(service)
    # In the page rather than the sidebar, which stays open over the page on a phone.
    with st.container(horizontal=True):
        st.button("New research", icon=":material/add:", type="primary", on_click=go, args=("new",))
        st.button("All research", icon=":material/history:", on_click=go, args=("home",))
        st.button("Compare runs", icon=":material/compare_arrows:", on_click=go, args=("compare",))
    if view == "new":
        research_form.render(service, go)
    elif view == "compare":
        comparison.render(service)
    elif view == "run" and run_id:
        _run_page(service, run_id)
    else:
        _home(service)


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
    st.title("tueswarm")
    st.write(
        "A team of AI agents plans the research, reads sources, checks each claim against them, "
        "and writes a cited report."
    )
    if not service.repository.list_runs(1):
        st.info("No research yet. Choose **New research** to start.")
        return
    search = st.text_input("Search your research", placeholder="Topic or question", key="history_search")
    _run_list(service, search)


@st.fragment(run_every=5)
def _run_list(service: ResearchService, search: str) -> None:
    shown = st.session_state.setdefault("runs_shown", PAGE)
    runs = service.repository.list_runs(shown + 1, search=search)
    if not runs:
        st.write("No research matches that search.")
    if not search and runs:
        st.subheader("Recent research")
    for index, run in enumerate(runs[:shown]):
        if index == 5 and not search:
            st.subheader("Research history")
        _run_card(run)
    if len(runs) > shown and st.button("Show more"):
        st.session_state["runs_shown"] = shown + PAGE
        st.rerun(scope="fragment")


def _run_card(run: RunSummary) -> None:
    with st.container(border=True):
        text, action = st.columns([6, 1], vertical_alignment="center")
        text.markdown(f"**{_plain(run.topic)}**")
        text.write(_plain(run.question))
        score = f" · Quality {run.quality_score}/100" if run.quality_score is not None else ""
        text.caption(f"{status_text(run)} · {when(run.created_at)} · {run.depth}{score}")
        if action.button("Open", key=f"open-{run.id}", width="stretch"):
            go("run", run.id)
            st.rerun(scope="app")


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
    _next_steps(service, run)
    results.render(service, run, go)


def _next_steps(service: ResearchService, run: RunSummary) -> None:
    with st.container(horizontal=True):
        if run.status != RunStatus.COMPLETED:
            help_text = "Continues after the last finished step, keeping the sources and claims already gathered."
            if st.button("Resume", icon=":material/resume:", type="primary", help=help_text):
                try:
                    service.resume(run.id)
                except (NotConfigured, NotResumable, QueueFull) as error:
                    st.error(str(error))
                else:
                    st.rerun()
        if st.button("Run again", icon=":material/replay:", help="Opens the form with the same question and settings."):
            research_form.prefill(service.repository.load_result(run.id).request)
            go("new")
            st.rerun()
