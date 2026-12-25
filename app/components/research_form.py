"""The new research form."""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st
from pydantic import ValidationError

from models.research import Depth, ResearchRequest
from models.source import SourceType
from services.research_service import NotConfigured, QueueFull, ResearchService

DEPTH_HELP = (
    "Quick: one pass over a few sources. Standard: adds a round to fill gaps. "
    "Deep: more queries, two gap rounds and more independent checks. Deeper runs cost more."
)


def prefill(request: ResearchRequest) -> None:
    """Fill the form with an earlier request."""
    st.session_state["form_topic"] = request.topic
    st.session_state["form_question"] = request.question
    st.session_state["form_depth"] = request.depth
    st.session_state["form_length"] = request.report_length
    st.session_state["form_kinds"] = list(request.preferred_source_types)
    st.session_state["form_sources"] = request.max_sources


def _defaults(depths: list[Depth], ceiling: int) -> None:
    """Fill what is missing, and correct what the current settings no longer allow."""
    state = st.session_state
    if state.get("form_depth") not in depths:
        state["form_depth"] = depths[-1] if "form_depth" in state else depths[min(1, len(depths) - 1)]
    state.setdefault("form_length", "medium")
    state["form_sources"] = min(state.get("form_sources", 12), ceiling)


def render(service: ResearchService, go: Callable[..., None]) -> None:
    settings = service.settings
    st.title("New research")
    ready = not settings.problems()
    if not ready:
        st.warning("Research cannot start until the problems listed under System status are fixed.")
    depths = list(Depth)[: list(Depth).index(Depth(settings.max_research_depth)) + 1]
    ceiling = settings.max_research_sources
    _defaults(depths, ceiling)
    if settings.max_run_seconds:
        st.caption(
            f"A run stops after {settings.max_run_seconds // 60} minutes (MAX_RUN_SECONDS); 0 removes the limit."
        )
    with st.form("new-research"):
        topic = st.text_input("Topic", key="form_topic", max_chars=200, placeholder="Remote work and productivity")
        question = st.text_area(
            "Research question",
            key="form_question",
            max_chars=2000,
            placeholder="Does working from home raise or lower productivity, and for which kinds of work?",
        )
        left, right = st.columns(2)
        depth = left.selectbox(
            "Research depth",
            depths,
            key="form_depth",
            format_func=lambda d: d.capitalize(),
            help=DEPTH_HELP,
        )
        length = right.selectbox(
            "Report length", ["short", "medium", "long"], key="form_length", format_func=str.capitalize
        )
        kinds = left.multiselect(
            "Preferred source types",
            list(SourceType),
            key="form_kinds",
            format_func=lambda t: t.capitalize(),
            placeholder="No preference",
            help="Preferred types are read first; others are still used.",
        )
        limit = right.number_input("Maximum number of sources", 1, ceiling, key="form_sources")
        submitted = st.form_submit_button("Start research", type="primary", disabled=not ready)
    if not submitted:
        return
    try:
        request = ResearchRequest(
            topic=topic,
            question=question,
            depth=depth,
            preferred_source_types=kinds,
            max_sources=int(limit),
            report_length=length,
        )
        run_id = service.start(request)
    except ValidationError as error:
        names = {"topic": "Topic", "question": "Research question"}
        for problem in error.errors():
            field = str(problem["loc"][0])
            st.error(f"{names.get(field, field)}: {problem['msg'].replace('String', 'It')}.")
    except (NotConfigured, QueueFull) as error:
        st.error(str(error))
    else:
        go("run", run_id)
        st.rerun()
