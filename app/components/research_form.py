"""The new research form."""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st
from pydantic import ValidationError

from models.research import Depth, ResearchRequest
from models.source import SourceType
from services.research_service import NotConfigured, ResearchService

DEPTH_HELP = (
    "Quick: one pass over a few sources. Standard: adds a round to fill gaps. "
    "Deep: more queries, two gap rounds and more independent checks. Deeper runs cost more."
)


def render(service: ResearchService, go: Callable[..., None]) -> None:
    settings = service.settings
    st.title("New research")
    ready = not settings.problems()
    if not ready:
        st.warning("Research cannot start until the problems listed under System status are fixed.")
    depths = list(Depth)[: list(Depth).index(Depth(settings.max_research_depth)) + 1]
    with st.form("new-research"):
        topic = st.text_input("Topic", max_chars=200, placeholder="Remote work and productivity")
        question = st.text_area(
            "Research question",
            max_chars=2000,
            placeholder="Does working from home raise or lower productivity, and for which kinds of work?",
        )
        left, right = st.columns(2)
        depth = left.selectbox(
            "Research depth",
            depths,
            index=min(1, len(depths) - 1),
            format_func=lambda d: d.capitalize(),
            help=DEPTH_HELP,
        )
        length = right.selectbox("Report length", ["short", "medium", "long"], index=1, format_func=str.capitalize)
        kinds = left.multiselect(
            "Preferred source types",
            list(SourceType),
            format_func=lambda t: t.capitalize(),
            placeholder="No preference",
            help="Preferred types are read first; others are still used.",
        )
        ceiling = settings.max_research_sources
        limit = right.number_input("Maximum number of sources", 1, ceiling, min(12, ceiling))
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
    except NotConfigured as error:
        st.error(str(error))
    else:
        go("run", run_id)
        st.rerun()
