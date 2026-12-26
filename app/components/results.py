"""Finished research: summary, claims, sources, agent work and downloads."""

from __future__ import annotations

import json
from collections.abc import Callable

import pandas as pd
import streamlit as st

from app.components.common import STAGE_TEXT, status_badge
from database.repository import RunSummary
from models.claim import Claim, VerificationStatus
from models.report import ReportVersion, ResearchResult
from models.research import RunProgress
from reports.renderer import LABELS
from services.research_service import ResearchService
from tools.citation_manager import link_citations
from tools.source_evaluator import DISCLAIMER

S = VerificationStatus


@st.cache_data(max_entries=20, show_spinner=False)
def _pdf(run_id: str, version: int, _service: ResearchService) -> bytes:
    return _service.export(run_id, "pdf", version)[0]


def render(service: ResearchService, run: RunSummary, go: Callable[..., None]) -> None:
    result = service.repository.load_result(run.id)
    version = _choose_version(result)
    if version:
        _headline(service, run, result, version)
    else:
        st.info("No report was produced. What the agents had gathered is below.")
        _delete(service, run, go)
    if run.progress.warnings:
        with st.expander(f"Warnings from this run ({len(run.progress.warnings)})"):
            for warning in run.progress.warnings:
                st.write(f"- {warning}")
    if run.progress.stage_seconds or run.progress.agent_use:
        with st.expander("Where the time went"):
            _times(run.progress)

    names = ["Summary", "Full report"] if version else []
    names += [f"Claims ({len(result.claims)})", "Conflicts", "Data", f"Sources ({len(result.sources)})", "Agent work"]
    tabs = dict(zip([n.split(" (")[0] for n in names], st.tabs(names), strict=True))
    if version:
        with tabs["Summary"]:
            _summary(result, version)
        with tabs["Full report"]:
            st.markdown(version.markdown)
    with tabs["Claims"]:
        _claims(result)
    with tabs["Conflicts"]:
        _conflicts(result)
    with tabs["Data"]:
        _data(result)
    with tabs["Sources"]:
        _sources(result)
    with tabs["Agent work"]:
        _agent_work(service, run.id)


def _duration(seconds: float) -> str:
    if seconds < 1:
        return "Under 1 s"
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} min {rest} s" if minutes else f"{rest} s"


def _times(progress: RunProgress) -> None:
    steps = sorted(progress.stage_seconds.items(), key=lambda item: item[1], reverse=True)
    if steps:
        rows = [{"Step": STAGE_TEXT[stage], "Time": _duration(seconds)} for stage, seconds in steps]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Steps follow one another, so their times add up. After a resume, only the time since then counts.")
    agents = sorted(progress.agent_use.items(), key=lambda item: item[1].seconds, reverse=True)
    if agents:
        rows = [
            {
                "Agent": name.replace("-", " "),
                "Waited for the model": _duration(use.seconds),
                "Model calls": use.calls,
                "Tokens read": _tokens(use.input_tokens),
                "Tokens written": _tokens(use.output_tokens),
            }
            for name, use in agents
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(
            "Some agents work at the same time, so their times overlap and do not add up. If the model answers one "
            "request at a time, an agent's time includes waiting for its turn. Only tokens that the model reported "
            "are counted; a failed call often reports none."
        )


def _tokens(count: int | None) -> str:
    return "Not reported" if count is None else f"{count:,}"


def _choose_version(result: ResearchResult) -> ReportVersion | None:
    if len(result.versions) < 2:
        return result.final
    best = result.final
    return st.selectbox(
        "Report version",
        result.versions,
        index=result.versions.index(best),
        format_func=lambda v: (
            f"Version {v.version} · "
            f"{'not scored' if v.quality_score is None else f'{v.quality_score}/100'}"
            f"{' · best' if v is best or v.version == best.version else ''}"
        ),
    )


def _headline(service: ResearchService, run: RunSummary, result: ResearchResult, version: ReportVersion) -> None:
    cells = st.columns(4)
    score = "Not scored" if version.quality_score is None else f"{version.quality_score}/100"
    cells[0].metric("Quality score", score)
    cells[1].metric("Verified claims", sum(c.status == S.VERIFIED for c in result.claims))
    cells[2].metric("Sources", len(result.sources))
    cells[3].metric("Conflicts found", len(result.conflicts))
    if version.quality_score is None:
        st.warning("The quality review did not finish, so this report has no score. Read it with care.")
    elif not version.approved:
        st.warning(
            f"This report did not pass the quality review (threshold {service.settings.quality_threshold}). "
            + ("None of its claims could be verified. " if version.audit.nothing_verified else "")
            + "Read it with care."
        )
    name = f"research-{run.id[:8]}-v{version.version}"
    buttons = st.columns(4)
    buttons[0].download_button(
        "Markdown", version.markdown, f"{name}.md", "text/markdown", icon=":material/download:", width="stretch"
    )
    buttons[1].download_button(
        "PDF",
        _pdf(run.id, version.version, service),
        f"{name}.pdf",
        "application/pdf",
        icon=":material/download:",
        width="stretch",
    )
    buttons[2].download_button(
        "All data (JSON)",
        result.model_dump_json(indent=2),
        f"{name}.json",
        "application/json",
        icon=":material/download:",
        width="stretch",
    )
    with buttons[3]:
        _delete(service, run, go=None)


def _delete(service: ResearchService, run: RunSummary, go: Callable[..., None] | None) -> None:
    with st.popover("Delete", icon=":material/delete:", width="stretch"):
        st.write("Delete this research, its sources and every report version? This cannot be undone.")
        if st.button("Delete permanently", type="primary", key=f"delete-{run.id}"):
            service.repository.delete(run.id)
            st.query_params.clear()
            st.rerun()


def _linked(text: str, result: ResearchResult) -> str:
    return link_citations(text, {s.id: s for s in result.sources}).replace("$", "\\$")


def _summary(result: ResearchResult, version: ReportVersion) -> None:
    st.subheader("Executive summary")
    st.markdown(_linked(version.draft.executive_summary, result))
    st.subheader("Main findings")
    for finding in version.draft.key_findings:
        st.markdown(f"- **{LABELS[finding.label]}:** {_linked(finding.statement, result)}")
    if version.review:
        with st.expander("Quality review"):
            st.write(version.review.summary)
            scores = version.review.scores.model_dump()
            table = pd.DataFrame(
                {"Dimension": [k.replace("_", " ").capitalize() for k in scores], "Score": scores.values()}
            )
            st.dataframe(table, hide_index=True, width="stretch")
            for issue in version.review.issues:
                st.write(f"- **{issue.severity.capitalize()}:** {issue.description}")


def _claims(result: ResearchResult) -> None:
    groups = [
        ("Verified", {S.VERIFIED}),
        ("Partly verified or outdated", {S.PARTIALLY_VERIFIED, S.OUTDATED}),
        ("Contradicted", {S.CONTRADICTED}),
        ("Unverified", {S.UNVERIFIED}),
    ]
    if not result.claims:
        st.write("No claims were extracted.")
    for title, statuses in groups:
        claims = [c for c in result.claims if c.status in statuses]
        if claims:
            st.subheader(f"{title} ({len(claims)})")
        for claim in claims:
            _claim(claim, result)


def _claim(claim: Claim, result: ResearchResult) -> None:
    urls = {s.id: s for s in result.sources}
    with st.container(border=True):
        st.markdown(f"{status_badge(claim.status)} **{claim.id}** {_linked(claim.text, result)}")
        st.caption(_linked(claim.explanation, result))
        if claim.evidence or claim.flags:
            with st.expander(f"Evidence ({len(claim.evidence)})"):
                for item in claim.evidence:
                    source = urls.get(item.source_id)
                    verb = "Supports" if item.stance == "supports" else "Contradicts"
                    title = source.title if source else item.source_id
                    st.markdown(f"**{verb}** · {_linked(f'[{item.source_id}]', result)} {title}")
                    st.text(f"“{item.quote}”")
                for flag in claim.flags:
                    st.write(f"- Flag: {flag}")


def _conflicts(result: ResearchResult) -> None:
    if not result.conflicts:
        st.write("No direct conflicts between the retrieved sources were identified.")
    for conflict in result.conflicts:
        with st.container(border=True):
            st.markdown(_linked(conflict.description, result))
            st.caption("Sources: " + _linked(f"[{', '.join(conflict.source_ids)}]", result))


def _data(result: ResearchResult) -> None:
    if not result.data_points:
        st.write("No figures could be verified against the retrieved sources.")
        return
    frame = pd.DataFrame([d.model_dump(exclude={"quote"}) for d in result.data_points])
    st.dataframe(frame, hide_index=True, width="stretch")
    # Chart only numbers that are comparable: the same metric in the same unit.
    for (metric, unit), group in frame.groupby(["metric", "unit"]):
        if len(group) < 2:
            continue
        group = group.assign(
            label=[" · ".join(x for x in (r.entity, r.period, r.source_id) if x) for r in group.itertuples()]
        )
        st.markdown(f"**{metric}**" + (f" ({unit})" if unit else ""))
        st.bar_chart(group, x="label", y="value", x_label="", y_label=unit or "Value", horizontal=True)
    if result.calculations:
        st.markdown("**Calculated by software**")
        st.dataframe(
            pd.DataFrame([c.model_dump() | {"inputs": ", ".join(c.inputs)} for c in result.calculations]),
            hide_index=True,
            width="stretch",
        )


def _sources(result: ResearchResult) -> None:
    st.caption(DISCLAIMER)
    rows = [
        {
            "ID": s.id,
            "Score": s.score.overall if s.score else None,
            "Title": s.title,
            "Notes": "; ".join(s.credibility_notes),
            "Link": s.url,
            "Publisher": s.publisher,
            "Date": (s.published_at or "Unknown")[:10],
            "Type": s.source_type.capitalize(),
            "Kind": "Primary" if s.is_primary else "Secondary",
            "Text read": s.content_status.replace("_", " ").capitalize(),
        }
        for s in result.sources
    ]
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        column_config={
            "Link": st.column_config.LinkColumn(display_text="Open"),
            "Score": st.column_config.NumberColumn("Credibility", format="%d / 100", width="small"),
            "Title": st.column_config.TextColumn(width="medium"),
            "Notes": st.column_config.TextColumn("Why", width="large"),
        },
    )


def _agent_work(service: ResearchService, run_id: str) -> None:
    records = service.repository.agent_outputs(run_id)
    if not records:
        st.write("No agent finished a step.")
    for record in records:
        with st.expander(f"{record.agent.replace('-', ' ')} · {record.stage.replace('_', ' ')}"):
            st.json(json.loads(record.output), expanded=1)
