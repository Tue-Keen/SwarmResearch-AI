"""Assembles the Markdown report. Tables, statuses and references come from stored data."""

from __future__ import annotations

from collections import Counter

from models.report import EpistemicLabel, ReportVersion, ResearchResult
from models.source import ContentStatus
from tools.citation_manager import cited_ids, format_reference, link_citations
from tools.source_evaluator import DISCLAIMER

LABELS = {
    EpistemicLabel.VERIFIED_FACT: "Verified fact",
    EpistemicLabel.INTERPRETATION: "Interpretation",
    EpistemicLabel.UNCERTAIN: "Uncertain",
    EpistemicLabel.UNSUPPORTED: "Unsupported claim",
}


def _cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").strip() or "–"


def _table(headers: list[str], rows: list[list[object]]) -> str:
    lines = [f"| {' | '.join(headers)} |", f"|{'|'.join(['---'] * len(headers))}|"]
    lines += [f"| {' | '.join(_cell(c) for c in row)} |" for row in rows]
    return "\n".join(lines)


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {' '.join(i.split())}" for i in items)


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def render_markdown(
    result: ResearchResult, version: ReportVersion, threshold: int, warnings: list[str] | None = None
) -> str:
    draft = version.draft
    parts = [f"# {draft.title}", f"*{_status_line(version, threshold)}*"]

    def section(number: int, title: str, *body: str) -> None:
        parts.append(f"## {number}. {title}")
        parts.extend(b for b in body if b and b.strip())

    section(1, "Executive Summary", draft.executive_summary)
    section(2, "Research Question", result.request.question, _interpretation(result))
    section(3, "Research Methodology", _methodology(result))
    section(
        4,
        "Key Findings",
        "\n".join(f"- **{LABELS[f.label]}:** {f.statement}" for f in draft.key_findings),
    )
    section(5, "Supporting Evidence", draft.supporting_evidence, _claims_table(result))
    section(6, "Statistical Analysis", draft.statistical_analysis, _data_tables(result))
    section(
        7,
        "Conflicting Evidence",
        draft.conflicting_evidence,
        _bullets([c.description + _cite(c.source_ids, c.description) for c in result.conflicts])
        or "No direct conflicts between the retrieved sources were identified.",
    )
    section(8, "Critical Analysis", draft.critical_analysis)
    section(9, "Limitations", draft.limitations, _automatic_limits(result, version, warnings or []))
    section(10, "Conclusions", draft.conclusions)
    body = "\n\n".join(parts)

    cited = set(cited_ids(body))
    sources = {s.id: s for s in result.sources}
    references = [f"- **{s.id}** {format_reference(s)}" for s in result.sources if s.id in cited]
    body = link_citations(body, sources)
    return body + "\n\n## 11. References\n\n" + ("\n".join(references) or "No sources were cited.") + "\n"


def _cite(ids: list[str], text: str) -> str:
    missing = [i for i in ids if i not in cited_ids(text)]
    return f" [{', '.join(missing)}]" if missing else ""


def _status_line(version: ReportVersion, threshold: int) -> str:
    if version.quality_score is None:
        return "This version did not complete its quality review."
    outcome = "passed" if version.approved else "did not pass"
    return (
        f"Quality score {version.quality_score}/100 (threshold {threshold}): {outcome} the automated "
        f"review. Version {version.version}. AI-generated; check key facts before relying on them."
    )


def _interpretation(result: ResearchResult) -> str:
    return f"Interpreted as: {result.plan.interpretation}" if result.plan else ""


def _methodology(result: ResearchResult) -> str:
    access = Counter(s.content_status for s in result.sources)
    primary = sum(s.is_primary for s in result.sources)
    verdicts = Counter(c.status for c in result.claims)
    lines = [
        f"{_plural(len(result.queries), 'search query').replace('querys', 'queries')} produced "
        f"{_plural(len(result.sources), 'distinct source')} ({primary} primary). "
        f"Text read: {access[ContentStatus.FULL_TEXT]} full page, {access[ContentStatus.ABSTRACT]} "
        f"abstract only, {access[ContentStatus.SNIPPET]} search excerpt only.",
        f"{_plural(len(result.claims), 'claim')} went to a separate fact-checking agent"
        + (
            ": " + ", ".join(f"{n} {s.replace('_', ' ').lower()}" for s, n in verdicts.most_common()) + "."
            if verdicts
            else "."
        ),
        "Software confirmed that every quotation in the evidence appears in the stored source text. "
        "It did not confirm that the sources themselves are right.",
    ]
    return "\n\n".join(lines)


def _claims_table(result: ResearchResult) -> str:
    if not result.claims:
        return "No checkable claims were extracted."
    rows = []
    for claim in result.claims:
        ids = list(dict.fromkeys(e.source_id for e in claim.evidence))
        cited = f"[{', '.join(ids)}]" if ids else "none"
        rows.append([claim.id, claim.text, claim.status.replace("_", " "), claim.explanation, cited])
    return _table(["Claim", "Statement", "Status", "Why", "Evidence"], rows)


def _data_tables(result: ResearchResult) -> str:
    if not result.data_points:
        return "No figures could be verified against the retrieved sources."
    blocks = [
        _table(
            ["ID", "Metric", "Entity", "Period", "Value", "Source"],
            [
                [d.id, d.metric, d.entity, d.period, f"{d.value:,.10g} {d.unit}", f"[{d.source_id}]"]
                for d in result.data_points
            ],
        )
    ]
    if result.calculations:
        blocks.append("Calculated by software from the figures above:")
        blocks.append(
            _table(
                ["Calculation", "Method", "Inputs", "Result"],
                [
                    [c.label, c.operation.replace("_", " "), ", ".join(c.inputs), f"{c.result:,.6g} {c.unit}"]
                    for c in result.calculations
                ],
            )
        )
    return "\n\n".join(blocks)


def _automatic_limits(result: ResearchResult, version: ReportVersion, warnings: list[str]) -> str:
    notes = []
    excerpts = [s.id for s in result.sources if s.content_status == ContentStatus.SNIPPET]
    if excerpts:
        notes.append(f"These pages could not be read, only their search excerpts: {', '.join(excerpts)}.")
    if version.audit.unsupported_numbers:
        notes.append(
            "These numbers in the text could not be matched to a source: "
            f"{', '.join(version.audit.unsupported_numbers)}."
        )
    if version.audit.nothing_verified:
        notes.append("None of the claims could be verified, so the quality score is limited to 60.")
    if version.audit.uncited_findings:
        notes.append(f"{_plural(len(version.audit.uncited_findings), 'finding')} above has no supporting source.")
    notes += [w for w in warnings if "search failed" in w or "failed:" in w]
    notes.append(DISCLAIMER)
    return "Recorded automatically:\n\n" + _bullets(notes)
