"""Agent 8: the final, independent review."""

from __future__ import annotations

from agents.base import AgentSpec
from models.report import AuditResult, QualityReview, ReportDraft, ReviewIssue

SPEC = AgentSpec(
    key="reviewer",
    name="Final-Quality-Reviewer",
    description="You carry out the final independent quality review of a research report.",
    instructions="""
Compare the audited draft with the research record. Score each dimension from 0 to 100 and give an
overall score. Be strict: 85 or more means it could be published as it stands. Check that each
cited source supports the sentence it follows, that conclusions do not go beyond the evidence,
that conflicts and limitations are disclosed, and that the question is answered. List each real
problem with its severity and who must fix it: primary, academic or data when new evidence is
needed (include search queries), fact_checker for a doubtful verdict, writer for the text. Do not
invent problems to seem thorough.
""",
    output=QualityReview,
    shares_material=True,
)


def audited_draft_message(draft: ReportDraft, audit: AuditResult) -> str:
    """What the reviewer receives from the audit step."""
    return (
        "Review the audited draft below against the research record given earlier. It replaces the "
        "writer's original draft.\n\nAutomatic audit findings (made by software, so treat them as "
        f"facts):\n{audit.model_dump_json()}\n\nAudited draft (JSON):\n{draft.model_dump_json()}"
    )


def final_score(review: QualityReview, audit: AuditResult) -> int:
    """The reviewer's score, limited by the audit and by its own dimension scores."""
    scores = list(review.scores.model_dump().values())
    average = round(sum(scores) / len(scores))
    # Good prose cannot buy back poor accuracy.
    weakest = min(review.scores.factual_accuracy, review.scores.citation_validity)
    return min(review.overall_score, average + 10, weakest + 10, audit.score_cap)


def is_approved(score: int, review: QualityReview, threshold: int) -> bool:
    return score >= threshold and not any(i.severity == "critical" for i in review.issues)


def audit_issues(audit: AuditResult) -> list[ReviewIssue]:
    """The audit's findings, as instructions for the next revision."""
    issues = []
    if audit.unknown_citations:
        issues.append(
            ReviewIssue(
                severity="critical",
                description=f"These citations do not exist and were removed: {', '.join(audit.unknown_citations)}.",
                suggested_fix="Cite only ids in the record, or drop the statement.",
            )
        )
    if audit.unsupported_numbers:
        issues.append(
            ReviewIssue(
                severity="critical",
                description=f"These numbers are in no source: {', '.join(audit.unsupported_numbers)}.",
                suggested_fix="Remove them or use the numbers in the record.",
            )
        )
    if audit.nothing_verified:
        issues.append(
            ReviewIssue(
                severity="major",
                description="No claim is verified, so the question is not settled.",
                suggested_fix="Say plainly in the summary and conclusions what the evidence cannot answer.",
            )
        )
    if audit.uncited_findings:
        issues.append(
            ReviewIssue(severity="major", description=f"Findings without a source: {audit.uncited_findings}.")
        )
    return issues
