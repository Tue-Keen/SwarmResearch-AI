"""The research pipeline: plan, gather, research in parallel, verify, write, review, revise."""

from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any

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
from agents.base import AgentReplyError
from config.metrics import METRICS
from config.settings import Settings
from models.claim import Claim, VerificationStatus
from models.report import AuditResult, QualityReview, ReportDraft, ReportVersion, ResearchResult, ReviewIssue
from models.research import (
    DEPTH_PROFILES,
    AcademicFindings,
    ClaimDraft,
    CriticalAnalysis,
    DataFindings,
    Depth,
    PrimaryFindings,
    ResearchRequest,
    Stage,
    Subtask,
)
from models.source import Source
from orchestration.agent_manager import AgentManager
from orchestration.state_manager import RunCancelled, RunGuard, RunStopped, StateManager
from reports.renderer import render_markdown
from tools.citation_manager import SourceRegistry, remove_unknown_citations
from tools.collector import Collector, evidence_pack
from tools.numbers import values_in
from tools.passages import passages_for_claims
from tools.safety import wrap_untrusted
from tools.source_evaluator import search_terms

log = logging.getLogger("tueswarm.workflow")

RESEARCH_AGENTS = {
    "primary": researcher.SPEC,
    "academic": academic_researcher.SPEC,
    "data": data_analyst.SPEC,
}
CollectorFactory = Callable[[SourceRegistry, ResearchRequest, StateManager, RunGuard], Collector]


class ResearchFailed(RuntimeError):
    """The run could not produce a report. The message is meant for the user."""


class CitationAuditStep:
    """Sits between the writer and the reviewer in the SequentialWorkflow.

    It is code, not a model: it removes invented citations, corrects labels and flags unknown
    numbers, then passes the audited draft to the reviewer.
    """

    agent_name = "Citation-Auditor"

    def __init__(self, manager: AgentManager, result: ResearchResult, brief: str):
        self._manager = manager
        self._brief = brief
        self._result = result
        self.draft: ReportDraft | None = None
        self.audit = AuditResult()

    def run(self, task: str, *args: Any, **kwargs: Any) -> str:
        written = self._manager.read(report_writer.SPEC, task, self._brief)
        self.draft, self.audit = report_writer.audit_draft(written, self._result)
        return quality_reviewer.audited_draft_message(self.draft, self.audit)


class ResearchWorkflow:
    """Runs one research request. Create a new instance for every run."""

    def __init__(
        self,
        settings: Settings,
        manager: AgentManager,
        state: StateManager,
        guard: RunGuard,
        collector_factory: CollectorFactory,
        on_save: Callable[[ResearchResult], None] = lambda r: None,
    ):
        self.settings = settings
        self.manager = manager
        self.state = state
        self.guard = guard
        self.collector_factory = collector_factory
        self.on_save = on_save
        self.result: ResearchResult | None = None
        self.checked: set[str] = set()

    def run(self, request: ResearchRequest, saved: ResearchResult | None = None) -> ResearchResult:
        """Run a request. With ``saved``, continue an interrupted run after its last finished step."""
        order = list(Depth)
        allowed = Depth(self.settings.max_research_depth)
        if order.index(request.depth) > order.index(allowed):
            self.state.warn(f"Depth was reduced to {allowed}, the configured maximum.")
            request = request.model_copy(update={"depth": allowed})
        self.request = request
        self.profile = DEPTH_PROFILES[request.depth]
        self.max_sources = min(request.max_sources, self.settings.max_research_sources)
        self.registry = SourceRegistry(self.max_sources)
        self.collector = self.collector_factory(self.registry, request, self.state, self.guard)
        self.result = saved.model_copy(update={"request": request}) if saved else ResearchResult(request=request)
        self.registry.restore(self.result.sources)
        self.collector.queries = list(self.result.queries)
        self.checked = {c.id for c in self.result.claims if c.checked}
        self.state.sources(len(self.registry))
        self.state.claims(self.result.claims, len(self.checked))

        try:
            self._plan()
            self._research()
            self._verify()
            self._write_and_review()
        except RunStopped as stop:
            # A finished draft is worth keeping even if a limit stopped a later revision.
            if self.result.final is None or isinstance(stop, RunCancelled):
                raise
            self.state.warn(f"{stop} The best report finished before that was kept.")
        if isinstance(self.guard.stopped, RunCancelled):
            raise self.guard.stopped
        self._save()
        return self.result

    def _done(self, step: str) -> bool:
        return step in self.result.completed

    def _finish(self, step: str) -> None:
        self.result.completed.append(step)
        self._save()

    # --- 1. Planning -------------------------------------------------------------------------

    def _plan(self) -> None:
        if self._done("plan"):
            return
        self.state.stage(Stage.PLANNING)
        today = datetime.now(UTC).date().isoformat()
        plan = self.manager.run_one(coordinator.PLANNER, coordinator.plan_task(self.request, self.profile, today))
        self.result.plan = coordinator.complete_plan(plan, self.request, self.profile)
        self._finish("plan")

    # --- 2. Gathering and parallel research --------------------------------------------------

    def _research(self) -> None:
        if not self._done("gather"):
            self.state.stage(Stage.GATHERING)
            # Room is held back for follow-up research and independent verification.
            # The question itself is searched too, in case the planned queries miss the point.
            words = " ".join(search_terms(f"{self.request.topic} {self.request.question}"))
            asked = Subtask(agent="academic", question=self.request.question, search_queries=[words])
            self._collect([asked, *self.result.plan.subtasks], self._limit(0.65))
            if not self._readable(self.registry.all()):
                detail = " ".join(self.state.progress.warnings[-3:])
                raise ResearchFailed(f"No readable sources were found, so no report was written. {detail}".strip())
            self._finish("gather")
        if not self._done("research"):
            self._run_research_agents(
                list(RESEARCH_AGENTS), self.result.plan.subtasks, self.registry.all(), required=True
            )
            self._finish("research")
        if not self._done("gaps"):
            self._fill_gaps()
            self._finish("gaps")

    def _fill_gaps(self) -> None:
        for _ in range(self.profile.gap_rounds):
            self.state.stage(Stage.COORDINATOR_REVIEW)
            try:
                review = self.manager.run_one(
                    coordinator.REVIEWER, coordinator.review_task(self.result, self.result.claims)
                )
            except AgentReplyError as error:
                self.state.warn(f"The coordinator's review was skipped: {error}")
                break
            self.result.open_questions = list(
                dict.fromkeys([*self.result.open_questions, *review.concerns, *review.missing_information])
            )
            self._save()
            if review.sufficient or not review.follow_up_subtasks:
                break
            self.state.stage(Stage.GATHERING)
            tasks = review.follow_up_subtasks[: self.profile.max_subtasks]
            sources = self._collect(tasks, self._limit(0.75))
            if not self._readable(sources):
                break
            self._run_research_agents(list(dict.fromkeys(t.agent for t in tasks)), tasks, sources)

    def _limit(self, share: float) -> int:
        """Part of the source allowance. At least one place is kept for revisions if they can happen."""
        kept = 1 if self.settings.max_revision_loops and self.max_sources > 2 else 0
        return max(1, min(round(self.max_sources * share), self.max_sources - kept))

    def _collect(self, tasks: list[Subtask], limit: int, verification: bool = False) -> list[Source]:
        new = self.collector.collect(
            tasks,
            self.profile.queries_per_subtask,
            self.profile.results_per_query,
            limit=limit,
            verification=verification,
        )
        self.result.sources = self.registry.all()
        self.result.queries = list(self.collector.queries)
        self._save()
        return new

    @staticmethod
    def _readable(sources: list[Source]) -> bool:
        return any(s.content for s in sources)

    def _run_research_agents(
        self, keys: list[str], tasks: list[Subtask], sources: list[Source], required: bool = False
    ) -> None:
        self.state.stage(Stage.RESEARCHING)
        assignments = "\n".join(f"- [{t.agent}] {t.question}" for t in tasks)
        task = f"Question: {self.request.question}\n\nSubtasks:\n{assignments}\n\n" + self._pack(sources)
        outputs = self.manager.run_concurrent([RESEARCH_AGENTS[k] for k in keys], task)
        if required and not any(outputs.values()):
            raise ResearchFailed("Every research agent failed. " + " ".join(self.state.progress.warnings[-3:]))
        if findings := outputs.get("primary"):
            self._take_primary(findings)
        if findings := outputs.get("academic"):
            self._take_academic(findings)
        if findings := outputs.get("data"):
            self._take_data(findings)
        self.state.claims(self.result.claims, len(self.checked))
        self._save()

    def _pack(self, sources: list[Source], passages: Sequence[tuple[str, str]] = ()) -> str:
        question = f"{self.request.topic} {self.request.question}"
        return "Sources:\n" + evidence_pack(sources, question, self.settings.source_excerpt_chars, passages)

    def _merge(self, drafts, agent: str) -> None:
        _, rejected, left_out = researcher.merge_claims(
            self.result.claims, drafts, agent, self.registry, self.settings.max_claims
        )
        if rejected:
            self.state.warn(
                f"{rejected} quote(s) from the {agent.replace('-', ' ')} were not in the cited source "
                "and were discarded."
            )
        if left_out:
            self.state.warn(
                f"More claims were found than MAX_CLAIMS ({self.settings.max_claims}) allows; some were left out."
            )

    def _take_primary(self, findings: PrimaryFindings) -> None:
        self._merge(findings.claims, researcher.SPEC.name)
        self.result.open_questions += findings.unanswered
        for source_id in findings.outdated_sources:
            source = self.registry.get(source_id)
            note = "Flagged as outdated by the research agent"
            if source and note not in source.credibility_notes:
                source.credibility_notes.append(note)

    def _take_academic(self, findings: AcademicFindings) -> None:
        self._merge(findings.claims, academic_researcher.SPEC.name)
        papers = {p.source_id: p for p in self.result.academic.papers}
        papers |= {p.source_id: p for p in academic_researcher.check_papers(findings.papers, self.registry)}
        self.result.academic = AcademicFindings(
            papers=list(papers.values()),
            disagreements=[*self.result.academic.disagreements, *findings.disagreements],
        )

    def _take_data(self, findings: DataFindings) -> None:
        points, ids, rejected = data_analyst.check_data_points(
            findings.data_points, self.result.data_points, self.registry
        )
        self.result.data_points += points
        self.result.calculations += data_analyst.calculate(findings.calculations, self.result.data_points, ids)
        self.result.trends += findings.trends
        if rejected:
            self.state.warn(f"{rejected} number(s) could not be found in their source and were discarded.")

    # --- 3. Verification ---------------------------------------------------------------------

    def _verify(self) -> None:
        if self._done("verify"):
            return
        self.state.stage(Stage.VERIFYING)
        rank = {"high": 0, "medium": 1, "low": 2}
        claims = sorted(self.result.claims, key=lambda c: rank[c.importance])
        if claims:
            # Search for the claims themselves, so checking does not rest on the original sources.
            queries = [
                Subtask(agent="data", question=c.text, search_queries=[self._check_query(c)])
                for c in self._one_per_source(claims)[: self.profile.verification_queries]
            ]
            self._collect(queries, self._limit(0.85), verification=True)
            self._read_late_sources()
            self._compare_sources()
        self._check_claims(self.result.claims, with_critic=True)
        self._finish("verify")

    def _read_late_sources(self) -> None:
        """What was found while looking for confirmation may answer the question better than the rest."""
        late = [s for s in self.registry.all() if s.for_verification and s.content]
        if not late or self._done("late"):
            return
        self._run_research_agents(["primary"], [Subtask(agent="primary", question=self.request.question)], late)
        self._finish("late")
        self.state.stage(Stage.VERIFYING)

    def _compare_sources(self) -> None:
        """Look for what several sources agree on, in two short steps that small models can manage.

        Agents that read one source at a time state what it says in its own terms, so two sources
        that agree end up as two claims with one source each. First ask for statements that fit
        several passages. Then pair every claim with the likeliest passages of other sources and
        ask of each pair whether the passage shows the claim.
        """
        if self._done("compared"):
            return
        claims = self.result.claims
        found = passages_for_claims(claims, self.registry.all(), 2 * self.settings.source_excerpt_chars)
        passages = fact_checker.numbered_passages(claims, found)
        shared: list[Claim] = []
        listed: list[fact_checker.Pair] = []
        try:
            if len({source for source, _ in passages}) > 1:
                blocks = [(f"P{n} from [{source}]", text) for n, (source, text) in enumerate(passages, 1)]
                task = f"Question: {self.request.question}\n\nNumbered passages:\n{wrap_untrusted(blocks)}"
                output = self.manager.run_one(fact_checker.COMPARER, task)
                category = Counter(c.category for c in claims).most_common(1)[0][0]
                shared = fact_checker.shared_claims(output, passages, category, self.registry)
                shared, listed = fact_checker.split_unjudged(shared, claims)
            if pairs := fact_checker.pairs_to_judge([*shared, *claims], self.registry, listed):
                answers = self.manager.run_one(fact_checker.PAIR_JUDGE, fact_checker.pairs_task(pairs))
                fact_checker.apply_pairs(answers, pairs, self.registry)
        except AgentReplyError as error:
            self.state.warn(f"The sources were not fully compared with each other: {error}")
        # A new statement is only worth adding if sources do share it.
        shared = [
            c
            for c in shared
            if len(self.registry.independent_origins(fact_checker.confirming_evidence(c, self.registry)[0])) > 1
        ]
        # Beyond the usual limit, because these are the claims most worth checking.
        limit = max(len(claims), self.settings.max_claims) + len(shared)
        drafts = [ClaimDraft(**c.model_dump(include={"text", "category", "importance", "evidence"})) for c in shared]
        researcher.merge_claims(claims, drafts, fact_checker.COMPARER.name, self.registry, limit)
        self.state.claims(claims, len(self.checked))
        self._finish("compared")

    def _check_query(self, claim: Claim) -> str:
        """The topic, then the claim's own words: a whole sentence finds nothing in most databases."""
        topic = search_terms(self.request.topic)[:4]
        asked = search_terms(self.request.question)
        own = search_terms(claim.text)
        # Words shared with the question come first, because the search may drop the last ones.
        rest = [w for w in own if w in asked] + [w for w in own if w not in asked]
        return " ".join([*topic, *(w for w in rest if w not in topic)][:7])

    @staticmethod
    def _one_per_source(claims: list[Claim]) -> list[Claim]:
        """The same claims, starting with one from each source, so one paper cannot use up the checks."""
        first, rest, seen = [], [], set()
        for claim in claims:
            origin = claim.evidence[0].source_id if claim.evidence else claim.id
            (rest if origin in seen else first).append(claim)
            seen.add(origin)
        return first + rest

    def _check_claims(self, claims: list[Claim], with_critic: bool) -> None:
        specs = [fact_checker.SPEC] if claims else []
        if with_critic:
            specs.append(critical_analyst.SPEC)
        if not specs:
            return
        sources = self.registry.all()
        passages = passages_for_claims(claims, sources, 2 * self.settings.source_excerpt_chars)
        task = f"Question: {self.request.question}\n\n{fact_checker.claims_task(claims)}\n\n" + self._pack(
            sources, passages
        )
        outputs = self.manager.run_concurrent(specs, task)
        fact_checker.adjudicate_all(claims, outputs.get(fact_checker.SPEC.key), self.registry)
        if outputs.get(fact_checker.SPEC.key):
            self.checked |= {c.id for c in claims}
        critique = outputs.get(critical_analyst.SPEC.key)
        if critique:
            self.result.critique = critique
        reported = critical_analyst.check_conflicts(
            (critique or self.result.critique or CriticalAnalysis()).conflicts,
            self.registry,
            report_writer.known_numbers(self.result),
        )
        self._clean_explanations(claims)
        self.result.conflicts = [
            *data_analyst.numeric_conflicts(self.result.data_points),
            *critical_analyst.claim_conflicts(self.result.claims),
            *reported,
        ]
        self.state.claims(self.result.claims, len(self.checked))
        self._save()

    def _clean_explanations(self, claims: list[Claim]) -> None:
        """Explanations are printed in the report, so they get the same checks as its text."""
        ids = {s.id for s in self.result.sources if s.content}
        known = report_writer.known_numbers(self.result)
        for claim in claims:
            known_here = known + values_in(claim.text)
            claim.explanation, _ = remove_unknown_citations(claim.explanation, ids)
            if numbers := report_writer.unknown_numbers(claim.explanation, known_here):
                note = f"The explanation mentions numbers that are in no source: {', '.join(numbers)}"
                claim.flags = list(dict.fromkeys([*claim.flags, note]))

    # --- 4. Writing, review and revision -----------------------------------------------------

    def _write_and_review(self) -> None:
        previous: ReportDraft | None = None
        issues: list[ReviewIssue] = []
        if self.result.versions:  # Resuming after at least one version.
            last = self.result.versions[-1]
            if last.approved:
                return
            previous, issues = last.draft, self._open_issues(last)
        for attempt in range(len(self.result.versions), self.settings.max_revision_loops + 1):
            if attempt:
                self.state.update(revision=attempt)
                self.state.stage(Stage.REVISING)
                before = self._evidence()
                self._fix_evidence(issues, self.settings.max_revision_loops - attempt + 1)
                if self._evidence() == before and self._rewriting_is_pointless(self.result.versions[-1]):
                    self.state.update(revision=attempt - 1)
                    self.state.warn(
                        f"The report did not reach the quality threshold of {self.settings.quality_threshold}. No "
                        "other version was written, because none of its claims could be verified and nothing new was found."
                    )
                    return
                METRICS.add("revisions_total")
            self.state.stage(Stage.WRITING_AND_REVIEW)
            try:
                version, review = self._write_version(attempt + 1, previous, issues)
            except AgentReplyError as error:
                if not self.result.versions:
                    raise ResearchFailed(f"The report could not be written. {error}") from error
                self.state.warn(f"Revision {attempt} failed, so the earlier version was kept: {error}")
                return
            if version.approved or review is None:
                return
            previous, issues = version.draft, self._open_issues(version)
        self.state.warn(
            f"The report did not reach the quality threshold of {self.settings.quality_threshold} within "
            f"{self.settings.max_revision_loops} revision(s). Read it with care."
        )

    def _rewriting_is_pointless(self, last: ReportVersion) -> bool:
        """Without a verified claim no wording can reach the threshold. Faults in the text are still mended."""
        if last.review is None or any(c.status == VerificationStatus.VERIFIED for c in self.result.claims):
            return False
        faulty = not last.audit.clean or any(i.severity != "minor" for i in last.review.issues)
        return last.audit.score_cap < self.settings.quality_threshold and not faulty

    def _evidence(self) -> tuple:
        """What a new version of the report could be based on."""
        return [c.model_dump() for c in self.result.claims], len(self.registry), len(self.result.data_points)

    @staticmethod
    def _open_issues(version: ReportVersion) -> list[ReviewIssue]:
        return [*quality_reviewer.audit_issues(version.audit), *(version.review.issues if version.review else [])]

    def _write_version(
        self, number: int, previous: ReportDraft | None, issues: list[ReviewIssue]
    ) -> tuple[ReportVersion, QualityReview | None]:
        brief = report_writer.writing_task(self.result, previous, issues)
        audit = CitationAuditStep(self.manager, self.result, brief)
        review: QualityReview | None = None
        try:
            replies = self.manager.run_sequence(
                "write-audit-review",
                [report_writer.SPEC, audit, quality_reviewer.SPEC],
                brief,
            )
            review = self.manager.read(
                quality_reviewer.SPEC,
                replies[quality_reviewer.SPEC.name],
                f"{report_writer.research_record(self.result)}\n\n{replies[audit.agent_name]}",
            )
        except (AgentReplyError, RunStopped) as error:
            if audit.draft is None:
                raise
            # The draft exists but was not reviewed. Keep it, and never imply that it passed.
            self.state.warn(f"The final quality review did not finish, so this version has no score: {error}")

        score = quality_reviewer.final_score(review, audit.audit) if review else None
        version = ReportVersion(
            version=number,
            draft=audit.draft,
            audit=audit.audit,
            review=review,
            quality_score=score,
            approved=bool(review and quality_reviewer.is_approved(score, review, self.settings.quality_threshold)),
        )
        version.markdown = render_markdown(
            self.result, version, self.settings.quality_threshold, self.state.progress.warnings
        )
        self.result.versions.append(version)
        self._save()
        return version, review

    def _fix_evidence(self, issues: list[ReviewIssue], revisions_left: int) -> None:
        """Send evidence problems back to the agents responsible before rewriting."""
        used = len(self.registry)
        limit = used + math.ceil((self.max_sources - used) / revisions_left)
        tasks = [
            Subtask(agent=i.responsible, question=i.description, search_queries=i.search_queries)
            for i in issues
            if i.responsible in RESEARCH_AGENTS and i.search_queries
        ]
        before = {c.id for c in self.result.claims}
        if tasks and limit == used:
            self.state.warn("The reviewer asked for more evidence, but the source limit was already reached.")
        elif tasks:
            sources = self._collect(tasks, limit)
            if self._readable(sources):
                self._run_research_agents(list(dict.fromkeys(t.agent for t in tasks)), tasks, sources)
        if any(i.responsible == "fact_checker" for i in issues):
            recheck = self.result.claims
        else:
            recheck = [c for c in self.result.claims if c.id not in before]
        if recheck:
            self.state.stage(Stage.VERIFYING)
            self._check_claims(recheck, with_critic=False)

    def _save(self) -> None:
        self.on_save(self.result)
