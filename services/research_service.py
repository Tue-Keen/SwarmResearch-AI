"""Starts, tracks and compares research runs. Used by both the API and the dashboard."""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from functools import lru_cache

from pydantic import BaseModel

from agents.base import AgentReplyError, AgentSpec
from agents.researcher import same_claim
from config.logging import configure_logging, redact
from config.metrics import METRICS
from config.settings import Settings, get_settings
from database.connection import connect
from database.repository import Repository, RunSummary
from models.claim import VerificationStatus
from models.report import ReportVersion, ResearchResult
from models.research import ResearchRequest, RunProgress, RunStatus, Stage
from orchestration.agent_manager import AgentManager, LLMFactory, build_llm
from orchestration.research_workflow import CollectorFactory, ResearchFailed, ResearchWorkflow
from orchestration.state_manager import RunCancelled, RunGuard, RunStopped, StateManager
from reports.pdf import markdown_to_pdf
from tools.academic_search import AcademicSearch
from tools.citation_manager import SourceRegistry, canonical_url
from tools.collector import Collector
from tools.http_client import HttpClient
from tools.web_search import build_search_provider
from tools.webpage_extractor import WebpageExtractor

log = logging.getLogger("tueswarm.service")
HEARTBEAT_SECONDS = 15


class NotConfigured(RuntimeError):
    """Settings are missing. The message lists them."""


class NotResumable(RuntimeError):
    """The run is active or already completed."""


class QueueFull(RuntimeError):
    """MAX_QUEUED_RUNS runs are already waiting."""


class ReportNotReady(LookupError):
    """The run has no such report version."""


class ModelCheckReply(BaseModel):
    """What the model is asked to return, to prove that structured answers work."""

    capital: str
    population_is_known: bool


class ModelCheck(BaseModel):
    ok: bool
    message: str
    seconds: float


MODEL_CHECK = AgentSpec(
    key="check",
    name="Connection-Check",
    description="You answer one test question.",
    instructions="Give the capital of France, and true for population_is_known.",
    output=ModelCheckReply,
)


class ClaimChange(BaseModel):
    text: str
    left_status: VerificationStatus
    right_status: VerificationStatus


class Comparison(BaseModel):
    left: RunSummary
    right: RunSummary
    shared_sources: list[str]
    left_only_sources: list[str]
    right_only_sources: list[str]
    shared_claims: list[ClaimChange]
    left_only_claims: list[str]
    right_only_claims: list[str]


def default_collector_factory(settings: Settings, http: HttpClient) -> CollectorFactory:
    def build(registry: SourceRegistry, request: ResearchRequest, state: StateManager, guard: RunGuard) -> Collector:
        return Collector(
            registry=registry,
            web=build_search_provider(settings, http),
            academic=AcademicSearch.from_settings(settings, http),
            extractor=WebpageExtractor(http, settings.respect_robots_txt, settings.pdf_max_pages),
            question=f"{request.topic} {request.question}",
            preferred=request.preferred_source_types,
            on_source=state.sources,
            on_warning=state.warn,
            should_stop=guard.check,
            topic=request.topic,
        )

    return build


class ResearchService:
    def __init__(
        self,
        settings: Settings,
        repository: Repository | None = None,
        llm_factory: LLMFactory = build_llm,
        collector_factory: CollectorFactory | None = None,
    ):
        self.settings = settings
        self.repository = repository or Repository(connect(settings.database_url))
        self.llm_factory = llm_factory
        self.http = HttpClient(
            timeout=settings.http_timeout_seconds,
            retries=settings.http_retry_attempts,
            max_bytes=settings.http_max_bytes,
            pdf_max_bytes=settings.pdf_max_bytes,
            contact_email=settings.contact_email,
        )
        self.collector_factory = collector_factory or default_collector_factory(settings, self.http)
        self._pool = ThreadPoolExecutor(settings.max_concurrent_runs, thread_name_prefix="research")
        self._queued: set[str] = set()
        self._jobs: dict[str, Future] = {}
        self._lock = threading.Lock()
        self._checking = threading.Lock()
        self._closing = threading.Event()
        self._closed = threading.Event()
        threading.Thread(target=self._keep_alive, daemon=True, name="heartbeat").start()

    def start(self, request: ResearchRequest) -> str:
        """Queue a run and return its id straight away."""
        run_id = self._create(request)
        self._submit(run_id, request)
        return run_id

    def _submit(self, run_id: str, request: ResearchRequest, saved: ResearchResult | None = None) -> None:
        job = self._pool.submit(self._execute, run_id, request, saved)
        with self._lock:
            if run_id in self._queued:
                self._jobs[run_id] = job

    def resume(self, run_id: str) -> None:
        """Continue a failed or cancelled run after its last finished step."""
        if problems := self.settings.problems():
            raise NotConfigured(" ".join(problems))
        self._check_queue()
        saved = self.repository.load_result(run_id)
        with self._lock:
            active = run_id in self._queued
        if active or not self.repository.reopen(run_id):
            raise NotResumable("Only a failed or cancelled run can be resumed.")
        with self._lock:
            self._queued.add(run_id)
        self._submit(run_id, saved.request, saved)

    def run_now(self, request: ResearchRequest) -> str:
        """Run in this thread. For scripts and tests."""
        run_id = self._create(request)
        self._execute(run_id, request)
        return run_id

    def check_model(self) -> ModelCheck:
        """Ask the configured model one tiny question, through the same path research uses."""
        if problems := self.settings.problems():
            return ModelCheck(ok=False, message=" ".join(problems), seconds=0)
        if not self._checking.acquire(blocking=False):
            return ModelCheck(ok=False, message="A test of the model is already running. Wait for it.", seconds=0)
        try:
            return self._check_model()
        finally:
            self._checking.release()

    def _check_model(self) -> ModelCheck:
        state = StateManager()
        guard = RunGuard(self.settings, state)
        manager = AgentManager(self.settings, guard, state, llm_factory=self.llm_factory)
        started = time.monotonic()
        try:
            manager.run_one(MODEL_CHECK, "What is the capital of France?")
        except (AgentReplyError, RunStopped) as error:
            return ModelCheck(ok=False, message=str(error), seconds=round(time.monotonic() - started, 1))
        seconds = round(time.monotonic() - started, 1)
        speed = (
            f", about {guard.output_tokens / seconds:.0f} tokens a second"
            if guard.output_tokens and seconds >= 0.5
            else ""
        )
        note = " It needed a second try to answer in the right format." if guard.calls > 1 else ""
        return ModelCheck(
            ok=True,
            message=f"{self.settings.openai_model} answered in the right format in {seconds:g} s{speed}.{note}",
            seconds=seconds,
        )

    def _check_queue(self) -> None:
        waiting = self.repository.count(RunStatus.QUEUED)
        if self.settings.max_queued_runs and waiting >= self.settings.max_queued_runs:
            raise QueueFull(f"{waiting} runs are already waiting. Try again when some have finished.")

    def _create(self, request: ResearchRequest) -> str:
        if problems := self.settings.problems():
            raise NotConfigured(" ".join(problems))
        self._check_queue()
        run_id = self.repository.create(request)
        with self._lock:
            self._queued.add(run_id)
        return run_id

    def _execute(self, run_id: str, request: ResearchRequest, saved: ResearchResult | None = None) -> None:
        repo = self.repository
        state = StateManager(lambda progress: repo.save_progress(run_id, progress), run_id)
        started = time.monotonic()
        workflow = None
        outcome = {"status": RunStatus.COMPLETED, "stage": Stage.DONE}
        try:
            guard = RunGuard(
                self.settings, state, cancelled=lambda: self._closing.is_set() or repo.cancel_requested(run_id)
            )
            guard.check()
            manager = AgentManager(
                self.settings,
                guard,
                state,
                llm_factory=self.llm_factory,
                on_output=lambda agent, output: repo.save_agent_output(run_id, agent, state.progress.stage, output),
            )
            workflow = ResearchWorkflow(
                self.settings,
                manager,
                state,
                guard,
                self.collector_factory,
                on_save=lambda result: repo.save_result(run_id, result),
            )
            workflow.run(request, saved)
        except RunCancelled as error:
            outcome = {"status": RunStatus.CANCELLED, "error": str(error)}
        except (ResearchFailed, RunStopped) as error:
            outcome = {"status": RunStatus.FAILED, "error": str(error)}
        except AgentReplyError as error:
            outcome = {"status": RunStatus.FAILED, "error": str(error)}
        except Exception as error:
            log.exception("Run %s failed", run_id)
            message = redact(str(error), self.settings.secret_values())[:500]
            outcome = {"status": RunStatus.FAILED, "error": f"{type(error).__name__}: {message}"}
        finally:
            self._forget(run_id)
        state.progress = state.progress.model_copy(update=outcome | {"stage_seconds": state.stage_seconds()})
        final = workflow.result.final if workflow and workflow.result else None
        repo.finish(run_id, state.progress, final)
        self._record(run_id, state.progress, time.monotonic() - started)

    @staticmethod
    def _record(run_id: str, progress: RunProgress, seconds: float) -> None:
        METRICS.add("runs_total", outcome=progress.status)
        METRICS.time("run_seconds", seconds, outcome=progress.status)
        fields = {
            "run_id": run_id,
            "outcome": progress.status.value,
            "seconds": round(seconds, 1),
            "model_calls": progress.llm_calls,
            "tokens": progress.tokens_used,
            "sources": progress.sources_found,
            "claims_verified": progress.claims_verified,
            "revisions": progress.revision,
            "warnings": len(progress.warnings),
        }
        details = ", ".join(f"{k}={v}" for k, v in fields.items() if k != "run_id")
        log.info("Run %s ended: %s", run_id[:8], details, extra=fields)

    def _keep_alive(self) -> None:
        """Heartbeats for this process's runs; also notices runs another process abandoned."""
        while not self._closed.wait(HEARTBEAT_SECONDS):
            with self._lock:
                active = list(self._queued)
            try:
                for run_id in active:
                    self.repository.heartbeat(run_id)
                self.repository.fail_abandoned()
            except Exception:
                log.exception("Heartbeat failed")

    def _forget(self, run_id: str) -> None:
        with self._lock:
            self._queued.discard(run_id)
            self._jobs.pop(run_id, None)

    def cancel(self, run_id: str) -> bool:
        """Stop a run: at once if it is still waiting, otherwise after the current model call."""
        if not self.repository.request_cancel(run_id):
            return False
        with self._lock:
            job = self._jobs.get(run_id)
        if job and job.cancel():
            self._forget(run_id)
            saved = self.repository.load_result(run_id)
            progress = RunProgress(status=RunStatus.CANCELLED, error="The run was cancelled before it started.")
            self.repository.finish(run_id, progress, saved.final)
        return True

    def close(self) -> None:
        """Stop runs at their next step and record them as cancelled. Queued runs stop at once."""
        self._closing.set()
        self._pool.shutdown(wait=True)
        self._closed.set()
        self.http.close()

    def report(self, run_id: str, version: int | None = None) -> ReportVersion:
        result = self.repository.load_result(run_id)
        matches = [v for v in result.versions if v.version == version]
        chosen = result.final if version is None else next(iter(matches), None)
        if chosen is None:
            raise ReportNotReady("This run has no such report version.")
        return chosen

    def export(self, run_id: str, kind: str, version: int | None = None) -> tuple[bytes, str]:
        """Returns (content, media type) for md, pdf or json."""
        if kind == "json":
            data = self.repository.load_result(run_id).model_dump_json(indent=2)
            return data.encode(), "application/json"
        report = self.report(run_id, version)
        if kind == "pdf":
            return _pdf(report.markdown, report.draft.title), "application/pdf"
        return report.markdown.encode(), "text/markdown; charset=utf-8"

    def compare(self, left_id: str, right_id: str) -> Comparison:
        left, right = (self.repository.load_result(i) for i in (left_id, right_id))
        left_urls = {canonical_url(s.url): s.url for s in left.sources}
        right_urls = {canonical_url(s.url): s.url for s in right.sources}
        shared, left_only = [], []
        unmatched = list(right.claims)
        for claim in left.claims:
            match = next((c for c in unmatched if same_claim(claim.text, c.text)), None)
            if match is None:
                left_only.append(claim.text)
                continue
            unmatched.remove(match)
            shared.append(ClaimChange(text=claim.text, left_status=claim.status, right_status=match.status))
        return Comparison(
            left=self.repository.summary(left_id),
            right=self.repository.summary(right_id),
            shared_sources=[u for k, u in left_urls.items() if k in right_urls],
            left_only_sources=[u for k, u in left_urls.items() if k not in right_urls],
            right_only_sources=[u for k, u in right_urls.items() if k not in left_urls],
            shared_claims=shared,
            left_only_claims=left_only,
            right_only_claims=[c.text for c in unmatched],
        )


@lru_cache(maxsize=16)
def _pdf(markdown: str, title: str) -> bytes:
    """Kept for repeated downloads, because laying out a long report takes seconds."""
    return markdown_to_pdf(markdown, title)


@lru_cache(maxsize=1)
def get_service() -> ResearchService:
    settings = get_settings()
    configure_logging(settings)
    return ResearchService(settings)
