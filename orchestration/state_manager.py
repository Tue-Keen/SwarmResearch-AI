"""Live run state and the limits that stop a run."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime

from config.metrics import METRICS
from config.settings import Settings
from models.claim import Claim, VerificationStatus
from models.research import AgentState, AgentUse, RunProgress, RunStatus, Stage

log = logging.getLogger("tueswarm.state")


class RunStopped(RuntimeError):
    """The run must end now."""


class BudgetExceeded(RunStopped):
    """A spending or execution limit was reached."""


class RunCancelled(RunStopped):
    """The user cancelled the run."""


class StateManager:
    """Holds the progress of one run and reports each change.

    Values are only ever set by the code doing the work, so the dashboard shows what is really
    happening. There is deliberately no percentage: the amount of remaining work is unknown.
    """

    def __init__(self, on_change: Callable[[RunProgress], None] = lambda p: None, run_id: str = ""):
        self.progress = RunProgress()
        self._on_change = on_change
        # Shown with every log line, because several runs may be active.
        self._label = f"Run {run_id[:8]}: " if run_id else ""
        self._fields = {"run_id": run_id} if run_id else {}
        self._lock = threading.RLock()
        self._stage_began: float | None = None

    def update(self, **values) -> None:
        with self._lock:
            self.progress = self.progress.model_copy(update=values)
            self._on_change(self.progress)

    def stage(self, stage: Stage) -> None:
        log.info("%sstage %s", self._label, stage, extra=self._fields | {"stage": stage.value})
        now = datetime.now(UTC)
        started = self.progress.started_at or now
        seconds = self.stage_seconds()
        self._stage_began = time.monotonic()
        self.update(
            stage=stage, status=RunStatus.RUNNING, started_at=started, stage_started_at=now, stage_seconds=seconds
        )

    def stage_seconds(self) -> dict[Stage, float]:
        """Time spent in every stage, including the current one until now. A stage can come back."""
        seconds = dict(self.progress.stage_seconds)
        if self._stage_began is not None:
            stage = self.progress.stage
            seconds[stage] = round(seconds.get(stage, 0) + time.monotonic() - self._stage_began, 3)
        return seconds

    def agent(self, name: str, state: AgentState) -> None:
        with self._lock:
            self.update(agents={**self.progress.agents, name: state})

    def agent_used(self, name: str, **amounts: float) -> None:
        """Add to an agent's use. A zero adds nothing: Swarms gives it for tokens that were not reported."""
        with self._lock:
            use = self.progress.agent_use.get(name, AgentUse())
            totals = {k: round((getattr(use, k) or 0) + v, 3) for k, v in amounts.items() if v}
            self.update(agent_use={**self.progress.agent_use, name: use.model_copy(update=totals)})

    def warn(self, message: str) -> None:
        with self._lock:
            if message not in self.progress.warnings:
                log.warning("%s%s", self._label, message, extra=self._fields)
                self.update(warnings=[*self.progress.warnings, message])

    def sources(self, count: int) -> None:
        with self._lock:
            self.update(sources_found=max(count, self.progress.sources_found))

    def claims(self, claims: list[Claim], checked: int) -> None:
        verified = sum(c.status == VerificationStatus.VERIFIED for c in claims)
        self.update(claims_total=len(claims), claims_checked=checked, claims_verified=verified)


class RunGuard:
    """Checked before every model call and between steps. Counts calls, tokens and cost.

    Agents run in parallel, so calls already in flight when a limit is reached still finish: the
    token and cost limits can be passed by at most those calls. The call limit is exact.
    """

    def __init__(
        self,
        settings: Settings,
        state: StateManager,
        cancelled: Callable[[], bool] = lambda: False,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._settings = settings
        self._state = state
        self._cancelled = cancelled
        self._clock = clock
        self._started = clock()
        self._lock = threading.Lock()
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.stopped: RunStopped | None = None

    @property
    def cost_usd(self) -> float:
        s = self._settings
        return (
            self.input_tokens * s.llm_input_price_per_1m + self.output_tokens * s.llm_output_price_per_1m
        ) / 1_000_000

    def check(self) -> None:
        """Raise if the run must stop. Swarms can swallow exceptions, so the reason is kept."""
        if self.stopped is None:
            self.stopped = self._reason()
        if self.stopped is not None:
            raise self.stopped

    def _reason(self) -> RunStopped | None:
        s = self._settings
        tokens = self.input_tokens + self.output_tokens
        if self._cancelled():
            return RunCancelled("The run was cancelled.")
        if s.max_run_seconds and self._clock() - self._started > s.max_run_seconds:
            return BudgetExceeded(f"The time limit of {s.max_run_seconds} seconds was reached.")
        if s.max_tokens_per_run and tokens >= s.max_tokens_per_run:
            return BudgetExceeded(f"The limit of {s.max_tokens_per_run:,} tokens was reached.")
        if s.max_cost_usd_per_run and self.cost_usd >= s.max_cost_usd_per_run:
            return BudgetExceeded(f"The spending limit of ${s.max_cost_usd_per_run:.2f} was reached.")
        return None

    def before_call(self, agent: str) -> None:
        with self._lock:
            self.check()
            if self.calls >= self._settings.max_llm_calls_per_run:
                self.stopped = BudgetExceeded(
                    f"The limit of {self._settings.max_llm_calls_per_run} model calls was reached."
                )
                raise self.stopped
            self.calls += 1
            calls = self.calls
        self._state.update(llm_calls=calls)
        self._state.agent(agent, AgentState.RUNNING)

    def after_call(self, agent: str, ok: bool, seconds: float) -> None:
        self._state.agent_used(agent, calls=1, seconds=seconds)
        self._state.agent(agent, AgentState.DONE if ok else AgentState.FAILED)

    def add_usage(self, agent: str, usage: dict) -> None:
        with self._lock:
            self.input_tokens += usage.get("input_tokens", 0) or 0
            self.output_tokens += usage.get("output_tokens", 0) or 0
            METRICS.add("model_tokens_total", usage.get("input_tokens", 0) or 0, kind="input")
            METRICS.add("model_tokens_total", usage.get("output_tokens", 0) or 0, kind="output")
            values = {
                "tokens_used": self.input_tokens + self.output_tokens,
                "cost_usd": round(self.cost_usd, 6),
            }
        self._state.update(**values)
        self._state.agent_used(agent, **{k: usage.get(k) for k in ("input_tokens", "output_tokens")})
