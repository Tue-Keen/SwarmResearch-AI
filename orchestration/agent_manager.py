"""Builds Swarms agents and runs them through Swarms workflows.

This is the only module that imports Swarms. Verified against swarms 18.0.1.
"""

from __future__ import annotations

import logging
import os
import time
import warnings
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

from pydantic import BaseModel

# Read when Swarms is imported. Telemetry stays off unless the user has turned it on.
os.environ.setdefault("SWARMS_TELEMETRY_ON", "false")
os.environ.setdefault("WORKSPACE_DIR", "agent_workspace")
# Swarms logs provider errors with full tracebacks, which can hold request data. This project
# logs the same failures itself, with secrets redacted.
os.environ.setdefault("SWARMS_GLOBAL_LOGGER_ON", "false")
# Use the price table bundled with LiteLLM instead of downloading one at import.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "true")

from swarms import Agent, ConcurrentWorkflow, SequentialWorkflow
from swarms.utils.litellm_wrapper import LiteLLM

from agents.base import SHARED_PROMPT, AgentReplyError, AgentSpec, parse_reply, reply_schema
from config.logging import redact
from config.metrics import METRICS
from config.settings import Settings
from orchestration.model_errors import advice
from orchestration.state_manager import RunGuard, RunStopped, StateManager

# LiteLLM's response classes trip a harmless Pydantic warning on every call.
warnings.filterwarnings("ignore", message="Pydantic serializer warnings", category=UserWarning)

log = logging.getLogger("tueswarm.agents")
T = TypeVar("T", bound=BaseModel)
OnOutput = Callable[[str, str], None]


class GuardedLLM(LiteLLM):
    """Swarms' own model client, with the run's limits checked before every call.

    ``own_part`` is text for this agent alone, sent after its task instead of in the system message.
    """

    def __init__(self, guard: RunGuard, name: str, own_part: str = "", **options: Any):
        super().__init__(agent_name=name, **options)
        self._guard = guard
        self._name = name
        self._own_part = own_part

    def _prepare_messages(self, *args: Any, **kwargs: Any) -> list[dict]:
        messages = super()._prepare_messages(*args, **kwargs)
        if self._own_part:
            # Not simply the last message: in a second loop that is the agent's own reply.
            last = max(i for i, m in enumerate(messages) if m["role"] == "user")
            messages[last] = messages[last] | {"content": f"{messages[last]['content']}\n\n{self._own_part}"}
        return messages

    def run(self, *args: Any, **kwargs: Any) -> Any:
        self._guard.before_call(self._name)
        ok, started = False, time.monotonic()
        try:
            reply = super().run(*args, **kwargs)
            ok = True
            return reply
        finally:
            self._guard.after_call(self._name, ok, time.monotonic() - started)
            METRICS.add("model_calls_total", agent=self._name, result="ok" if ok else "failed")
            METRICS.time("model_call_seconds", time.monotonic() - started)

    async def arun(self, *args: Any, **kwargs: Any) -> Any:
        self._guard.before_call(self._name)
        ok, started = False, time.monotonic()
        try:
            reply = await super().arun(*args, **kwargs)
            ok = True
            return reply
        finally:
            self._guard.after_call(self._name, ok, time.monotonic() - started)
            METRICS.add("model_calls_total", agent=self._name, result="ok" if ok else "failed")
            METRICS.time("model_call_seconds", time.monotonic() - started)

    def _accumulate_usage(self, call_usage: dict | None) -> None:
        super()._accumulate_usage(call_usage)
        if call_usage:
            self._guard.add_usage(self._name, call_usage)


class ResearchAgent(Agent):
    """A Swarms agent that always runs on a thread of its own.

    ConcurrentWorkflow runs plain agents on a temporary asyncio loop, and closing that loop can
    hang forever on Python 3.11: LiteLLM's logging worker may miss its cancellation. An agent
    with its own ``run`` makes ConcurrentWorkflow use one thread per agent instead.
    """

    def run(self, *args: Any, **kwargs: Any) -> Any:
        return super().run(*args, **kwargs)


LLMFactory = Callable[[Settings, RunGuard, AgentSpec], Any]


def build_llm(settings: Settings, guard: RunGuard, spec: AgentSpec) -> GuardedLLM:
    options: dict[str, Any] = {}
    if settings.llm_response_format == "json_object":
        options["response_format"] = {"type": "json_object"}
    elif settings.llm_response_format == "json_schema":
        options["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": spec.output.__name__,
                "schema": reply_schema(spec.output),
                "strict": False,
            },
        }
    if settings.llm_reasoning_effort:
        # LiteLLM silently drops this for models it does not know, unless it is in the raw body.
        options["extra_body"] = {"reasoning_effort": settings.llm_reasoning_effort}
    if settings.openai_base_url:
        options["base_url"] = settings.openai_base_url
    return GuardedLLM(
        guard,
        spec.name,
        own_part=spec.own_part if spec.shares_material else "",
        model_name=settings.litellm_model,
        system_prompt=SHARED_PROMPT if spec.shares_material else spec.system_prompt,
        # Local servers usually ignore the key, but the client insists on having one.
        api_key=settings.openai_api_key.get_secret_value() or "not-needed",
        max_tokens=settings.llm_max_output_tokens,
        temperature=settings.llm_temperature,
        retries=settings.llm_retry_attempts,
        timeout=settings.llm_timeout_seconds,
        # Swarms turns certificate checks off by default; keep them on.
        ssl_verify=True,
        **options,
    )


class AgentManager:
    """Creates a fresh agent for every step, so nothing leaks between steps or runs."""

    def __init__(
        self,
        settings: Settings,
        guard: RunGuard,
        state: StateManager,
        llm_factory: LLMFactory = build_llm,
        on_output: OnOutput = lambda agent, output: None,
    ):
        self.settings = settings
        self.guard = guard
        self.state = state
        self.llm_factory = llm_factory
        self.on_output = on_output

    def create(self, spec: AgentSpec) -> Agent:
        return ResearchAgent(
            agent_name=spec.name,
            agent_description=spec.description,
            # For Swarms' own records. What the model gets, and in which order, is up to the client.
            system_prompt=spec.system_prompt,
            llm=self.llm_factory(self.settings, self.guard, spec),
            model_name=self.settings.litellm_model or "openai/unset",
            max_loops=self.settings.max_agent_loops,
            max_tokens=self.settings.llm_max_output_tokens,
            context_length=self.settings.llm_context_tokens,
            output_type="final",
            reasoning_prompt_on=False,
            persistent_memory=False,
            autosave=False,
            print_on=False,
            verbose=False,
        )

    def run_one(self, spec: AgentSpec, task: str) -> Any:
        """Run a single agent and return its validated output."""
        self.guard.check()
        try:
            raw = self.create(spec).run(task)
        except Exception as error:
            raise self._failure(spec, error) from error
        return self.read(spec, raw, task)

    def run_concurrent(self, specs: Sequence[AgentSpec], task: str) -> dict[str, Any]:
        """Run agents in parallel on one task with Swarms' ConcurrentWorkflow.

        One agent failing does not lose the others' work: its entry is None and a warning is
        recorded.
        """
        self.guard.check()
        workflow = ConcurrentWorkflow(
            name="parallel-" + "-".join(s.key for s in specs),
            agents=[self.create(spec) for spec in specs],
            output_type="dict-all-except-first",
            on_error="store",
        )
        # A failed agent is reported under the role "<name> (failed)", its error as content.
        replies = {m["role"]: m["content"] for m in workflow.run(task)}
        self.guard.check()
        outputs: dict[str, Any] = {}
        for spec in specs:
            outputs[spec.key] = None
            try:
                if spec.name not in replies:
                    detail = str(replies.get(f"{spec.name} (failed)", "no reply"))
                    raise AgentReplyError(self._explain(detail))
                outputs[spec.key] = self.read(spec, replies[spec.name], task)
            except RunStopped:
                raise
            except AgentReplyError as error:
                self.state.warn(f"{spec.name.replace('-', ' ')} failed: {error}")
        return outputs

    def run_sequence(self, name: str, steps: Sequence[Any], task: str) -> dict[str, str]:
        """Run steps in order with Swarms' SequentialWorkflow; each sees all earlier output.

        A step is an AgentSpec, or any object with ``agent_name`` and ``run``.
        """
        self.guard.check()
        workflow = SequentialWorkflow(
            name=name,
            agents=[self.create(s) if isinstance(s, AgentSpec) else s for s in steps],
            output_type="dict-all-except-first",
        )
        try:
            messages = workflow.run(task)
        except Exception as error:
            raise self._failure("writing step", error) from error
        return {m["role"]: m["content"] for m in messages}

    def read(self, spec: AgentSpec, raw: Any, task: str) -> Any:
        """Validate a reply. If it is malformed, give the agent one chance to correct it.

        The task is repeated, because a reply that was cut off cannot be completed without it.
        """
        try:
            output = parse_reply(raw, spec.output)
        except AgentReplyError as first:
            log.info("%s reply was invalid (%s); asking for a correction", spec.name, first)
            self.guard.check()
            retry = (
                f"{task}\n\nYour previous reply could not be used: {first}. Send the same content again as one "
                f"valid JSON object that matches the schema, and nothing else.\n\nPrevious reply:\n{raw}"
            )
            try:
                output = parse_reply(self.create(spec).run(retry), spec.output)
            except AgentReplyError as second:
                name = spec.name.replace("-", " ")
                raise AgentReplyError(
                    f"The {name} did not answer in the required format, even when asked again. A larger model, "
                    f"or another LLM_RESPONSE_FORMAT, usually fixes this. Details: {second}"
                ) from second
            except Exception as error:
                raise self._failure(spec, error) from error
        self.on_output(spec.name, output.model_dump_json())
        return output

    def _failure(self, who: AgentSpec | str, error: Exception) -> Exception:
        """The run's own stop reason if there is one, else a readable, redacted error."""
        if self.guard.stopped:
            return self.guard.stopped
        if isinstance(error, (RunStopped, AgentReplyError)):
            return error
        name = who if isinstance(who, str) else who.name.replace("-", " ")
        return AgentReplyError(f"The {name} could not finish. {self._explain(str(error))}")

    def _explain(self, detail: str) -> str:
        hint = advice(detail, self.settings)
        cleaned = redact(detail, self.settings.secret_values())[:300]
        return f"{hint} Details: {cleaned}" if hint else cleaned
