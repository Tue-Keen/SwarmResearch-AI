"""How long each step and agent took, as recorded with the run's progress."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
from swarms.utils import litellm_wrapper

from models.research import AgentUse, RunStatus, Stage
from orchestration.state_manager import StateManager


def test_a_run_records_the_time_of_every_step_and_agent(make_service, request_, model):
    model.delay = 0.1
    service = make_service()
    started = time.monotonic()
    run_id = service.run_now(request_)
    took = time.monotonic() - started
    progress = service.repository.summary(run_id).progress
    assert set(progress.stage_seconds) == set(Stage) - {Stage.QUEUED, Stage.REVISING, Stage.DONE}
    # The last step has two calls, one after the other. Sleeping may end slightly early.
    assert progress.stage_seconds[Stage.WRITING_AND_REVIEW] > 0.18
    assert sum(progress.stage_seconds.values()) <= took + 0.01

    names = [name.replace(" ", "-") for name, _ in model.calls]
    assert {name: use.calls for name, use in progress.agent_use.items()} == {n: names.count(n) for n in names}
    for use in progress.agent_use.values():
        assert 0.09 * use.calls < use.seconds < took
        assert (use.input_tokens, use.output_tokens) == (1000 * use.calls, 200 * use.calls)


def test_a_failed_run_keeps_its_times(make_service, request_, model):
    model.replies["Research Report Writer"] = lambda p, n: RuntimeError("Connection error.")
    service = make_service()
    run = service.repository.summary(service.run_now(request_))
    assert run.status == RunStatus.FAILED and Stage.WRITING_AND_REVIEW in run.progress.stage_seconds
    writer = run.progress.agent_use["Research-Report-Writer"]
    assert writer.calls and writer.input_tokens is None


@pytest.mark.parametrize("usage", [None, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}])
def test_tokens_the_server_does_not_report_stay_unknown(make_service, request_, model, monkeypatch, usage):
    def silent(**params):
        reply = model.completion(**params)
        reply.usage = usage
        return reply

    monkeypatch.setattr(litellm_wrapper, "completion", silent)
    service = make_service()
    progress = service.repository.summary(service.run_now(request_)).progress
    assert progress.status == RunStatus.COMPLETED and len(progress.agent_use) == 8
    assert all(u.calls and u.input_tokens is None and u.output_tokens is None for u in progress.agent_use.values())


def test_what_comes_back_is_added_up(monkeypatch):
    clock = SimpleNamespace(monotonic=lambda: clock.now)
    monkeypatch.setattr("orchestration.state_manager.time", clock)
    state = StateManager()
    assert state.stage_seconds() == {}
    for stage, clock.now in ((Stage.GATHERING, 10.0), (Stage.RESEARCHING, 15.0), (Stage.GATHERING, 35.0)):
        state.stage(stage)
    clock.now = 38.0
    assert state.stage_seconds() == {Stage.GATHERING: 8, Stage.RESEARCHING: 20}

    state.agent_used("A", calls=1, seconds=2.0, input_tokens=70)
    state.agent_used("A", calls=1, seconds=1.5, input_tokens=0)
    assert state.progress.agent_use == {"A": AgentUse(calls=2, seconds=3.5, input_tokens=70)}
