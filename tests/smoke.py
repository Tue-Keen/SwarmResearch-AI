"""Steps that check a running API from outside. Shared by the process tests and the Docker test."""

from __future__ import annotations

import time
from collections.abc import Callable

import httpx

BASE = "/api/v1/research"
BODY = {"topic": "Norland cycling", "question": "How many commuters in Norland cycle to work?", "depth": "quick"}
FINISHED = ("completed", "failed", "cancelled")


def until(check: Callable[[], object], what: str, seconds: float = 90):
    """Wait for a true value. A refused connection counts as not yet."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            if value := check():
                return value
        except httpx.TransportError:
            pass
        time.sleep(0.3)
    raise AssertionError(f"Waited {seconds:.0f} s for {what}")


class Api:
    def __init__(self, url: str, token: str = ""):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self.http = httpx.Client(base_url=url, headers=headers, timeout=30, trust_env=False)

    def ready(self, seconds: float = 90) -> None:
        until(lambda: self.http.get("/health/ready").status_code == 200, "the API", seconds)

    def start(self, **changes) -> str:
        response = self.http.post(BASE, json=BODY | changes)
        assert response.status_code == 202, response.text
        return response.json()["id"]

    def run(self, run_id: str) -> dict:
        return self.http.get(f"{BASE}/{run_id}").raise_for_status().json()

    def finish(self, run_id: str, seconds: float = 120) -> dict:
        def finished():
            run = self.run(run_id)
            return run if run["status"] in FINISHED else None

        return until(finished, "the run to finish", seconds)

    def reaches(self, run_id: str, stage: str) -> None:
        until(lambda: self.run(run_id)["progress"]["stage"] == stage, f"stage {stage}")


def slow(stand_ins: str, agent: str = "", delay: float = 0) -> None:
    body = {"slow_agent": agent, "delay": delay}
    httpx.post(f"{stand_ins}/control", json=body, trust_env=False).raise_for_status()


def full_run(api: Api) -> str:
    run_id = api.start()
    run = api.finish(run_id)
    assert run["status"] == "completed", run["progress"]["error"]
    assert run["progress"]["sources_found"] >= 3 and run["progress"]["llm_calls"] >= 8
    check_reports(api, run_id)
    return run_id


def check_reports(api: Api, run_id: str) -> None:
    report = f"{BASE}/{run_id}/report"
    assert api.http.get(report).text.startswith("# Cycling to work in Norland")
    assert api.http.get(report, params={"format": "pdf"}).content.startswith(b"%PDF")
    assert api.http.get(report, params={"format": "json"}).json()["claims"]


def cancel_and_resume(api: Api, stand_ins: str) -> str:
    slow(stand_ins, "Fact Checking Agent", 4)
    run_id = api.start()
    api.reaches(run_id, "verifying")
    assert api.http.post(f"{BASE}/{run_id}/cancel").status_code == 202
    assert api.finish(run_id)["status"] == "cancelled"
    slow(stand_ins)
    assert api.http.post(f"{BASE}/{run_id}/resume").status_code == 202
    assert api.finish(run_id)["status"] == "completed"
    check_reports(api, run_id)
    return run_id


def delete(api: Api, run_id: str) -> None:
    assert api.http.delete(f"{BASE}/{run_id}").status_code == 204
    assert api.http.get(f"{BASE}/{run_id}").status_code == 404
