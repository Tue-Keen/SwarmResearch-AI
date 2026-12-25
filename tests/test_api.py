"""API endpoints."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from api.main import app
from services.research_service import get_service

BODY = {"topic": "Norland cycling", "question": "How many commuters in Norland cycle to work?"}
BASE = "/api/v1/research"


@pytest.fixture
def make_client(make_service):
    def build(**settings) -> TestClient:
        service = make_service(**settings)
        app.dependency_overrides[get_service] = lambda: service
        return TestClient(app)

    yield build
    app.dependency_overrides.clear()


def wait(client: TestClient, run_id: str) -> dict:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        run = client.get(f"{BASE}/{run_id}").json()
        if run["status"] in ("completed", "failed", "cancelled"):
            return run
        time.sleep(0.05)
    raise AssertionError("the run did not finish")


def test_whole_lifecycle(make_client):
    client = make_client()
    started = client.post(BASE, json=BODY)
    assert started.status_code == 202
    run_id = started.json()["id"]
    run = wait(client, run_id)
    assert run["status"] == "completed" and run["quality_score"] == 91

    assert [r["id"] for r in client.get(BASE).json()] == [run_id]
    assert len(client.get(f"{BASE}/{run_id}/sources").json()) == 5
    assert len(client.get(f"{BASE}/{run_id}/claims").json()) == 4
    assert len(client.get(f"{BASE}/{run_id}/claims", params={"status": "VERIFIED"}).json()) == 1
    assert len(client.get(f"{BASE}/{run_id}/agents").json()) == 9
    assert len(client.get(f"{BASE}/{run_id}/versions").json()) == 1

    report = client.get(f"{BASE}/{run_id}/report")
    assert report.text.startswith("# Cycling to work in Norland")
    assert "attachment" in report.headers["content-disposition"]
    assert client.get(f"{BASE}/{run_id}/report", params={"format": "pdf"}).content.startswith(b"%PDF")
    assert client.get(f"{BASE}/{run_id}/report", params={"format": "json"}).json()["claims"]
    assert client.get(f"{BASE}/{run_id}/report", params={"version": 9}).status_code == 404
    assert client.get(f"{BASE}/compare", params={"left": run_id, "right": run_id}).json()["shared_sources"]

    assert client.post(f"{BASE}/{run_id}/cancel").status_code == 409
    assert client.delete(f"{BASE}/{run_id}").status_code == 204
    assert client.get(f"{BASE}/{run_id}").status_code == 404


@pytest.mark.parametrize(
    "change",
    [{"topic": ""}, {"question": "short"}, {"question": "x" * 2001}, {"depth": "endless"}, {"max_sources": 0}],
)
def test_bad_input_is_rejected(make_client, change):
    assert make_client().post(BASE, json=BODY | change).status_code == 422


def test_missing_configuration_is_reported(make_client):
    client = make_client(openai_model="")
    response = client.post(BASE, json=BODY)
    assert response.status_code == 503 and "OPENAI_MODEL" in response.json()["detail"]
    status = client.get("/api/v1/system").json()
    assert not status["ready"] and "not-a-real-key" not in str(status)


def test_token_protection(make_client):
    client = make_client(api_auth_token="a-long-test-token")
    assert client.get("/health").status_code == 200
    assert client.get(BASE).status_code == 401
    assert client.get(BASE, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get(BASE, headers={"Authorization": "Bearer a-long-test-token"}).status_code == 200


def test_model_check(make_client, model):
    client = make_client()
    assert client.post("/api/v1/system/check-model").json()["ok"]
    model.replies["Connection Check"] = lambda p, n: RuntimeError("Connection error.")
    failed = client.post("/api/v1/system/check-model").json()
    assert not failed["ok"] and "server is running" in failed["message"]
