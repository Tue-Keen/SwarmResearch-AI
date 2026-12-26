"""API endpoints."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.protection import RateLimiter
from config.metrics import METRICS
from services.research_service import get_service
from tests.smoke import until

BODY = {"topic": "Norland cycling", "question": "How many commuters in Norland cycle to work?"}
BASE = "/api/v1/research"


@pytest.fixture
def make_client(make_service):
    def build(**settings) -> TestClient:
        service = make_service(**settings)
        app = create_app(service.settings)
        app.dependency_overrides[get_service] = lambda: service
        return TestClient(app, base_url="http://localhost")

    return build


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
    assert len(client.get(f"{BASE}/{run_id}/agents").json()) == 11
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


def test_model_checks_do_not_pile_up(make_client, model):
    client = make_client()
    model.delay = 0.5
    with ThreadPoolExecutor(3) as pool:
        answers = list(pool.map(lambda _: client.post("/api/v1/system/check-model").json(), range(3)))
    assert sum(a["ok"] for a in answers) == 1 and model.count("Connection Check") == 1
    assert any("already running" in a["message"] for a in answers)


# --- Protection -----------------------------------------------------------------------------


def test_requests_over_the_limit_are_refused(make_client):
    client = make_client(api_requests_per_minute=3)
    assert [client.get(BASE).status_code for _ in range(4)] == [200, 200, 200, 429]
    refused = client.get(BASE)
    assert 1 <= int(refused.headers["retry-after"]) <= 60
    assert client.get("/health").status_code == 200


def test_costly_requests_have_a_lower_limit(make_client, model):
    client = make_client(api_costly_requests_per_minute=2)
    assert client.post("/api/v1/system/check-model").status_code == 200
    assert client.get(f"{BASE}/nothing/report", params={"format": "pdf"}).status_code == 404
    assert client.post(BASE, json=BODY).status_code == 429
    assert client.get(BASE).status_code == 200


def test_wrong_tokens_count_against_the_limit(make_client):
    client = make_client(api_auth_token="a-long-test-token", api_requests_per_minute=3)
    guesses = [client.get(BASE, headers={"Authorization": f"Bearer guess-{n}"}).status_code for n in range(4)]
    assert guesses == [401, 401, 401, 429]


def test_the_limit_moves_with_time():
    clock = [0.0]
    limiter = RateLimiter(2, clock=lambda: clock[0])
    assert [limiter.wait("a"), limiter.wait("a"), limiter.wait("b")] == [0, 0, 0]
    clock[0] = 45
    assert limiter.wait("a") == 15
    clock[0] = 60
    assert limiter.wait("a") == 0
    assert [RateLimiter(0).wait("a") for _ in range(50)] == [0] * 50


def test_the_limiter_does_not_grow_without_end(monkeypatch):
    monkeypatch.setattr("api.protection.MOST_CLIENTS", 10)
    limiter = RateLimiter(5)
    for number in range(100):
        limiter.wait(str(number))
    assert len(limiter._seen) <= 10


def test_large_bodies_are_refused_even_without_a_length(make_client):
    client = make_client(api_max_body_bytes=2000)
    assert client.post(BASE, json=BODY | {"question": "x" * 3000}).status_code == 413
    # A generator is sent in chunks, with no Content-Length.
    chunked = client.post(BASE, content=(b"x" * 500 for _ in range(10)), headers={"Content-Type": "application/json"})
    assert chunked.status_code == 413


def test_unknown_host_names_are_refused(make_client):
    client = make_client()
    assert client.get(BASE, headers={"Host": "evil.example.com"}).status_code == 400
    assert client.get(BASE, headers={"Host": "127.0.0.1:8000"}).status_code == 200
    assert client.get(BASE, headers={"Host": "[::1]:8000"}).status_code == 200
    assert make_client(api_allowed_hosts="research.example.com").get("/health").status_code == 400


def test_security_headers(make_client):
    client = make_client()
    for response in (client.get(BASE), client.get(f"{BASE}/unknown"), client.get(BASE, headers={"Host": "evil"})):
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["x-frame-options"] == "DENY"
        assert "default-src 'none'" in response.headers["content-security-policy"]
        assert response.headers["x-request-id"]
    # The interactive docs must still load their scripts.
    assert "default-src" not in client.get("/docs").headers["content-security-policy"]


def test_other_sites_may_not_call_the_api_unless_listed(make_client):
    ask = {"Origin": "https://app.example.com", "Access-Control-Request-Method": "POST"}
    assert "access-control-allow-origin" not in make_client().options(BASE, headers=ask).headers
    client = make_client(api_cors_origins="https://app.example.com")
    assert client.options(BASE, headers=ask).headers["access-control-allow-origin"] == "https://app.example.com"
    other = client.options(BASE, headers=ask | {"Origin": "https://evil.example.com"})
    assert "access-control-allow-origin" not in other.headers


def test_the_queue_is_visible_and_limited(make_client, model):
    client = make_client(max_concurrent_runs=1, max_queued_runs=2)
    model.delay = 0.3
    running = client.post(BASE, json=BODY).json()["id"]
    until(lambda: client.get(f"{BASE}/{running}").json()["status"] == "running", "the first run", 10)
    waiting = [client.post(BASE, json=BODY).json()["id"] for _ in range(2)]
    assert [client.get(f"{BASE}/{i}").json()["runs_ahead"] for i in [running, *waiting]] == [None, 0, 1]
    status = client.get("/api/v1/system").json()
    assert (status["runs_active"], status["runs_waiting"], status["places"]) == (1, 2, 1)
    full = client.post(BASE, json=BODY)
    assert full.status_code == 429 and "waiting" in full.json()["detail"]
    for run_id in [*waiting, running]:
        client.post(f"{BASE}/{run_id}/cancel")
    assert wait(client, waiting[0])["status"] == "cancelled"


# --- Health and metrics ---------------------------------------------------------------------


def test_readiness_follows_the_database(make_client, monkeypatch):
    client = make_client()
    assert client.get("/health/ready").status_code == 200

    def broken(*args):
        raise OSError("/secret/path/research.db is gone")

    monkeypatch.setattr("database.repository.Repository.count", broken)
    response = client.get("/health/ready")
    assert response.status_code == 503 and "secret" not in response.text
    assert client.get("/health").status_code == 200


def test_metrics(make_client):
    before = {
        "runs": METRICS.get("runs_total", outcome="completed"),
        "calls": METRICS.get("model_calls_total", agent="Fact-Checking-Agent", result="ok"),
        "tokens": METRICS.get("model_tokens_total"),
        "search": METRICS.get("provider_requests_total", provider="api.tavily.com", result="ok"),
        "pages": METRICS.get("pages_fetched_total", result="403"),
    }
    client = make_client(api_auth_token="a-long-test-token")
    assert client.get("/api/v1/metrics").status_code == 401
    client.headers["Authorization"] = "Bearer a-long-test-token"
    run_id = client.post(BASE, json=BODY).json()["id"]
    wait(client, run_id)
    until(lambda: METRICS.get("runs_total", outcome="completed") > before["runs"], "the metric", 5)
    assert METRICS.get("model_calls_total", agent="Fact-Checking-Agent", result="ok") > before["calls"]
    assert METRICS.get("model_tokens_total") > before["tokens"]
    assert METRICS.get("provider_requests_total", provider="api.tavily.com", result="ok") > before["search"]
    assert METRICS.get("pages_fetched_total", result="403") > before["pages"]
    text = client.get("/api/v1/metrics").text
    assert 'tueswarm_runs_total{outcome="completed"}' in text
    assert '/research/{run_id}"' in text
    assert run_id not in text and "test-token" not in text and "not-a-real-key" not in text
