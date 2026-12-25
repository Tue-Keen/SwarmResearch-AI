"""Starts the real API and dashboard as separate processes and uses them from outside.

Run with: pytest -m e2e. The dashboard test needs a browser: playwright install chromium
"""

from __future__ import annotations

import os
import socket
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import httpx
import pytest

from tests import smoke
from tests.stand_ins import StandIns

pytestmark = pytest.mark.e2e
ROOT = Path(__file__).resolve().parent.parent


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def stand_ins():
    server = StandIns().start()
    yield f"http://127.0.0.1:{server.port}"
    server.shutdown()


@pytest.fixture
def launch(tmp_path, stand_ins):
    """Start a command with the application's settings; everything is stopped afterwards."""
    started = []

    def run(*command: str, **settings: str) -> subprocess.Popen:
        environment = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")} | {
            "OPENAI_BASE_URL": f"{stand_ins}/v1",
            "OPENAI_API_KEY": "not-needed",
            "OPENAI_MODEL": "stand-in",
            "SEARCH_PROVIDER": "searxng",
            "SEARXNG_URL": stand_ins,
            "ACADEMIC_PROVIDERS": "none",
            "DATABASE_URL": f"sqlite:///{tmp_path / 'research.db'}",
            "WORKSPACE_DIR": str(tmp_path / "workspace"),
            "HTTP_RETRY_ATTEMPTS": "0",
            **settings,
        }
        output = (tmp_path / f"log-{len(started)}.txt").open("w")
        process = subprocess.Popen(
            [sys.executable, "-m", *command], cwd=ROOT, env=environment, stdout=output, stderr=output
        )
        started.append((process, output))
        return process

    yield run
    for process, output in started:
        process.kill()
        process.wait()
        output.close()
    # Shown by pytest if the test failed.
    for file in sorted(tmp_path.glob("log-*.txt")):
        print(f"--- {file.name}\n{file.read_text(errors='replace')[-6000:]}")


@pytest.fixture
def start_api(launch):
    def start(port: int, **settings: str) -> tuple[smoke.Api, subprocess.Popen]:
        process = launch("uvicorn", "api.main:app", "--port", str(port), **settings)
        api = smoke.Api(f"http://127.0.0.1:{port}", settings.get("API_AUTH_TOKEN", ""))
        api.ready()
        return api, process

    return start


def test_api(start_api, stand_ins):
    api, _ = start_api(free_port(), API_AUTH_TOKEN="a-long-test-token", LOG_FORMAT="json")
    assert httpx.get(f"{api.http.base_url}/api/v1/research", trust_env=False).status_code == 401
    first = smoke.full_run(api)
    smoke.cancel_and_resume(api, stand_ins)
    assert 'tueswarm_runs_total{outcome="completed"} 2' in api.http.get("/api/v1/metrics").text
    smoke.delete(api, first)


def test_a_killed_run_is_noticed_and_resumed(start_api, stand_ins, tmp_path):
    port = free_port()
    api, process = start_api(port)
    smoke.slow(stand_ins, "Fact Checking Agent", 60)
    run_id = api.start()
    api.reaches(run_id, "verifying")
    process.kill()  # No chance to clean up, like a power cut.
    process.wait()
    calls_before = api_calls(tmp_path, run_id)
    smoke.slow(stand_ins)

    # Pretend that 90 seconds have passed since the last heartbeat, instead of waiting for them.
    with closing(sqlite3.connect(tmp_path / "research.db")) as db, db:
        db.execute("UPDATE research_runs SET heartbeat_at = datetime(heartbeat_at, '-5 minutes')")
    api, _ = start_api(port)
    run = api.finish(run_id, 40)
    assert run["status"] == "failed" and "stopped while this run was in progress" in run["progress"]["error"]
    sources = api.http.get(f"{smoke.BASE}/{run_id}/sources").json()
    assert sources and calls_before

    assert api.http.post(f"{smoke.BASE}/{run_id}/resume").status_code == 202
    assert api.finish(run_id)["status"] == "completed"
    smoke.check_reports(api, run_id)
    # The research agents' work was kept rather than done again.
    agents = [o["agent"] for o in api.http.get(f"{smoke.BASE}/{run_id}/agents").json()]
    assert agents.count("Primary-Research-Agent") == 1


def api_calls(tmp_path: Path, run_id: str) -> int:
    with closing(sqlite3.connect(tmp_path / "research.db")) as db:
        return db.execute("SELECT count(*) FROM agent_outputs WHERE run_id = ?", (run_id,)).fetchone()[0]


def test_dashboard_in_a_browser(launch, stand_ins):
    playwright = pytest.importorskip("playwright.sync_api")
    port = free_port()
    launch(
        "streamlit",
        "run",
        "app/main.py",
        f"--server.port={port}",
        "--server.headless=true",
        DASHBOARD_PASSWORD="a-good-password",
        MAX_CONCURRENT_RUNS="1",
    )
    url = f"http://localhost:{port}"
    smoke.until(lambda: httpx.get(f"{url}/_stcore/health", trust_env=False).is_success, "the dashboard")
    with playwright.sync_playwright() as p:
        # BROWSER_CHANNEL=chrome uses an installed Chrome instead of Playwright's own browser.
        browser = p.chromium.launch(channel=os.environ.get("BROWSER_CHANNEL"))
        page = browser.new_page()
        page.set_default_timeout(60_000)
        see = playwright.expect
        see.set_options(timeout=60_000)

        page.goto(url)
        page.get_by_label("Password", exact=True).fill("a-good-password")
        page.get_by_role("button", name="Sign in").click()

        def start() -> None:
            page.get_by_role("button", name="New research").click()
            page.get_by_label("Topic").fill("Norland cycling")
            page.get_by_label("Research question").fill("How many commuters in Norland cycle to work?")
            page.get_by_role("button", name="Start research").click()

        # Progress, then cancelling.
        smoke.slow(stand_ins, "Fact Checking Agent", 5)
        start()
        see(page.get_by_text("Fact-checking and critical analysis")).to_be_visible()
        see(page.get_by_text("Claims checked")).to_be_visible()
        page.get_by_role("button", name="Cancel").click()
        see(page.get_by_text("Cancelled").first).to_be_visible()

        # Resuming, then the report and its downloads.
        smoke.slow(stand_ins)
        page.get_by_role("button", name="Resume").click()
        see(page.get_by_text("Completed").first).to_be_visible()
        for button, beginning in (("Markdown", b"# Cycling to work"), ("PDF", b"%PDF"), ("All data (JSON)", b"{")):
            with page.expect_download() as download:
                page.get_by_role("button", name=button).click()
            assert Path(download.value.path()).read_bytes().startswith(beginning)

        # Deleting.
        page.get_by_role("button", name="Delete", exact=True).click()
        page.get_by_role("button", name="Delete permanently").click()
        see(page.get_by_text("No research yet")).to_be_visible()
        browser.close()
