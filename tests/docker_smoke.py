"""Builds and uses the Docker Compose setup as a reader of the README would.

    python -m tests.docker_smoke

Uses its own project name, ports and volume, so an existing installation is not touched. The model and
search engine are stand-ins on this computer. Needs Docker; run by .github/workflows/tests.yml.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import httpx

from tests import smoke
from tests.stand_ins import StandIns

TOKEN = "a-long-test-token"
API, DASHBOARD = "http://127.0.0.1:18000", "http://127.0.0.1:18501"
OVERRIDES = """
services:
  api:
    env_file: !override {env}
    ports: !override ["127.0.0.1:18000:8000"]
  dashboard:
    env_file: !override {env}
    ports: !override ["127.0.0.1:18501:8501"]
"""


def main() -> None:
    server = StandIns().start()
    stand_ins = f"http://127.0.0.1:{server.port}"
    from_container = f"http://host.docker.internal:{server.port}"
    with tempfile.TemporaryDirectory() as folder:
        env, overrides = Path(folder, "test.env"), Path(folder, "overrides.yml")
        env.write_text(
            f"OPENAI_BASE_URL={from_container}/v1\nOPENAI_API_KEY=not-needed\nOPENAI_MODEL=stand-in\n"
            f"SEARCH_PROVIDER=searxng\nSEARXNG_URL={from_container}\nACADEMIC_PROVIDERS=none\n"
            f"HTTP_RETRY_ATTEMPTS=0\nAPI_AUTH_TOKEN={TOKEN}\n"
        )
        overrides.write_text(OVERRIDES.format(env=env))
        command = ["docker", "compose", "-p", "tueswarm-smoke", "-f", "docker-compose.yml", "-f", str(overrides)]

        def compose(*arguments: str, text: str | None = None) -> str:
            print("$ docker compose", *arguments, flush=True)
            done = subprocess.run([*command, *arguments], input=text, text=True, stdout=subprocess.PIPE, check=True)
            return done.stdout

        try:
            check(compose, stand_ins)
        except BaseException:
            subprocess.run([*command, "ps", "--all"], check=False)
            subprocess.run([*command, "logs", "--tail", "150"], check=False)
            raise
        finally:
            subprocess.run([*command, "down", "--volumes"], check=False)


def step(text: str) -> None:
    print(f"\n== {text}", flush=True)


def check(compose, stand_ins: str) -> None:
    step("Build and start; both services must report that they are healthy")
    if "--no-build" not in sys.argv:
        compose("build")
    compose("up", "--detach", "--wait", "--wait-timeout", "180")
    api = smoke.Api(API, TOKEN)
    api.ready()
    assert httpx.get(f"{API}/api/v1/research", trust_env=False).status_code == 401
    assert httpx.get(f"{DASHBOARD}/_stcore/health", trust_env=False).is_success
    assert "uid=0" not in compose("exec", "-T", "api", "id")

    step("Research, reports, cancel and resume")
    kept = smoke.full_run(api)
    smoke.delete(api, smoke.cancel_and_resume(api, stand_ins))

    step("New containers keep the research, which is on the volume")
    compose("down")
    compose("up", "--detach", "--wait", "--wait-timeout", "180")
    api.ready()
    assert api.run(kept)["status"] == "completed"
    smoke.check_reports(api, kept)

    step("A run whose container was killed is marked failed after 90 seconds, and resumes")
    smoke.slow(stand_ins, "Fact Checking Agent", 300)
    killed = api.start()
    api.reaches(killed, "verifying")
    compose("kill", "api")
    smoke.slow(stand_ins)
    compose("up", "--detach", "--wait", "--wait-timeout", "180")
    api.ready()
    assert api.finish(killed, 150)["status"] == "failed"
    assert api.http.post(f"{smoke.BASE}/{killed}/resume").status_code == 202
    assert api.finish(killed)["status"] == "completed"

    step("Back up, delete, restore")
    compose("exec", "-T", "api", "python", "-m", "database.backup", "create", "/data/backup.db")
    smoke.delete(api, kept)
    compose("stop")
    compose("run", "--rm", "-T", "api", "python", "-m", "database.backup", "restore", "/data/backup.db")
    compose("up", "--detach", "--wait", "--wait-timeout", "180")
    api.ready()
    assert {r["id"] for r in api.http.get(smoke.BASE).json()} == {kept, killed}
    smoke.check_reports(api, kept)
    print("\nAll steps passed.")


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent.parent)
    main()
