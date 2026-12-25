"""The real LiteLLM client against a local OpenAI-compatible server, over real HTTP."""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agents.base import AgentReplyError
from agents.coordinator import REVIEWER
from orchestration.agent_manager import AgentManager
from orchestration.model_errors import advice
from orchestration.state_manager import RunGuard, StateManager

KEY = "local-test-key-123456"


@pytest.fixture
def server():
    seen = {"requests": [], "status": 200}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            seen["requests"].append({"path": self.path, "auth": self.headers["authorization"], "body": body})
            reply = {
                "id": "x",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": '{"sufficient": true}'},
                    }
                ],
                "usage": {"prompt_tokens": 70, "completion_tokens": 7, "total_tokens": 77},
            }
            if seen["status"] != 200:
                reply = {"error": {"message": f"Bad key {KEY}", "type": "auth"}}
            data = json.dumps(reply).encode()
            self.send_response(seen["status"])
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    seen["url"] = f"http://127.0.0.1:{httpd.server_port}/v1"
    yield seen
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def make_manager(server, make_settings, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")

    def build(**changes) -> AgentManager:
        values = {"openai_base_url": server["url"], "openai_api_key": KEY, "llm_retry_attempts": 0}
        settings = make_settings(**(values | changes))
        state = StateManager()
        return AgentManager(settings, RunGuard(settings, state), state)

    return build


def test_request_and_usage(server, make_manager):
    manager = make_manager()
    assert manager.run_one(REVIEWER, "Check this").sufficient
    [request] = server["requests"]
    assert request["path"] == "/v1/chat/completions" and request["auth"] == f"Bearer {KEY}"
    body = request["body"]
    assert body["model"] == "test-model"
    assert body["response_format"] == {"type": "json_object"}
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert manager.state.progress.tokens_used == 77 and manager.state.progress.llm_calls == 1


@pytest.mark.parametrize(("mode", "expected"), [("none", None), ("json_schema", "json_schema")])
def test_response_formats(server, make_manager, mode, expected):
    make_manager(llm_response_format=mode).run_one(REVIEWER, "Check this")
    assert (server["requests"][0]["body"].get("response_format") or {}).get("type") == expected


def test_reasoning_effort_reaches_the_server_only_when_set(server, make_manager):
    make_manager().run_one(REVIEWER, "Check this")
    make_manager(llm_reasoning_effort="none", llm_temperature=0.2).run_one(REVIEWER, "Check this")
    first, second = (r["body"] for r in server["requests"])
    assert "reasoning_effort" not in first and "temperature" not in first
    assert second["reasoning_effort"] == "none" and second["temperature"] == 0.2


def test_parallel_agents_over_http(server, make_manager):
    # Hung on Python 3.11 when Swarms ran these agents on a temporary asyncio loop.
    specs = [REVIEWER, replace(REVIEWER, key="other", name="Other-Agent")]
    outputs = make_manager().run_concurrent(specs, "Check this")
    assert outputs[REVIEWER.key].sufficient and outputs["other"].sufficient


def test_provider_errors_are_readable_and_hide_the_key(server, make_manager):
    server["status"] = 401
    with pytest.raises(AgentReplyError) as error:
        make_manager().run_one(REVIEWER, "Check this")
    assert "Lead Research Coordinator" in str(error.value) and KEY not in str(error.value)


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Connection error.", "Check that the server is running"),
        ("The number of tokens to keep from the initial prompt is greater than the context length", "SOURCE_EXCERPT"),
        ("Request timed out.", "LLM_TIMEOUT_SECONDS"),
        ("Error 401: Incorrect API key provided", "OPENAI_API_KEY"),
        ("No models loaded. Please load a model", "OPENAI_MODEL"),
        ("'response_format.type' must be 'json_schema' or 'text'", "LLM_RESPONSE_FORMAT"),
        ("Something unheard of", ""),
    ],
)
def test_errors_come_with_advice(make_settings, message, expected):
    hint = advice(message, make_settings())
    assert expected in hint and bool(hint) == bool(expected)


def test_a_stopped_server_is_explained(make_manager):
    with pytest.raises(AgentReplyError, match="Check that the server is running"):
        make_manager(openai_base_url="http://127.0.0.1:9/v1").run_one(REVIEWER, "Check this")
