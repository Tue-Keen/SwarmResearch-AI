"""HTTP stand-ins for the model and the search engine, for tests that start the real application.

    python -m tests.stand_ins 9100

serves an OpenAI-compatible API at /v1 and a SearXNG-compatible search at /search. The answers are
those of ``tests/fakes.py``. POST /control {"slow_agent": "...", "delay": 5} makes one agent slow, so
that a test can act while a run is in progress. Listens on every address, for Docker.
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from tests.fakes import BLOG_QUOTE, NEWS_QUOTE, OFFICIAL_QUOTE, OLD_QUOTE, SEARCH_HITS, FakeModel

# The application refuses to open pages on private networks, so the text comes with the search
# results. Names under .invalid never resolve.
TEXT = [f"{OFFICIAL_QUOTE} {OLD_QUOTE}", NEWS_QUOTE, BLOG_QUOTE, "Cycling in Norland has grown since 2019."]
RESULTS = [
    {"title": title, "url": f"https://site{number}.invalid/norland-cycling", "content": text}
    for number, ((title, _, _), text) in enumerate(zip(SEARCH_HITS, TEXT, strict=True))
]


class StandIns(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int = 0):
        super().__init__(("0.0.0.0", port), _Handler)
        self.model = FakeModel()
        self.control: dict = {}

    @property
    def port(self) -> int:
        return self.server_address[1]

    def start(self) -> StandIns:
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self


class _Handler(BaseHTTPRequestHandler):
    server: StandIns

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        self._send({"results": RESULTS} if path == "/search" else {"status": "ok"})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/control":
            self.server.control = body
            self._send({"status": "ok"})
            return
        agent = re.match(r"You are the ([\w ]+?)\.", body["messages"][0]["content"]).group(1)
        control = self.server.control
        if control.get("slow_agent") in (agent, "any"):
            time.sleep(control["delay"])
        self._send(self.server.model._answer(body).model_dump())

    def _send(self, data: dict) -> None:
        payload = json.dumps(data).encode()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except ConnectionError:
            pass  # The application was stopped while it waited, as some tests intend.

    def log_message(self, *args) -> None:
        pass


if __name__ == "__main__":
    StandIns(int(sys.argv[1])).serve_forever()
