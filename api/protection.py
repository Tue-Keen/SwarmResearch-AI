"""Checks made on every API request before any route runs, and headers added to every response."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from math import ceil

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from config.metrics import METRICS
from config.settings import Settings

log = logging.getLogger("tueswarm.api")
WINDOW_SECONDS = 60
MOST_CLIENTS = 10_000

_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}
# The interactive docs load their scripts from a CDN, so only framing is restricted there.
_DOCS = ("/docs", "/redoc")


class RateLimiter:
    """At most ``limit`` requests per client in any 60 seconds. 0 turns it off."""

    def __init__(self, limit: int, clock: Callable[[], float] = time.monotonic):
        self.limit = limit
        self._clock = clock
        self._seen: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def wait(self, client: str) -> int:
        """0 if the request may go ahead, else the seconds until one may."""
        if not self.limit:
            return 0
        now = self._clock()
        with self._lock:
            if client not in self._seen and len(self._seen) >= MOST_CLIENTS:
                self._forget_idle(now)
            times = self._seen.setdefault(client, deque())
            while times and times[0] <= now - WINDOW_SECONDS:
                times.popleft()
            if len(times) >= self.limit:
                return max(1, ceil(times[0] + WINDOW_SECONDS - now))
            times.append(now)
            return 0

    def _forget_idle(self, now: float) -> None:
        self._seen = {c: t for c, t in self._seen.items() if t and t[-1] > now - WINDOW_SECONDS}
        while len(self._seen) >= MOST_CLIENTS:  # Every client is active, so drop the oldest entry.
            self._seen.pop(next(iter(self._seen)))


def is_costly(method: str, path: str) -> bool:
    """Requests that start model calls or build a PDF."""
    if method == "POST":
        return path.endswith(("/research", "/resume", "/check-model"))
    return method == "GET" and path.endswith("/report")


class Protection:
    """Host check, rate limits, body size limit, response headers, request log and metrics."""

    def __init__(self, app: ASGIApp, settings: Settings):
        self.app = app
        self.hosts = {h.strip().lower() for h in settings.api_allowed_hosts.split(",") if h.strip()}
        self.max_body = settings.api_max_body_bytes
        self.all = RateLimiter(settings.api_requests_per_minute)
        self.costly = RateLimiter(settings.api_costly_requests_per_minute)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = time.monotonic()
        request_id = uuid.uuid4().hex[:12]
        path, method = scope["path"], scope["method"]
        status = 500

        async def send_checked(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = MutableHeaders(scope=message)
                for name, value in _HEADERS.items():
                    headers.setdefault(name, value)
                policy = "frame-ancestors 'none'"
                headers["Content-Security-Policy"] = policy if path in _DOCS else f"default-src 'none'; {policy}"
                headers["X-Request-ID"] = request_id
            await send(message)

        try:
            refusal = self._refusal(scope)
            body = b""
            if refusal is None:
                body, too_big = await self._read(receive)
                refusal = (413, "The request is too large", "body_size", {}) if too_big else None
            if refusal:
                code, detail, reason, headers = refusal
                METRICS.add("rejected_requests_total", reason=reason)
                await _reply(send_checked, code, detail, headers)
            else:
                await self.app(scope, _replay(body, receive), send_checked)
        finally:
            # The route's pattern, not the address, so that run ids do not each get a series.
            route = getattr(scope.get("route"), "path", "none")
            seconds = time.monotonic() - started
            METRICS.add("http_requests_total", method=method, route=route, status=status)
            METRICS.time("http_request_seconds", seconds, route=route)
            if not path.startswith("/health"):
                fields = {"request_id": request_id, "method": method, "path": path, "status": status}
                log.info(
                    "%s %s -> %d in %.0f ms",
                    method,
                    path,
                    status,
                    seconds * 1000,
                    extra=fields | {"ms": round(seconds * 1000)},
                )

    def _refusal(self, scope: Scope) -> tuple[int, str, str, dict[str, str]] | None:
        headers = Headers(scope=scope)
        # A web page on another name must not reach an API that trusts this computer.
        if "*" not in self.hosts and _hostname(headers.get("host", "")) not in self.hosts:
            return 400, "This host name is not in API_ALLOWED_HOSTS", "host", {}
        if scope["path"].startswith("/health"):
            return None
        client = _client(scope, headers)
        limiters = [self.all, self.costly] if is_costly(scope["method"], scope["path"]) else [self.all]
        for limiter in limiters:
            if seconds := limiter.wait(client):
                detail = f"Too many requests. Try again in {seconds} seconds."
                return 429, detail, "rate", {"Retry-After": str(seconds)}
        length = headers.get("content-length", "")
        if length.isdigit() and int(length) > self.max_body:
            return 413, "The request is too large", "body_size", {}
        return None

    async def _read(self, receive: Receive) -> tuple[bytes, bool]:
        """The whole body, or as much as shows that it is too large. Its stated length may be wrong."""
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] != "http.request":
                return bytes(body), False
            body += message.get("body", b"")
            if len(body) > self.max_body:
                return b"", True
            if not message.get("more_body"):
                return bytes(body), False


def _replay(body: bytes, receive: Receive) -> Receive:
    sent = False

    async def again() -> Message:
        nonlocal sent
        if sent:
            return await receive()
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    return again


def _hostname(host: str) -> str:
    host = host.strip().lower()
    if host.startswith("["):  # IPv6
        return host.split("]")[0] + "]"
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


def _client(scope: Scope, headers: Headers) -> str:
    """The network address. A token is only a guess until it is checked, so it must not reset the count."""
    address = (scope.get("client") or ("unknown", 0))[0]
    return hashlib.sha256(address.encode()).hexdigest()[:16]


async def _reply(send: Send, status: int, detail: str, extra: dict[str, str]) -> None:
    body = json.dumps({"detail": detail}).encode()
    headers = {"content-type": "application/json", "content-length": str(len(body))} | extra
    raw = [(k.lower().encode(), v.encode()) for k, v in headers.items()]
    await send({"type": "http.response.start", "status": status, "headers": raw})
    await send({"type": "http.response.body", "body": body})
