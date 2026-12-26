"""HTTP with timeouts, retries, rate-limit handling and SSRF-safe page fetching."""

from __future__ import annotations

import logging
import math
import random
import threading
import time
from collections.abc import Callable
from email.utils import parsedate_to_datetime
from functools import partial
from typing import Any
from urllib.parse import urljoin, urlsplit
from urllib.request import getproxies
from weakref import WeakValueDictionary

import httpx

from config.logging import redact
from config.metrics import METRICS
from tools.safety import Resolver, check_url, resolve_host

log = logging.getLogger("tueswarm.http")

RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504}
MAX_WAIT_SECONDS = 30.0
# How long a host that refused for too many requests is left alone when it names no time itself.
PROVIDER_PAUSE_SECONDS = 300.0
PAGE_PAUSE_SECONDS = 60.0
LONGEST_PAUSE_SECONDS = 86_400.0
# Pages requested from one site at the same time, over all runs.
PAGES_PER_SITE = 6
# "api" or "page", and the host.
Key = tuple[str, str | None]
USER_AGENT = "tueswarm/1.0 (research assistant; respects robots.txt)"


class FetchError(RuntimeError):
    """A request failed for good. The message is safe to show and log."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(redact(message))
        self.status = status


class HostPaused(FetchError):
    """The host was not asked, because it refused for too many requests a short time ago."""

    def __init__(self, host: str | None, seconds: float, status: int):
        minutes = math.ceil(seconds / 60)
        wait = f"{minutes} minute{'s' * (minutes != 1)}" if minutes < 120 else f"{round(minutes / 60)} hours"
        super().__init__(
            f"{host} recently refused requests (HTTP {status}), so it is not asked again for {wait}", status
        )


class PinnedTransport(httpx.HTTPTransport):
    """Connects to the address that was checked, instead of looking the name up a second time.

    Without this, a hostile DNS server could give a public address to the check and an internal
    one to the connection. TLS still verifies the certificate against the real host name.
    """

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        address = request.extensions.get("checked_address")
        if address:
            request = httpx.Request(
                request.method,
                request.url.copy_with(host=address),
                headers=request.headers,
                stream=request.stream,
                extensions={**request.extensions, "sni_hostname": request.url.host},
            )
        return super().handle_request(request)


class HttpClient:
    def __init__(
        self,
        timeout: float = 20,
        retries: int = 3,
        max_bytes: int = 3_000_000,
        pdf_max_bytes: int = 20_000_000,
        contact_email: str = "",
        transport: httpx.BaseTransport | None = None,
        resolver: Resolver = resolve_host,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        agent = f"{USER_AGENT} mailto:{contact_email}" if contact_email else USER_AGENT
        self._client = httpx.Client(
            timeout=timeout, headers={"User-Agent": agent}, transport=transport, follow_redirects=False
        )
        # Behind a proxy, the proxy does the connecting, so there is nothing to pin.
        self._pages = self._client
        if transport is None and not getproxies().keys() & {"http", "https", "all"}:
            self._pages = httpx.Client(timeout=timeout, headers={"User-Agent": agent}, transport=PinnedTransport())
        self._retries = retries
        self._max_bytes = max_bytes
        self._pdf_max_bytes = pdf_max_bytes
        self._resolver = resolver
        self._sleep = sleep
        self._clock = clock
        # When each host may be asked again, and the status it refused with. Kept for the process, so the
        # next run knows it too. A site's pages are kept apart from its API, so no page can pause a provider.
        self._paused: dict[Key, tuple[float, int]] = {}
        self._sites: WeakValueDictionary[str, threading.Semaphore] = WeakValueDictionary()
        self._lock = threading.Lock()

    def close(self) -> None:
        self._client.close()
        self._pages.close()

    def check_page_pause(self, url: str) -> None:
        """Raise HostPaused if this page's host is being left alone."""
        self._check_pause(("page", urlsplit(url).hostname))

    def _check_pause(self, key: Key) -> None:
        until, status = self._paused.get(key, (0.0, 0))
        if (left := until - self._clock()) > 0:
            raise HostPaused(key[1], left, status)

    def _pause(self, key: Key, seconds: float, status: int) -> None:
        until = self._clock() + min(seconds, LONGEST_PAUSE_SECONDS)
        with self._lock:
            self._paused[key] = max(self._paused.get(key, (0.0, 0)), (until, status))

    def _site(self, host: str) -> threading.Semaphore:
        with self._lock:
            if (site := self._sites.get(host)) is None:
                site = self._sites[host] = threading.Semaphore(PAGES_PER_SITE)
        return site

    def request_json(self, method: str, url: str, pause: float = 0, **kwargs: Any) -> Any:
        """Call a configured API and return its JSON.

        ``pause`` is how long to leave it alone if it keeps refusing for too many requests without naming
        a time. A time that it does name is always kept to.
        """
        # These addresses come from the settings, so there are only a few of them.
        provider = urlsplit(url).hostname
        try:
            response = self._with_retries(
                lambda: self._client.request(method, url, **kwargs), url, ("api", provider), pause
            )
        except HostPaused:
            raise
        except FetchError as error:
            METRICS.add("provider_requests_total", provider=provider, result=error.status or "unreachable")
            raise
        METRICS.add("provider_requests_total", provider=provider, result="ok")
        try:
            return response.json()
        except ValueError as error:
            raise FetchError(f"{urlsplit(url).hostname} returned invalid JSON") from error

    def fetch_public(self, url: str, max_redirects: int = 5) -> tuple[str, str, bytes]:
        """Fetch an untrusted URL. Returns (final URL, content type, body)."""
        try:
            page = self._fetch_public(url, max_redirects)
        except HostPaused:
            raise
        except FetchError as error:
            METRICS.add("pages_fetched_total", result=error.status or "failed")
            raise
        METRICS.add("pages_fetched_total", result="ok")
        return page

    def _fetch_public(self, url: str, max_redirects: int) -> tuple[str, str, bytes]:
        """Each redirect hop is checked again, so a public page cannot bounce the fetcher to an
        internal address.
        """
        for _ in range(max_redirects + 1):
            address = check_url(url, self._resolver)[0]
            key = ("page", urlsplit(url).hostname)
            response = self._with_retries(partial(self._read_limited, url, address), url, key, PAGE_PAUSE_SECONDS)
            if response.is_redirect:
                try:
                    url = urljoin(url, response.headers.get("location", ""))
                except ValueError as error:
                    raise FetchError("The page redirected to an invalid address") from error
                continue
            return url, response.headers.get("content-type", "").lower(), response.content
        raise FetchError("Too many redirects")

    def _read_limited(self, url: str, address: str) -> httpx.Response:
        request = self._pages.stream("GET", url, extensions={"checked_address": address})
        with self._site(urlsplit(url).hostname or ""), request as response:
            is_pdf = "pdf" in response.headers.get("content-type", "").lower()
            limit = self._pdf_max_bytes if is_pdf else self._max_bytes
            body = bytearray()
            if not response.is_redirect and response.status_code not in RETRY_STATUS:
                for chunk in response.iter_bytes():
                    body += chunk
                    if len(body) > limit:
                        raise FetchError(f"Page is larger than {limit} bytes")
            headers = {
                k: v for k, v in response.headers.items() if k.lower() in ("content-type", "location", "retry-after")
            }
            return httpx.Response(response.status_code, headers=headers, content=bytes(body), request=response.request)

    def _with_retries(self, send: Callable[[], httpx.Response], url: str, key: Key, pause: float) -> httpx.Response:
        host = urlsplit(url).hostname
        for attempt in range(self._retries + 1):
            # Before each attempt: another request may have found out in the meantime.
            self._check_pause(key)
            wait = None
            try:
                response = send()
            except httpx.TimeoutException:
                problem = FetchError(f"{host} timed out")
            except httpx.TransportError as error:
                problem = FetchError(f"Could not reach {host}: {type(error).__name__}")
            except httpx.InvalidURL as error:
                raise FetchError("Invalid URL") from error
            except httpx.RequestError as error:
                raise FetchError(f"{host} sent an unreadable response") from error
            else:
                if response.status_code < 400:
                    return response
                problem = FetchError(f"{host} returned HTTP {response.status_code}", response.status_code)
                if response.status_code not in RETRY_STATUS:
                    raise problem
                wait = _retry_after(response)
                if response.status_code == 429 or (response.status_code == 503 and wait is not None):
                    if wait is not None and wait > MAX_WAIT_SECONDS:
                        # One page must not shut out its whole site for a day, for this run and later ones.
                        rest = min(wait, PAGE_PAUSE_SECONDS) if key[0] == "page" else wait
                        self._pause(key, rest, response.status_code)
                    elif attempt == self._retries and pause:
                        self._pause(key, pause, response.status_code)
            if attempt == self._retries:
                raise problem
            if wait is None:
                wait = min(2**attempt, MAX_WAIT_SECONDS) * random.uniform(0.5, 1.0)
            if wait > MAX_WAIT_SECONDS:
                raise problem
            log.info("%s; retry %d in %.1fs", problem, attempt + 1, wait)
            self._sleep(wait)
        raise AssertionError("unreachable")


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
    except (TypeError, ValueError):
        return None
