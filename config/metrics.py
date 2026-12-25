"""Counters kept in memory by each process and served by the API in Prometheus' text format."""

from __future__ import annotations

import threading

HELP = {
    "http_requests_total": "API requests by method, route and status",
    "http_request_seconds": "Time taken by API requests",
    "rejected_requests_total": "API requests refused before reaching a route, by reason",
    "runs_total": "Finished research runs by outcome",
    "run_seconds": "Duration of finished runs",
    "model_calls_total": "Model calls by agent and result",
    "model_call_seconds": "Time taken by model calls",
    "model_tokens_total": "Tokens reported by the model provider",
    "provider_requests_total": "Search and paper database requests by provider and result",
    "pages_fetched_total": "Web pages and PDFs requested, by result",
    "revisions_total": "Times a report was sent back for revision",
}


class Metrics:
    def __init__(self) -> None:
        self._values: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._lock = threading.Lock()

    def add(self, name: str, value: float = 1, **labels: object) -> None:
        key = (name, tuple(sorted((k, str(v)) for k, v in labels.items())))
        with self._lock:
            self._values[key] = self._values.get(key, 0) + value

    def time(self, name: str, seconds: float, **labels: object) -> None:
        """Record a duration as a sum and a count, from which an average can be taken."""
        self.add(f"{name}_sum", seconds, **labels)
        self.add(f"{name}_count", 1, **labels)

    def get(self, name: str, **labels: object) -> float:
        """The total over every series that has these labels."""
        wanted = {(k, str(v)) for k, v in labels.items()}
        with self._lock:
            return sum(v for (n, given), v in self._values.items() if n == name and wanted <= set(given))

    def render(self) -> str:
        with self._lock:
            values = sorted(self._values.items())
        lines: list[str] = []
        described: set[str] = set()
        for (name, labels), value in values:
            base = name.removesuffix("_sum").removesuffix("_count")
            if base not in described:
                described.add(base)
                kind = "summary" if base != name else "counter"
                lines += [f"# HELP tueswarm_{base} {HELP.get(base, base)}", f"# TYPE tueswarm_{base} {kind}"]
            shown = ",".join(f'{k}="{_escape(v)}"' for k, v in labels)
            lines.append(f"tueswarm_{name}{{{shown}}} {value:g}" if shown else f"tueswarm_{name} {value:g}")
        return "\n".join(lines) + "\n"


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


METRICS = Metrics()
