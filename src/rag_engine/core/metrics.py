"""Lightweight thread-safe Prometheus-compatible request metrics collector."""

from __future__ import annotations

import threading
import time
from collections import defaultdict


class MetricsCollector:
    """Tracks HTTP request counts, error counts, and latency sums per endpoint."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started_at = time.time()
        self._requests_total: dict[tuple[str, str, int], int] = defaultdict(int)
        self._duration_sum_seconds: dict[tuple[str, str], float] = defaultdict(float)
        self._duration_count: dict[tuple[str, str], int] = defaultdict(int)
        self._errors_5xx_total: int = 0

    def record_request(
        self,
        *,
        method: str,
        path: str,
        status_code: int,
        duration_seconds: float,
    ) -> None:
        """Record metrics for a completed HTTP request."""
        with self._lock:
            self._requests_total[(method, path, status_code)] += 1
            self._duration_sum_seconds[(method, path)] += max(0.0, duration_seconds)
            self._duration_count[(method, path)] += 1
            if status_code >= 500:
                self._errors_5xx_total += 1

    def render_prometheus(self) -> str:
        """Render all metrics in Prometheus text exposition format (0.0.4)."""
        uptime = max(0.0, time.time() - self._started_at)
        lines: list[str] = [
            "# HELP rag_process_uptime_seconds Process uptime in seconds.",
            "# TYPE rag_process_uptime_seconds gauge",
            f"rag_process_uptime_seconds {uptime:.2f}",
            "# HELP rag_http_errors_5xx_total Total HTTP 5xx server errors.",
            "# TYPE rag_http_errors_5xx_total counter",
            f"rag_http_errors_5xx_total {self._errors_5xx_total}",
            "# HELP rag_http_requests_total Total HTTP requests by method, path, and status.",
            "# TYPE rag_http_requests_total counter",
        ]

        with self._lock:
            for (method, path, code), count in sorted(self._requests_total.items()):
                safe_path = path.replace('"', '\\"')
                lines.append(
                    f'rag_http_requests_total{{method="{method}",path="{safe_path}",status="{code}"}} {count}'
                )

            lines.extend(
                [
                    "# HELP rag_http_request_duration_seconds_sum Total HTTP latency in seconds.",
                    "# TYPE rag_http_request_duration_seconds_sum counter",
                ]
            )
            for (method, path), total_dur in sorted(self._duration_sum_seconds.items()):
                safe_path = path.replace('"', '\\"')
                lines.append(
                    f'rag_http_request_duration_seconds_sum{{method="{method}",path="{safe_path}"}} {total_dur:.6f}'
                )

            lines.extend(
                [
                    "# HELP rag_http_request_duration_seconds_count Observed HTTP requests for duration.",
                    "# TYPE rag_http_request_duration_seconds_count counter",
                ]
            )
            for (method, path), count in sorted(self._duration_count.items()):
                safe_path = path.replace('"', '\\"')
                lines.append(
                    f'rag_http_request_duration_seconds_count{{method="{method}",path="{safe_path}"}} {count}'
                )

        return "\n".join(lines) + "\n"


_DEFAULT_METRICS = MetricsCollector()


def get_metrics_collector() -> MetricsCollector:
    """Return the shared process metrics collector."""
    return _DEFAULT_METRICS
