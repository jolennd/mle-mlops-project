"""Prometheus metrics for the prediction service.

Every label takes values from a small fixed set: the matched route template (or
"unmatched"), an allow-listed method, a status class and an error kind. No label
carries a client address, request body field, zone ID, distance or model hash.
"""

import math
import time

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)
from starlette.responses import Response

UNMATCHED = "unmatched"
OTHER_METHOD = "OTHER"
ALLOWED_METHODS = frozenset({"GET", "POST"})

DURATION_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
PREDICTION_BUCKETS = (
    0.0,
    1.0,
    2.0,
    5.0,
    10.0,
    15.0,
    20.0,
    30.0,
    45.0,
    60.0,
    90.0,
    120.0,
)


def status_class(status: int) -> str:
    return f"{status // 100}xx"


def error_kind(status: int) -> str | None:
    """The error kind for a status code, or None when the response is not an error."""
    if status == 422:
        return "validation"
    if 400 <= status < 500:
        return "client_error"
    if status >= 500:
        return "server_error"
    return None


class Metrics:
    """The service metrics, on a registry owned by one app instance."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "taxi_api_requests_total",
            "HTTP requests by method, route template and status class.",
            ["method", "route", "status_class"],
            registry=self.registry,
        )
        self.duration = Histogram(
            "taxi_api_request_duration_seconds",
            "HTTP request duration in seconds by route template.",
            ["route"],
            buckets=DURATION_BUCKETS,
            registry=self.registry,
        )
        self.errors = Counter(
            "taxi_api_errors_total",
            "HTTP error responses by route template and error kind.",
            ["route", "kind"],
            registry=self.registry,
        )
        self.predictions = Histogram(
            "taxi_api_prediction_minutes",
            "Predicted trip durations in minutes, one observation per trip.",
            buckets=PREDICTION_BUCKETS,
            registry=self.registry,
        )

    def record_request(self, method: str, route: str, status: int, seconds: float):
        method = method if method in ALLOWED_METHODS else OTHER_METHOD
        self.requests.labels(method, route, status_class(status)).inc()
        self.duration.labels(route).observe(seconds)
        kind = error_kind(status)
        if kind is not None:
            self.errors.labels(route, kind).inc()

    def observe_predictions(self, values) -> None:
        for value in values:
            if math.isfinite(value):
                self.predictions.observe(value)

    def render(self) -> Response:
        return Response(generate_latest(self.registry), media_type=CONTENT_TYPE_LATEST)


class MetricsMiddleware:
    """Records every HTTP request that gets a response.

    An unhandled exception counts as a 500 and is then re-raised. A cancellation
    (client disconnect, shutdown) propagates and is not recorded, and neither is a
    request that ended without sending a response.
    """

    def __init__(self, app, metrics: Metrics) -> None:
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        status = None
        start = time.perf_counter()

        async def send_wrapper(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            self._record(scope, 500, start)
            raise
        if status is not None:
            self._record(scope, status, start)

    def _record(self, scope, status: int, start: float) -> None:
        route = getattr(scope.get("route"), "path", None) or UNMATCHED
        self.metrics.record_request(
            scope["method"], route, status, time.perf_counter() - start
        )
