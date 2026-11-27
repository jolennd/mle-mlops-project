"""Prometheus metrics exposed by the API (R20): names, labels, errors, predictions."""

import pytest

pytestmark = pytest.mark.integration

FAKE_SHA = "ab" * 32
ALLOWED_ROUTES = {"/health", "/predict", "/metrics", "unmatched"}
ALLOWED_METHODS = {"GET", "POST", "OTHER"}
ALLOWED_STATUS_CLASSES = {"2xx", "3xx", "4xx", "5xx"}
ALLOWED_ERROR_KINDS = {"validation", "client_error", "server_error"}

REQUESTS = "taxi_api_requests_total"
DURATION = "taxi_api_request_duration_seconds"
ERRORS = "taxi_api_errors_total"
PREDICTIONS = "taxi_api_prediction_minutes"


class FakeModel:
    """Predicts twice the trip distance, one float per record."""

    def predict(self, records):
        return [2.0 * float(r["trip_distance"]) for r in records]


class BrokenModel:
    def predict(self, records):
        raise RuntimeError("boom")


def trip(distance=1.5):
    return {"PULocationID": 1, "DOLocationID": 2, "trip_distance": distance}


def make_client(monkeypatch, fake):
    from fastapi.testclient import TestClient

    from taxi_mlops import model
    from taxi_mlops.api.app import create_app

    monkeypatch.setattr(model, "load_production_model", lambda: (fake, FAKE_SHA))
    monkeypatch.setattr(
        model,
        "read_lock",
        lambda: {"model_name": "m", "alias": "a", "version": "7", "sha256": FAKE_SHA},
    )
    return TestClient(create_app())


@pytest.fixture
def client(monkeypatch):
    with make_client(monkeypatch, FakeModel()) as test_client:
        yield test_client


@pytest.fixture
def broken_client(monkeypatch):
    with make_client(monkeypatch, BrokenModel()) as test_client:
        yield test_client


def samples(client):
    """All samples from /metrics as (name, labels, value) tuples."""
    from prometheus_client.parser import text_string_to_metric_families

    response = client.get("/metrics")
    assert response.status_code == 200
    out = []
    for family in text_string_to_metric_families(response.text):
        for s in family.samples:
            out.append((s.name, dict(s.labels), s.value))
    return out


def value(client, name, **labels):
    """Sum of the samples with this name whose labels include the given ones."""
    total = 0.0
    for sample_name, sample_labels, sample_value in samples(client):
        if sample_name == name and all(
            sample_labels.get(k) == v for k, v in labels.items()
        ):
            total += sample_value
    return total


def test_metrics_exposed(client, monkeypatch):
    response = client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    for name in (REQUESTS, DURATION, ERRORS, PREDICTIONS):
        assert name in response.text

    # Each app owns its registry: a second app starts from zero.
    client.get("/health")
    assert value(client, REQUESTS, route="/health") == 1
    with make_client(monkeypatch, FakeModel()) as other:
        assert value(other, REQUESTS, route="/health") == 0


def test_metrics_reachable_with_container_host_header(client):
    # Prometheus in a container scrapes the host by this name and port.
    response = client.get("/metrics", headers={"Host": "host.docker.internal:8000"})

    assert response.status_code == 200
    assert REQUESTS in response.text


def test_route_label_uses_template_and_unmatched(client):
    client.get("/health")
    client.get("/nope/123")
    client.get("/nope/456")

    assert value(client, REQUESTS, route="/health", status_class="2xx") == 1
    assert value(client, REQUESTS, route="unmatched", status_class="4xx") == 2
    assert value(client, DURATION + "_count", route="/health") == 1

    # Label values stay inside fixed sets, whatever paths were requested.
    for name, labels, _ in samples(client):
        if name.startswith("taxi_api_"):
            assert labels.get("route", "unmatched") in ALLOWED_ROUTES
            assert labels.get("method", "GET") in ALLOWED_METHODS
            assert labels.get("status_class", "2xx") in ALLOWED_STATUS_CLASSES
            assert labels.get("kind", "validation") in ALLOWED_ERROR_KINDS
    assert not any("/nope/" in str(labels) for _, labels, _ in samples(client))


def test_errors_counted_for_422_and_500(client, broken_client):
    client.post("/predict", json={"trips": []})
    client.post("/predict", json={"trips": [trip(distance=-1.0)]})
    client.get("/nope")

    assert value(client, ERRORS, route="/predict", kind="validation") == 2
    assert value(client, ERRORS, route="unmatched", kind="client_error") == 1
    assert value(client, ERRORS, kind="server_error") == 0
    assert value(client, REQUESTS, route="/predict", status_class="4xx") == 2

    assert broken_client.post("/predict", json={"trips": [trip()]}).status_code == 500
    assert value(broken_client, ERRORS, route="/predict", kind="server_error") == 1
    assert value(broken_client, REQUESTS, route="/predict", status_class="5xx") == 1


def test_prediction_values_observed(client):
    body = {"trips": [trip(distance=d) for d in (0.5, 3.0, 12.25)]}
    assert client.post("/predict", json=body).json()["predictions"] == [1.0, 6.0, 24.5]

    assert value(client, PREDICTIONS + "_count") == 3
    assert value(client, PREDICTIONS + "_sum") == 31.5
    assert value(client, PREDICTIONS + "_bucket", le="10.0") == 2

    # A rejected request observes nothing.
    client.post("/predict", json={"trips": []})
    assert value(client, PREDICTIONS + "_count") == 3


def test_cancellation_is_not_counted_as_a_server_error():
    import asyncio

    from taxi_mlops.api.metrics import Metrics, MetricsMiddleware

    async def cancelled_app(scope, receive, send):
        raise asyncio.CancelledError

    async def receive():
        return {"type": "http.request"}

    async def send(message):
        pass

    metrics = Metrics()
    middleware = MetricsMiddleware(cancelled_app, metrics=metrics)
    scope = {"type": "http", "method": "GET", "path": "/health"}

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(middleware(scope, receive, send))

    def total(name):
        return sum(
            s.value
            for family in metrics.registry.collect()
            for s in family.samples
            if s.name == name
            and s.labels.get("status_class", s.labels.get("kind"))
            in {"5xx", "server_error"}
        )

    assert total(REQUESTS) == 0
    assert total(ERRORS) == 0


def test_non_finite_predictions_are_not_observed():
    import math

    from taxi_mlops.api.metrics import Metrics

    metrics = Metrics()
    metrics.observe_predictions([5.0, float("nan"), float("inf"), float("-inf"), 7.5])

    count = metrics.registry.get_sample_value(PREDICTIONS + "_count")
    total = metrics.registry.get_sample_value(PREDICTIONS + "_sum")
    assert count == 2
    assert math.isfinite(total)
    assert total == 12.5
