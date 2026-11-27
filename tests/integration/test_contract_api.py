"""API contract: request and response schemas, 422 on invalid input, refusal to start."""

import math

import pytest

pytestmark = pytest.mark.integration

FAKE_SHA = "ab" * 32
FAKE_VERSION = "7"


class FakeModel:
    """Predicts twice the trip distance, one float per record."""

    def predict(self, records):
        return [2.0 * float(r["trip_distance"]) for r in records]


def trip(pu=1, do=2, distance=1.5):
    return {"PULocationID": pu, "DOLocationID": do, "trip_distance": distance}


@pytest.fixture
def client(monkeypatch):
    from fastapi.testclient import TestClient
    from taxi_mlops.api.app import create_app

    from taxi_mlops import model

    monkeypatch.setattr(model, "load_production_model", lambda: (FakeModel(), FAKE_SHA))
    monkeypatch.setattr(
        model,
        "read_lock",
        lambda: {
            "model_name": "m",
            "alias": "a",
            "version": FAKE_VERSION,
            "sha256": FAKE_SHA,
        },
    )
    with TestClient(create_app()) as test_client:
        yield test_client


def test_valid_request_returns_prediction(client):
    distances = [0.5, 3.0, 12.25]
    body = {"trips": [trip(distance=d) for d in distances]}

    response = client.post("/predict", json=body)

    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert len(predictions) == len(distances)
    assert all(isinstance(p, float) and math.isfinite(p) for p in predictions)
    assert predictions == [2.0 * d for d in distances]


INVALID_BODIES = {
    "zone_pu_zero": {"trips": [trip(pu=0)]},
    "zone_pu_266": {"trips": [trip(pu=266)]},
    "zone_do_zero": {"trips": [trip(do=0)]},
    "zone_do_266": {"trips": [trip(do=266)]},
    "distance_below_min": {"trips": [trip(distance=0.09)]},
    "distance_above_max": {"trips": [trip(distance=100.01)]},
    "distance_negative": {"trips": [trip(distance=-1.0)]},
    "missing_field": {
        "trips": [{"PULocationID": 1, "DOLocationID": 2}],
    },
    "wrong_type": {"trips": [trip(distance="far")]},
    "trips_key_missing": {},
    "trips_empty": {"trips": []},
}


@pytest.mark.parametrize("case", sorted(INVALID_BODIES))
def test_invalid_input_returns_422(client, case):
    response = client.post("/predict", json=INVALID_BODIES[case])

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("pu", "do", "distance"),
    [(1, 1, 0.1), (265, 265, 100.0), (1, 265, 0.1), (265, 1, 100.0)],
)
def test_boundary_values_accepted(client, pu, do, distance):
    response = client.post("/predict", json={"trips": [trip(pu, do, distance)]})

    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 1


@pytest.mark.parametrize(
    ("count", "status"), [(1, 200), (1000, 200), (1001, 422), (0, 422)]
)
def test_batch_cap(client, count, status):
    response = client.post("/predict", json={"trips": [trip()] * count})

    assert response.status_code == status


def test_response_names_model(client):
    from taxi_mlops import config

    response = client.post("/predict", json={"trips": [trip()]})

    body = response.json()
    assert body["model_alias"] == config.MODEL_ALIAS
    assert body["model_version"] == FAKE_VERSION
    assert body["model_sha256"] == FAKE_SHA


def test_startup_raises_when_verification_fails(monkeypatch):
    from fastapi.testclient import TestClient
    from taxi_mlops.api.app import create_app

    from taxi_mlops import model
    from taxi_mlops.verify_model import ModelVerificationError

    def refuse():
        raise ModelVerificationError("hash mismatch")

    monkeypatch.setattr(model, "load_production_model", refuse)

    with pytest.raises(ModelVerificationError), TestClient(create_app()):
        pass


def test_health_answers(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert isinstance(response.json(), dict)


def test_openapi_states_historical_replay(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200
    spec = response.json()
    text = (
        str(spec.get("info", {}).get("description", ""))
        + " "
        + str(spec.get("description", ""))
    ).lower()
    assert "completed trips" in text
    assert "taximeter" in text
    assert "during the trip" in text
    assert "not a pickup-time estimator" in text or "pickup-time" in text
    assert "never" in text and "exposed" in text
    assert "laptop" in text

    middleware_names = [m.cls.__name__ for m in client.app.user_middleware]
    assert not any("cors" in name.lower() for name in middleware_names)
    assert not spec.get("components", {}).get("securitySchemes")


def test_readme_states_scope_and_local_only():
    from pathlib import Path

    readme = Path(__file__).resolve().parents[2] / "README.md"
    text = readme.read_text().lower()

    assert "completed trips" in text
    assert "taximeter" in text
    assert "never" in text and "exposed" in text
