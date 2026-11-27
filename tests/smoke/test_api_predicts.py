"""Smoke test: the service answers the sample request with finite predictions."""

import json
import math
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

SAMPLE = Path(__file__).resolve().parents[2] / "sample-request.json"
FAKE_SHA = "ef" * 32


class FakeModel:
    def predict(self, records):
        return [1.0 + float(r["trip_distance"]) for r in records]


def test_api_predicts(monkeypatch):
    from fastapi.testclient import TestClient
    from taxi_mlops.api.app import create_app

    from taxi_mlops import model

    if not SAMPLE.is_file():
        pytest.fail("sample-request.json is missing at the repository root")
    body = json.loads(SAMPLE.read_text())

    monkeypatch.setattr(model, "load_production_model", lambda: (FakeModel(), FAKE_SHA))
    monkeypatch.setattr(
        model,
        "read_lock",
        lambda: {"model_name": "m", "alias": "a", "version": "1", "sha256": FAKE_SHA},
    )

    with TestClient(create_app()) as client:
        response = client.post("/predict", json=body)

    assert response.status_code == 200
    result = response.json()
    assert len(result["predictions"]) == len(body["trips"])
    assert all(math.isfinite(p) for p in result["predictions"])
    assert result["model_alias"]
    assert result["model_version"] == "1"
    assert result["model_sha256"] == FAKE_SHA
