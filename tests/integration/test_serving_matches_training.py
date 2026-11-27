"""Serving must build the same features as training and give the same numbers."""

import math

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.integration

FAKE_SHA = "cd" * 32
TRAINING_ZONES = [10, 20, 30, 40]
UNSEEN_ZONE = 200


def synthetic_training_frame(rows=200, seed=7):
    rng = np.random.default_rng(seed)
    pu = rng.choice(TRAINING_ZONES, size=rows)
    do = rng.choice(TRAINING_ZONES, size=rows)
    distance = rng.uniform(0.2, 20.0, size=rows).round(2)
    duration = 3.0 + 2.5 * distance + (pu == 10) * 1.5 + rng.normal(0, 0.5, rows)
    return pd.DataFrame(
        {
            "PULocationID": pu.astype(str),
            "DOLocationID": do.astype(str),
            "trip_distance": distance,
            "duration": duration,
        }
    )


TRIPS = [
    {"PULocationID": 10, "DOLocationID": 20, "trip_distance": 1.5},
    {"PULocationID": 30, "DOLocationID": 40, "trip_distance": 7.25},
    {"PULocationID": 20, "DOLocationID": 10, "trip_distance": 15.0},
    {"PULocationID": UNSEEN_ZONE, "DOLocationID": 10, "trip_distance": 4.0},
]


def test_serving_matches_training_features(monkeypatch):
    from fastapi.testclient import TestClient
    from taxi_mlops.api.app import create_app

    from taxi_mlops import model, pipeline

    frame = synthetic_training_frame()
    fitted = pipeline.fit_and_score(frame.iloc[:150], frame.iloc[150:])["pipeline"]

    monkeypatch.setattr(model, "load_production_model", lambda: (fitted, FAKE_SHA))
    monkeypatch.setattr(
        model,
        "read_lock",
        lambda: {
            "model_name": "m",
            "alias": "a",
            "version": "3",
            "sha256": FAKE_SHA,
        },
    )

    with TestClient(create_app()) as client:
        response = client.post("/predict", json={"trips": TRIPS})

    assert response.status_code == 200
    served = response.json()["predictions"]
    expected = model._predict_values(fitted, pd.DataFrame(TRIPS))
    assert len(served) == len(TRIPS)
    assert served == pytest.approx(expected, abs=1e-6)
    # The trip in a zone never seen in training still gets a finite number.
    assert math.isfinite(served[-1])
