"""Unit tests for taxi_mlops.model: training and saving."""

import math

import numpy as np
import pandas as pd


def make_frame(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    distance = rng.uniform(0.5, 10, n)
    return pd.DataFrame(
        {
            "PULocationID": rng.integers(1, 6, n).astype(str),
            "DOLocationID": rng.integers(1, 6, n).astype(str),
            "trip_distance": distance,
            "duration": 3 * distance + rng.normal(0, 0.5, n),
        }
    )


def test_train_model_returns_pipeline_and_metrics():
    from taxi_mlops.model import train_model

    train_df, valid_df = make_frame(60, 0), make_frame(20, 1)

    pipeline, metrics = train_model(train_df, valid_df)

    assert math.isfinite(metrics["rmse"])
    assert math.isfinite(metrics["rmse_mean_baseline"])
    records = valid_df[["PULocationID", "DOLocationID", "trip_distance"]].to_dict(
        orient="records"
    )
    assert pipeline.predict(records).shape == (len(valid_df),)


def test_save_model_writes_skops_file(tmp_path, monkeypatch):
    from taxi_mlops.model import save_model, train_model

    from taxi_mlops import config

    target = tmp_path / "nested" / "model.skops"
    monkeypatch.setattr(config, "MODEL_PATH", target)
    pipeline, _ = train_model(make_frame(60, 0), make_frame(20, 1))

    path = save_model(pipeline)

    assert path == target
    assert path.exists()
    assert path.stat().st_size > 0
