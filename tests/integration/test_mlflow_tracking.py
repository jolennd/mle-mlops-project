"""R14: a run logs its params, metrics and model, and registers it by alias."""

import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient

pytestmark = pytest.mark.integration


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


def test_run_logs_params_metrics_model(tmp_path, monkeypatch):
    from taxi_mlops import config
    from taxi_mlops.model import log_and_register, train_model

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.chdir(tmp_path)
    pipeline, metrics = train_model(make_frame(60, 0), make_frame(20, 1))
    params = {"split_cutoff": "2024-01-25", "model": "linear"}

    version = log_and_register(pipeline, metrics, params)

    client = MlflowClient(uri)
    mv = client.get_model_version(config.MODEL_REGISTRY_NAME, version)
    run = client.get_run(mv.run_id)
    assert run.data.params["split_cutoff"] == "2024-01-25"
    assert run.data.params["model"] == "linear"
    assert run.data.metrics["rmse"] == pytest.approx(metrics["rmse"])
    alias = client.get_model_version_by_alias(
        config.MODEL_REGISTRY_NAME, config.MODEL_ALIAS
    )
    assert str(alias.version) == str(version)
