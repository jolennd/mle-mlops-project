"""Package functions behind the command line: train, predict a batch, evaluate."""

import inspect

import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient

pytestmark = pytest.mark.integration


def make_raw(n: int, seed: int) -> pd.DataFrame:
    """Raw-schema trips spread over 2024-01-15 to 2024-01-31."""
    rng = np.random.default_rng(seed)
    distance = rng.uniform(0.5, 10, n)
    pickup = pd.Timestamp("2024-01-15") + pd.to_timedelta(
        rng.integers(0, 16 * 24 * 60, n), unit="min"
    )
    minutes = 3 * distance + rng.normal(0, 0.3, n) + 2
    return pd.DataFrame(
        {
            "lpep_pickup_datetime": pickup,
            "lpep_dropoff_datetime": pickup + pd.to_timedelta(minutes, unit="min"),
            "PULocationID": rng.integers(1, 6, n),
            "DOLocationID": rng.integers(1, 6, n),
            "trip_distance": distance,
        }
    )


def make_clean(n: int, seed: int) -> pd.DataFrame:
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


@pytest.fixture
def store(tmp_path, monkeypatch):
    """Tmp tracking store, tmp model file and tmp lock path."""
    from taxi_mlops import config

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "models" / "model.skops")
    monkeypatch.setattr(config, "MODEL_LOCK_PATH", tmp_path / "model_lock.json")
    return uri


@pytest.fixture
def registered(store):
    """A registered model and a lock written for it."""
    from taxi_mlops import model

    fitted, metrics = model.train_model(make_clean(60, 0), make_clean(20, 1))
    model.log_and_register(fitted, metrics, {"model": "linear"})
    model.write_lock()
    return fitted


def test_train_and_register_time_and_random(store, tmp_path):
    from taxi_mlops import config, data, model

    raw = make_raw(400, 0)
    cleaned_rows = len(data.clean(raw, keep_pickup=True))
    keys = {
        "split",
        "rows_train",
        "rows_valid",
        "rmse",
        "rmse_mean_baseline",
        "version",
    }

    by_random = model.train_and_register(raw, split="random", seed=7)
    by_time = model.train_and_register(raw, split="time")

    assert set(by_random) == keys
    assert set(by_time) == keys
    assert by_random["split"] == "random"
    assert by_time["split"] == "time"
    assert by_random["rows_train"] + by_random["rows_valid"] == cleaned_rows
    assert by_time["rows_train"] + by_time["rows_valid"] <= cleaned_rows
    assert by_time["rows_train"] > 0 and by_time["rows_valid"] > 0
    assert isinstance(by_random["rmse"], float)
    assert isinstance(by_time["rmse_mean_baseline"], float)
    assert str(by_time["version"]) != str(by_random["version"])

    alias = MlflowClient(store).get_model_version_by_alias(
        config.MODEL_REGISTRY_NAME, config.MODEL_ALIAS
    )
    assert str(alias.version) == str(by_time["version"])
    assert config.MODEL_PATH.is_file()
    assert not (tmp_path / "model_lock.json").exists()

    with pytest.raises(ValueError):
        model.train_and_register(raw, split="time", cutoff="2030-01-01")


def test_predict_batch_columns_rows_and_output(registered, tmp_path):
    from taxi_mlops import config, model

    banned = ("path", "uri", "version", "alias", "hash", "model")
    names = [n for n in inspect.signature(model.predict_batch).parameters]
    assert [n for n in names if n != "output" and any(b in n for b in banned)] == []

    df = make_clean(8, 5).drop(columns="duration")
    before = df.copy()

    result = model.predict_batch(df)

    pd.testing.assert_frame_equal(df, before)
    assert len(result) == len(df)
    assert {"prediction", "model_alias", "model_sha256"} <= set(result.columns)
    assert list(result.columns[: len(df.columns)]) == list(df.columns)
    assert (result["model_alias"] == config.MODEL_ALIAS).all()
    assert (result["model_sha256"] == model.read_lock()["sha256"]).all()
    records = df.to_dict("records")
    np.testing.assert_allclose(result["prediction"], registered.predict(records))

    csv_out = tmp_path / "out" / "deep" / "preds.csv"
    parquet_out = tmp_path / "out2" / "preds.parquet"
    model.predict_batch(df, output=csv_out)
    model.predict_batch(df, output=parquet_out)
    assert len(pd.read_csv(csv_out)) == len(df)
    assert len(pd.read_parquet(parquet_out)) == len(df)
    assert "prediction" in pd.read_csv(csv_out).columns
    assert "model_sha256" in pd.read_parquet(parquet_out).columns


def test_evaluate_production_returns_rmse_and_baseline(registered):
    from taxi_mlops import data, model, pipeline

    raw = make_raw(120, 3)
    cleaned = data.clean(raw)

    result = model.evaluate_production(raw)

    assert set(result) == {"rmse", "rmse_mean_baseline", "rows"}
    assert result["rows"] == len(cleaned)
    assert result["rmse"] > 0
    expected = pipeline.score_predictions(
        cleaned[data.TARGET], np.asarray(registered.predict(_records(cleaned)))
    )
    assert result["rmse"] == pytest.approx(expected["rmse"])
    assert result["rmse_mean_baseline"] == pytest.approx(expected["rmse_mean_baseline"])


def _records(cleaned: pd.DataFrame) -> list[dict]:
    from taxi_mlops import features

    return features.to_records(cleaned)
