"""Loading the production model: lock file, hash check, refusal."""

import inspect
import json

import numpy as np
import pandas as pd
import pytest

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


RECORDS = [{"PULocationID": "2", "DOLocationID": "3", "trip_distance": 4.2}]


def test_load_production_model_end_to_end(tmp_path, monkeypatch):
    from taxi_mlops.model import (
        load_production_model,
        log_and_register,
        train_model,
        write_lock,
    )

    from taxi_mlops import config

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.chdir(tmp_path)
    lock_path = tmp_path / "model_lock.json"
    monkeypatch.setattr(config, "MODEL_LOCK_PATH", lock_path)
    pipeline, metrics = train_model(make_frame(60, 0), make_frame(20, 1))
    log_and_register(pipeline, metrics, {"model": "linear"})
    write_lock()

    model, sha = load_production_model()

    lock = json.loads(lock_path.read_text())
    assert sha == lock["sha256"]
    assert lock["model_name"] == config.MODEL_REGISTRY_NAME
    assert lock["alias"] == config.MODEL_ALIAS
    np.testing.assert_allclose(model.predict(RECORDS), pipeline.predict(RECORDS))


@pytest.mark.parametrize("case", ["missing", "empty_sha", "wrong_sha"])
def test_load_refuses_untrusted_state(case, tmp_path, monkeypatch):
    from taxi_mlops.model import (
        load_production_model,
        log_and_register,
        train_model,
    )
    from taxi_mlops.verify_model import ModelVerificationError

    from taxi_mlops import config

    assert not inspect.signature(load_production_model).parameters

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.chdir(tmp_path)
    lock_path = tmp_path / "model_lock.json"
    monkeypatch.setattr(config, "MODEL_LOCK_PATH", lock_path)
    pipeline, metrics = train_model(make_frame(60, 0), make_frame(20, 1))
    log_and_register(pipeline, metrics, {"model": "linear"})
    sha = {"empty_sha": "", "wrong_sha": "0" * 64}.get(case)
    if sha is not None:
        lock_path.write_text(
            json.dumps(
                {
                    "model_name": config.MODEL_REGISTRY_NAME,
                    "alias": config.MODEL_ALIAS,
                    "version": "1",
                    "sha256": sha,
                }
            )
        )

    with pytest.raises(ModelVerificationError):
        load_production_model()
