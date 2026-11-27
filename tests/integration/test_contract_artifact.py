"""R4: the saved model has a predictable path, a feature schema, a version and metrics."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import skops.io as sio

pytestmark = pytest.mark.integration

ALLOWED_TYPES = {
    "sklearn.pipeline.Pipeline",
    "sklearn.feature_extraction.DictVectorizer",
    "sklearn.linear_model._base.LinearRegression",
    "numpy.dtype",
}


def _frame(n: int, seed: int) -> pd.DataFrame:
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


def test_artifact_round_trips(tmp_path, monkeypatch):
    from taxi_mlops import config, features, model

    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "models" / "model.skops")
    valid = _frame(20, 1)
    pipeline, metrics = model.train_model(_frame(60, 0), valid)

    path = model.save_model(pipeline, metrics)

    assert path == tmp_path / "models" / "model.skops"
    meta_path = model.metadata_path()
    assert meta_path == tmp_path / "models" / "model_metadata.json"
    meta = json.loads(meta_path.read_text())
    assert meta["feature_schema"]["features"] == list(features.FEATURES)
    assert meta["feature_schema"]["target"] == "duration"
    assert isinstance(meta["version"], str) and meta["version"]
    assert meta["metrics"]["rmse"] == pytest.approx(metrics["rmse"])
    assert meta["metrics"]["rmse_mean_baseline"] == pytest.approx(
        metrics["rmse_mean_baseline"]
    )
    assert model.read_artifact_metadata() == meta

    untrusted = set(sio.get_untrusted_types(file=path))
    assert untrusted <= ALLOWED_TYPES
    loaded = sio.load(path, trusted=sorted(untrusted))
    rows = features.to_records(valid)
    assert loaded.predict(rows) == pytest.approx(pipeline.predict(rows))


def test_metadata_never_influences_loading_or_verification():
    import taxi_mlops

    root = Path(taxi_mlops.__file__).parent
    for name in ("verify_model.py",):
        assert "model_metadata.json" not in (root / name).read_text()
    text = (root / "model.py").read_text()
    start = text.index("def load_production_model")
    assert not re.search(r"metadata_path|read_artifact_metadata", text[start:])
