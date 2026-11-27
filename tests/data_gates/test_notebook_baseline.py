"""Characterization test: the original notebook logic must reproduce the golden numbers."""

import hashlib
import json
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests" / "golden" / "notebook_baseline.json"
DEFAULT_RAW = ROOT / "data" / "raw" / "green_tripdata_2024-01.parquet"


def test_reference_rmse_and_row_counts_recorded():
    import numpy as np
    import pandas as pd
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import root_mean_squared_error
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline

    golden = json.loads(GOLDEN.read_text())
    path = Path(os.environ.get("TAXI_RAW_PARQUET", DEFAULT_RAW))
    if not path.is_file():
        pytest.skip(f"raw parquet not found at {path}; set TAXI_RAW_PARQUET")

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == golden["sha256"], "raw data file differs from the recorded hash"

    # Reference logic copied from the notebook, deliberately inline and unrefactored.
    df = pd.read_parquet(path)
    rows_raw = len(df)
    df["duration"] = df.lpep_dropoff_datetime - df.lpep_pickup_datetime
    df["duration"] = df["duration"].dt.total_seconds() / 60
    df = df[(df.duration >= 1) & (df.duration <= 60)]
    df = df[df["trip_distance"].between(0.1, 100)]
    df = df.copy()
    df[["PULocationID", "DOLocationID"]] = df[["PULocationID", "DOLocationID"]].astype(
        str
    )
    rows_clean = len(df)

    features = ["PULocationID", "DOLocationID", "trip_distance"]
    df_train, df_valid = train_test_split(df, random_state=42, test_size=0.2)
    X_train = df_train[features]
    X_valid = df_valid[features]
    y_train = df_train["duration"].values
    y_valid = df_valid["duration"].values

    model = make_pipeline(DictVectorizer(), LinearRegression())
    model.fit(X_train.to_dict(orient="records"), y_train)
    pred = model.predict(X_valid.to_dict(orient="records"))

    assert rows_raw == golden["rows_raw"]
    assert rows_clean == golden["rows_clean"]
    assert len(df_train) == golden["rows_train"]
    assert len(df_valid) == golden["rows_valid"]
    assert root_mean_squared_error(y_valid, pred) == pytest.approx(
        golden["rmse_model"], rel=1e-6
    )
    baseline = np.full(len(y_valid), y_train.mean())
    assert root_mean_squared_error(y_valid, baseline) == pytest.approx(
        golden["rmse_train_mean_baseline"], rel=1e-6
    )
    assert y_train.mean() == pytest.approx(golden["train_mean_duration"], rel=1e-6)
