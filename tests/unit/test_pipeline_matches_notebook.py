"""The refactored package must reproduce the notebook's recorded numbers."""

import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests" / "golden" / "notebook_baseline.json"
DEFAULT_RAW = ROOT / "data" / "raw" / "green_tripdata_2024-01.parquet"


def test_golden_file_keys_present():
    golden = json.loads(GOLDEN.read_text())
    needed = {
        "rows_raw",
        "rows_clean",
        "rows_train",
        "rows_valid",
        "rmse_model",
        "rmse_train_mean_baseline",
    }
    assert needed <= set(golden)


@pytest.mark.data
def test_pipeline_matches_golden():
    path = Path(os.environ.get("TAXI_RAW_PARQUET", DEFAULT_RAW))
    if not path.is_file():
        pytest.skip(f"raw parquet not found at {path}; set TAXI_RAW_PARQUET")

    from taxi_mlops.data import clean, load_raw
    from taxi_mlops.pipeline import fit_and_score, split_random

    golden = json.loads(GOLDEN.read_text())
    raw = load_raw(path)
    df = clean(raw)
    train, valid = split_random(df, seed=42, test_size=0.2)
    result = fit_and_score(train, valid)

    assert len(raw) == golden["rows_raw"]
    assert len(df) == golden["rows_clean"]
    assert len(train) == golden["rows_train"]
    assert len(valid) == golden["rows_valid"]
    assert result["rmse"] == pytest.approx(golden["rmse_model"], rel=1e-6)
    assert result["rmse_mean_baseline"] == pytest.approx(
        golden["rmse_train_mean_baseline"], rel=1e-6
    )
