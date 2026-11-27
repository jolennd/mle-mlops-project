"""R12: the training-mean baseline RMSE is locked and the model RMSE is compared with it."""

import json

import pandas as pd
import pytest

from taxi_mlops import config


def _frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.DataFrame({"duration": [10.0, 20.0, 30.0]})
    valid = pd.DataFrame({"duration": [10.0, 30.0]})
    return train, valid


def test_mean_baseline_rmse_is_training_mean_on_valid_rows():
    from taxi_mlops import baseline

    train, valid = _frames()
    # constant 20 against 10 and 30 gives an RMSE of 10
    assert baseline.mean_baseline_rmse(train, valid) == pytest.approx(10.0)


def test_lock_file_shape_and_path():
    from taxi_mlops import baseline

    assert config.BASELINE_LOCK_PATH.parts[-3:] == (
        "reports",
        "results",
        "baseline_lock.json",
    )
    train, valid = _frames()
    lock = baseline.build_lock(train, valid)
    assert set(lock) >= {"metric", "baseline_rmse", "rows_train", "rows_valid"}
    assert lock["metric"] == "rmse_minutes"
    assert lock["baseline_rmse"] == pytest.approx(10.0)
    assert lock["rows_train"] == 3 and lock["rows_valid"] == 2


def test_model_rmse_is_compared_with_the_lock(tmp_path):
    from taxi_mlops import baseline

    path = tmp_path / "baseline_lock.json"
    path.write_text(json.dumps({"metric": "rmse_minutes", "baseline_rmse": 9.0}))
    lock = baseline.read_baseline_lock(path)
    better = baseline.compare(5.0, lock)
    worse = baseline.compare(9.5, lock)
    assert better["beats_baseline"] is True
    assert better["baseline_rmse"] == pytest.approx(9.0)
    assert better["improvement"] == pytest.approx(4.0)
    assert worse["beats_baseline"] is False


def test_missing_lock_is_reported(tmp_path):
    from taxi_mlops import baseline

    with pytest.raises(FileNotFoundError):
        baseline.read_baseline_lock(tmp_path / "absent.json")


@pytest.mark.data
@pytest.mark.model
def test_lock_holds_mean_baseline_rmse():
    """The committed value equals the one recomputed from the January file."""
    from taxi_mlops import baseline, data
    from taxi_mlops.pipeline import split_time

    cleaned = data.clean(data.load_raw(config.RAW_DATA_PATH), keep_pickup=True)
    train, valid = split_time(cleaned, config.SPLIT_CUTOFF, config.EMBARGO_MINUTES)
    lock = baseline.read_baseline_lock()
    assert lock["baseline_rmse"] == pytest.approx(
        baseline.mean_baseline_rmse(train, valid), rel=0, abs=1e-9
    )
    assert lock["rows_train"] == len(train)
    assert lock["rows_valid"] == len(valid)


def test_baseline_lock_records_provenance():
    """The committed lock names its data file hash, cutoff, embargo and sampling."""
    from taxi_mlops import baseline

    hashes = json.loads(config.DATA_HASHES_PATH.read_text())
    lock = baseline.read_baseline_lock()
    assert lock["data_sha256"] == hashes[config.PARTITIONS[0]]["sha256"]
    assert lock["cutoff"] == config.SPLIT_CUTOFF
    assert lock["embargo_minutes"] == config.EMBARGO_MINUTES
    note = lock["sampling"].lower()
    assert "all" in note and "no sample" in note and "no seed" in note
