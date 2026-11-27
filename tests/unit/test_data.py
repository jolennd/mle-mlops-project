"""Unit tests for taxi_mlops.data on synthetic frames."""

import pandas as pd
import pytest

COLUMNS = ["PULocationID", "DOLocationID", "trip_distance", "duration"]
T0 = pd.Timestamp("2024-01-01 08:00:00")


def _raw(rows):
    """Build a raw frame from (minutes, miles, pu, do) tuples."""
    return pd.DataFrame(
        {
            "lpep_pickup_datetime": [T0 for _ in rows],
            "lpep_dropoff_datetime": [T0 + pd.Timedelta(minutes=r[0]) for r in rows],
            "trip_distance": [r[1] for r in rows],
            "PULocationID": [r[2] for r in rows],
            "DOLocationID": [r[3] for r in rows],
            "fare_amount": [10.0 for _ in rows],
        }
    )


def test_load_raw_missing_file_raises(tmp_path):
    from taxi_mlops.data import load_raw

    with pytest.raises(FileNotFoundError):
        load_raw(tmp_path / "does_not_exist.parquet")


def test_clean_bounds_inclusive_and_columns():
    from taxi_mlops.data import clean

    rows = [
        (1, 1.0, 10, 20),  # duration at lower edge, kept
        (60, 1.0, 11, 21),  # duration at upper edge, kept
        (10, 0.1, 12, 22),  # distance at lower edge, kept
        (10, 100.0, 13, 23),  # distance at upper edge, kept
        (0.9, 1.0, 14, 24),  # too short, dropped
        (60.5, 1.0, 15, 25),  # too long, dropped
        (10, 0.05, 16, 26),  # distance too small, dropped
        (10, 100.5, 17, 27),  # distance too large, dropped
    ]
    raw = _raw(rows)
    before = raw.copy(deep=True)

    out = clean(raw)

    assert list(out.columns) == COLUMNS
    assert sorted(out["PULocationID"]) == ["10", "11", "12", "13"]
    assert all(isinstance(v, str) for v in out["PULocationID"])
    assert all(isinstance(v, str) for v in out["DOLocationID"])
    by_pu = out.set_index("PULocationID")
    assert by_pu.loc["10", "duration"] == pytest.approx(1.0)
    assert by_pu.loc["11", "duration"] == pytest.approx(60.0)
    assert by_pu.loc["12", "trip_distance"] == pytest.approx(0.1)
    assert by_pu.loc["13", "trip_distance"] == pytest.approx(100.0)
    pd.testing.assert_frame_equal(raw, before)
