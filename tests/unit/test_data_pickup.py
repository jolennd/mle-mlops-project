"""Unit tests for taxi_mlops.data.clean with keep_pickup."""

import pandas as pd

T0 = pd.Timestamp("2024-01-01 08:00:00")


def test_clean_keep_pickup_adds_column():
    from taxi_mlops.data import clean

    raw = pd.DataFrame(
        {
            "lpep_pickup_datetime": [
                T0,
                T0 + pd.Timedelta(minutes=5),
                T0 + pd.Timedelta(minutes=10),
            ],
            "lpep_dropoff_datetime": [
                T0 + pd.Timedelta(minutes=10),  # 10 min, kept
                T0 + pd.Timedelta(minutes=5, seconds=30),  # 30 s, dropped
                T0 + pd.Timedelta(minutes=30),  # 20 min, kept
            ],
            "trip_distance": [2.0, 2.0, 3.0],
            "PULocationID": [10, 11, 12],
            "DOLocationID": [20, 21, 22],
            "fare_amount": [10.0, 10.0, 10.0],
        }
    )

    out = clean(raw, keep_pickup=True)

    assert "lpep_pickup_datetime" in out.columns
    assert len(out) == 2
    assert sorted(out["lpep_pickup_datetime"]) == [T0, T0 + pd.Timedelta(minutes=10)]
    default = clean(raw)
    assert "lpep_pickup_datetime" not in default.columns
