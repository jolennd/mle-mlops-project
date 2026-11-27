"""Unit tests for taxi_mlops.features."""

import pandas as pd


def test_to_records_only_feature_columns():
    from taxi_mlops.features import to_records

    df = pd.DataFrame(
        {
            "PULocationID": ["1", "2"],
            "DOLocationID": ["3", "4"],
            "trip_distance": [1.5, 2.5],
            "duration": [10.0, 20.0],
        }
    )

    records = to_records(df)

    assert isinstance(records, list)
    assert records == [
        {"PULocationID": "1", "DOLocationID": "3", "trip_distance": 1.5},
        {"PULocationID": "2", "DOLocationID": "4", "trip_distance": 2.5},
    ]
    assert all("duration" not in r for r in records)
