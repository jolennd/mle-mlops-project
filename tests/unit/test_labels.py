"""R8: the label is duration in minutes with a 60 minute horizon."""

import inspect

import pandas as pd
import pytest

from taxi_mlops import config, data


def _raw(minutes: list[float]) -> pd.DataFrame:
    pickup = pd.Timestamp("2024-01-10 08:00")
    return pd.DataFrame(
        {
            "lpep_pickup_datetime": [pickup] * len(minutes),
            "lpep_dropoff_datetime": [
                pickup + pd.Timedelta(minutes=m) for m in minutes
            ],
            "PULocationID": [1] * len(minutes),
            "DOLocationID": [2] * len(minutes),
            "trip_distance": [1.5] * len(minutes),
        }
    )


def test_duration_minutes_and_horizon():
    from taxi_mlops import labels

    out = labels.duration_minutes(_raw([10, 12.5, 90]))
    assert out.tolist() == pytest.approx([10.0, 12.5, 90.0])
    assert labels.LABEL_HORIZON_MINUTES == 60


def test_horizon_comes_from_config_and_is_not_redefined():
    from taxi_mlops import labels

    assert labels.LABEL_HORIZON_MINUTES is config.LABEL_HORIZON_MINUTES
    source = inspect.getsource(labels)
    assert "LABEL_HORIZON_MINUTES =" not in source
    assert "import" in source and "config" in source


def test_clean_keeps_labels_within_the_horizon():
    from taxi_mlops import labels

    cleaned = data.clean(_raw([0.5, 1, 30, 60, 61, 120]))
    assert cleaned[data.TARGET].tolist() == pytest.approx([1.0, 30.0, 60.0])
    assert cleaned[data.TARGET].max() <= labels.LABEL_HORIZON_MINUTES
