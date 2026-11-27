"""The label: trip duration in minutes. The horizon comes from config."""

import pandas as pd

from taxi_mlops.config import LABEL_HORIZON_MINUTES

__all__ = ["LABEL_HORIZON_MINUTES", "duration_minutes"]


def duration_minutes(df: pd.DataFrame) -> pd.Series:
    """Dropoff time minus pickup time, in minutes. Input is not changed."""
    delta = df["lpep_dropoff_datetime"] - df["lpep_pickup_datetime"]
    return delta.dt.total_seconds() / 60
