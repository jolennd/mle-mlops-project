"""Load and clean the raw taxi trip data."""

from pathlib import Path

import pandas as pd

KEY_COLUMNS = ["PULocationID", "DOLocationID", "trip_distance"]
TARGET = "duration"


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read a raw parquet file; raise FileNotFoundError if it is absent."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"raw data file not found: {path}")
    return pd.read_parquet(path)


PICKUP = "lpep_pickup_datetime"


def clean(df: pd.DataFrame, keep_pickup: bool = False) -> pd.DataFrame:
    """Add duration in minutes, filter outliers, cast ids to str. Input is not changed.

    With keep_pickup=True the pickup timestamp is kept as an extra column
    (needed for time splits); the default output is unchanged.
    """
    out = df.copy()
    out[TARGET] = (
        out["lpep_dropoff_datetime"] - out["lpep_pickup_datetime"]
    ).dt.total_seconds() / 60
    out = out[out[TARGET].between(1, 60) & out["trip_distance"].between(0.1, 100)]
    out = out.astype({"PULocationID": str, "DOLocationID": str})
    columns = KEY_COLUMNS + [TARGET] + ([PICKUP] if keep_pickup else [])
    return out[columns]
