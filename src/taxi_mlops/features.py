"""Feature construction shared by training and serving."""

import pandas as pd

FEATURES = ["PULocationID", "DOLocationID", "trip_distance"]


def to_records(df: pd.DataFrame) -> list[dict]:
    """Return one feature dict per row, feature columns only."""
    return df[FEATURES].to_dict(orient="records")
