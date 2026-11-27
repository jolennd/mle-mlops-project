"""Unit tests for taxi_mlops.pipeline splitting."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def test_split_random_matches_sklearn():
    from taxi_mlops.pipeline import split_random

    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "PULocationID": rng.integers(1, 20, 100).astype(str),
            "DOLocationID": rng.integers(1, 20, 100).astype(str),
            "trip_distance": rng.uniform(0.5, 10, 100),
            "duration": rng.uniform(1, 60, 100),
        }
    )

    train, valid = split_random(df, seed=42, test_size=0.2)
    exp_train, exp_valid = train_test_split(df, random_state=42, test_size=0.2)

    assert len(train) == 80
    assert len(valid) == 20
    pd.testing.assert_frame_equal(train, exp_train)
    pd.testing.assert_frame_equal(valid, exp_valid)
