"""Unit tests for taxi_mlops.pipeline.split_time on synthetic frames."""

import numpy as np
import pandas as pd
import pytest

CUTOFF = pd.Timestamp("2024-01-10 00:00:00")


def _frame(offsets_min):
    """Cleaned-style frame; pickups are CUTOFF plus each offset in minutes."""
    n = len(offsets_min)
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "PULocationID": [str(1 + i % 5) for i in range(n)],
            "DOLocationID": [str(2 + i % 7) for i in range(n)],
            "trip_distance": rng.uniform(0.5, 10, n),
            "duration": rng.uniform(1, 60, n),
            "lpep_pickup_datetime": [
                CUTOFF + pd.Timedelta(minutes=m) for m in offsets_min
            ],
        }
    )


def test_split_is_temporal():
    from taxi_mlops.pipeline import split_time

    df = _frame([-600, -300, -120, -90, 0, 15, 240, 1000])

    train, valid = split_time(df, CUTOFF)

    assert len(train) > 0 and len(valid) > 0
    assert train["lpep_pickup_datetime"].max() < valid["lpep_pickup_datetime"].min()
    assert (valid["lpep_pickup_datetime"] >= CUTOFF).all()
    assert "lpep_pickup_datetime" in train.columns
    assert "lpep_pickup_datetime" in valid.columns


def test_embargo_covers_label_horizon():
    from taxi_mlops.pipeline import split_time

    # -61 in train; -60 exactly at the embargo edge (dropped); -30 inside
    # the embargo (dropped); 0 and 10 in valid.
    df = _frame([-120, -61, -60, -30, 0, 10])

    train, valid = split_time(df, CUTOFF, embargo_minutes=60)

    gap = CUTOFF - train["lpep_pickup_datetime"].max()
    assert gap >= pd.Timedelta(minutes=60)
    kept = set(train["lpep_pickup_datetime"]) | set(valid["lpep_pickup_datetime"])
    assert CUTOFF - pd.Timedelta(minutes=30) not in kept
    assert CUTOFF - pd.Timedelta(minutes=60) not in kept
    assert CUTOFF - pd.Timedelta(minutes=61) in set(train["lpep_pickup_datetime"])
    assert len(train) == 2
    assert len(valid) == 2


def test_split_time_empty_side_raises():
    from taxi_mlops.pipeline import split_time

    only_valid = _frame([0, 5, 10])
    with pytest.raises(ValueError):
        split_time(only_valid, CUTOFF)

    only_train = _frame([-500, -300, -100])
    with pytest.raises(ValueError):
        split_time(only_train, CUTOFF)

    # everything falls inside the embargo or after: train is empty
    in_embargo = _frame([-50, -10, 5])
    with pytest.raises(ValueError):
        split_time(in_embargo, CUTOFF.isoformat())


@pytest.mark.parametrize("embargo_minutes", [0, 30, 59])
def test_split_time_rejects_embargo_below_label_horizon(embargo_minutes):
    """R9: the embargo must be at least the 60 minute label horizon."""
    from taxi_mlops.pipeline import split_time

    df = _frame([-600, -300, -120, -90, 0, 15, 240, 1000])
    with pytest.raises(ValueError, match="(?i)embargo|horizon"):
        split_time(df, CUTOFF, embargo_minutes=embargo_minutes)


@pytest.mark.parametrize("embargo_minutes", [60, 90])
def test_split_time_accepts_embargo_at_or_above_label_horizon(embargo_minutes):
    from taxi_mlops.pipeline import split_time

    df = _frame([-600, -300, -120, -90, 0, 15, 240, 1000])
    train, valid = split_time(df, CUTOFF, embargo_minutes=embargo_minutes)
    assert len(train) > 0 and len(valid) > 0


def test_fit_and_score_ignores_pickup_column():
    from taxi_mlops.pipeline import fit_and_score, split_time

    offsets = list(range(-600, -60, 10)) + list(range(0, 300, 10))
    df = _frame(offsets)

    train, valid = split_time(df, CUTOFF)
    with_pickup = fit_and_score(train, valid)

    no_pickup = fit_and_score(
        train.drop(columns=["lpep_pickup_datetime"]),
        valid.drop(columns=["lpep_pickup_datetime"]),
    )

    assert with_pickup["rmse"] == pytest.approx(no_pickup["rmse"])
    assert with_pickup["rmse_mean_baseline"] == pytest.approx(
        no_pickup["rmse_mean_baseline"]
    )
    vocab = with_pickup["pipeline"][0].feature_names_
    assert not any("lpep_pickup_datetime" in name for name in vocab)
