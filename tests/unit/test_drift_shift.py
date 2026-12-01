"""The synthetic shift used to check that the drift report can see drift.

The shift is artificial and deterministic: trip_distance is scaled up and capped at the
API limit, and a fixed share of pickups moves to the most common reference zone. It is
applied to cleaned trips before the model runs. Nothing here reads data files.
"""

import numpy as np
import pandas as pd
import pytest

from taxi_mlops import drift

ZONES = ["1", "2", "3", "4", "5"]
MIN_DISTANCE, MAX_DISTANCE = 0.1, 100.0


def cleaned(seed: int, rows: int = 2000, zones=None) -> pd.DataFrame:
    """Cleaned trips as data.clean returns them: ids as text plus the duration label."""
    rng = np.random.default_rng(seed)
    pool = zones or ZONES
    return pd.DataFrame(
        {
            "PULocationID": rng.choice(pool, rows),
            "DOLocationID": rng.choice(ZONES, rows),
            "trip_distance": rng.uniform(0.5, 10, rows),
            "duration": rng.uniform(2, 50, rows),
        }
    )


def reference_with_top_zone(top: str = "3", rows: int = 500) -> pd.DataFrame:
    """A reference whose most common pickup zone is clearly `top`."""
    frame = cleaned(1, rows)
    frame.loc[frame.index[: rows // 2], "PULocationID"] = top
    return frame


def test_shift_scales_distance_and_caps_at_the_api_limit():
    current = pd.DataFrame(
        {
            "PULocationID": ["1", "2", "4", "5"],
            "DOLocationID": ["2", "3", "4", "1"],
            "trip_distance": [0.2, 10.0, 70.0, 100.0],
            "duration": [5.0, 20.0, 55.0, 59.0],
        }
    )

    shifted = drift.shift_current(current, reference_with_top_zone())

    # 1.5 times the distance, and 70 and 100 miles end at the 100 mile limit.
    assert shifted["trip_distance"].tolist() == pytest.approx([0.3, 15.0, 100.0, 100.0])
    assert shifted["trip_distance"].between(MIN_DISTANCE, MAX_DISTANCE).all()
    assert all(1 <= int(z) <= 265 for z in shifted["PULocationID"])


def test_shift_remaps_a_fixed_share_of_pickups_and_leaves_dropoffs_alone():
    # No current pickup is in zone 3, so every row that now says "3" was remapped.
    current = cleaned(2, zones=["1", "2", "4", "5"])
    reference = reference_with_top_zone("3")

    shifted = drift.shift_current(current, reference)

    moved = shifted["PULocationID"] == "3"
    assert 0.25 <= moved.mean() <= 0.35
    assert (
        shifted.loc[~moved, "PULocationID"] == current.loc[~moved, "PULocationID"]
    ).all()
    pd.testing.assert_series_equal(shifted["DOLocationID"], current["DOLocationID"])
    pd.testing.assert_series_equal(shifted["duration"], current["duration"])
    assert shifted.index.equals(current.index)


def test_shift_is_deterministic_for_a_seed_and_does_not_change_its_input():
    current = cleaned(3)
    reference = reference_with_top_zone("3")
    before_current, before_reference = current.copy(), reference.copy()

    first = drift.shift_current(current, reference)
    second = drift.shift_current(current, reference)

    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(current, before_current)
    pd.testing.assert_frame_equal(reference, before_reference)
