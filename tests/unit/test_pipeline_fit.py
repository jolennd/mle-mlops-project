"""R13: transforms are fitted on training rows only."""

import numpy as np
import pandas as pd


def _frame(rng, n, zones, scale=1.0):
    return pd.DataFrame(
        {
            "PULocationID": rng.choice(zones, n),
            "DOLocationID": rng.choice(zones, n),
            "trip_distance": rng.uniform(0.5, 10, n) * scale,
            "duration": rng.uniform(1, 60, n),
        }
    )


def test_transforms_fit_on_training_rows_only():
    from taxi_mlops.pipeline import fit_and_score

    rng = np.random.default_rng(0)
    train = _frame(rng, 200, ["1", "2", "3", "4"])
    valid = _frame(rng, 50, ["1", "2", "3"])

    valid_mod = valid.copy()
    valid_mod["trip_distance"] = valid_mod["trip_distance"] * 100
    valid_mod.loc[valid_mod.index[0], "PULocationID"] = "999"

    a = fit_and_score(train, valid)["pipeline"]
    b = fit_and_score(train, valid_mod)["pipeline"]

    dv_a, lr_a = a.steps[0][1], a.steps[-1][1]
    dv_b, lr_b = b.steps[0][1], b.steps[-1][1]
    assert list(dv_a.feature_names_) == list(dv_b.feature_names_)
    np.testing.assert_allclose(lr_a.coef_, lr_b.coef_)
    np.testing.assert_allclose(lr_a.intercept_, lr_b.intercept_)
    assert not any("999" in n for n in dv_b.feature_names_)
