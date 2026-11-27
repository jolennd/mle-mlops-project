"""score_predictions: rmse of the predictions and of a constant-mean baseline."""

import math

import numpy as np
import pandas as pd


def test_score_predictions_rmse_and_mean_baseline():
    from taxi_mlops import pipeline

    target = pd.Series([1.0, 2.0, 3.0, 4.0], index=[10, 11, 12, 13])
    predictions = np.array([1.0, 2.0, 3.0, 6.0])

    result = pipeline.score_predictions(target, predictions)

    # errors 0, 0, 0, 2 -> mean square 1 -> rmse 1.0
    # mean 2.5 -> deviations -1.5, -0.5, 0.5, 1.5 -> mean square 1.25
    assert set(result) == {"rmse", "rmse_mean_baseline"}
    assert result["rmse"] == math.sqrt(1.0)
    assert math.isclose(result["rmse_mean_baseline"], math.sqrt(1.25))
    assert isinstance(result["rmse"], float)
    assert isinstance(result["rmse_mean_baseline"], float)
