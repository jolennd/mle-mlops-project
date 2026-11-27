"""Split, fit and score the duration model."""

import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline

from taxi_mlops import config
from taxi_mlops.data import PICKUP, TARGET
from taxi_mlops.features import to_records

# Label horizon from the brief: the label (trip duration) can reach 60 minutes
# after pickup, so the embargo before the cutoff must be at least this long.
LABEL_HORIZON_MINUTES = config.LABEL_HORIZON_MINUTES


def split_random(
    df: pd.DataFrame, seed: int = 42, test_size: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random train/validation split."""
    train, valid = train_test_split(df, random_state=seed, test_size=test_size)
    return train, valid


def split_time(
    df: pd.DataFrame,
    cutoff: pd.Timestamp | str,
    embargo_minutes: int = LABEL_HORIZON_MINUTES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Temporal split on the pickup column with an embargo before the cutoff.

    train: pickup < cutoff - embargo; valid: pickup >= cutoff. Rows in between
    are dropped so no training label overlaps the validation period.
    """
    if embargo_minutes < LABEL_HORIZON_MINUTES:
        raise ValueError(
            f"embargo_minutes={embargo_minutes} is below the label horizon "
            f"of {LABEL_HORIZON_MINUTES} minutes"
        )
    cutoff = pd.Timestamp(cutoff)
    train_end = cutoff - pd.Timedelta(minutes=embargo_minutes)
    train = df[df[PICKUP] < train_end]
    valid = df[df[PICKUP] >= cutoff]
    if train.empty or valid.empty:
        raise ValueError(
            f"time split at {cutoff} with embargo {embargo_minutes} min "
            f"left train={len(train)} rows, valid={len(valid)} rows"
        )
    return train, valid


def score_predictions(target: pd.Series, predictions) -> dict:
    """Return rmse of the predictions and of a constant baseline (the target mean)."""
    y = np.asarray(target, dtype=float)
    pred = np.asarray(predictions, dtype=float)
    baseline = np.full(len(y), y.mean())
    return {
        "rmse": float(root_mean_squared_error(y, pred)),
        "rmse_mean_baseline": float(root_mean_squared_error(y, baseline)),
    }


def fit_and_score(train_df: pd.DataFrame, valid_df: pd.DataFrame) -> dict:
    """Fit on train only; return validation rmse, mean-baseline rmse and the pipeline."""
    pipeline: Pipeline = make_pipeline(DictVectorizer(), LinearRegression())
    pipeline.fit(to_records(train_df), train_df[TARGET])
    y_valid = valid_df[TARGET]
    pred = pipeline.predict(to_records(valid_df))
    baseline = np.full(len(valid_df), train_df[TARGET].mean())
    return {
        "rmse": float(root_mean_squared_error(y_valid, pred)),
        "rmse_mean_baseline": float(root_mean_squared_error(y_valid, baseline)),
        "pipeline": pipeline,
    }
