"""Split, fit and score the duration model."""

import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline

from taxi_mlops.data import TARGET
from taxi_mlops.features import to_records


def split_random(
    df: pd.DataFrame, seed: int = 42, test_size: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random train/validation split."""
    train, valid = train_test_split(df, random_state=seed, test_size=test_size)
    return train, valid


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
