"""The training-mean baseline: compute it, lock it in a file, compare with it."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error

from taxi_mlops import config, data
from taxi_mlops.pipeline import split_time

METRIC = "rmse_minutes"


def mean_baseline_rmse(train_df: pd.DataFrame, valid_df: pd.DataFrame) -> float:
    """RMSE of predicting the training mean duration for every validation row."""
    constant = np.full(len(valid_df), train_df[data.TARGET].mean())
    return float(root_mean_squared_error(valid_df[data.TARGET], constant))


def build_lock(train_df: pd.DataFrame, valid_df: pd.DataFrame) -> dict:
    return {
        "metric": METRIC,
        "baseline_rmse": mean_baseline_rmse(train_df, valid_df),
        "rows_train": len(train_df),
        "rows_valid": len(valid_df),
    }


def provenance() -> dict:
    """Where the baseline came from: data hash, split settings and sampling."""
    hashes = json.loads(Path(config.DATA_HASHES_PATH).read_text())
    return {
        "data_sha256": hashes[config.PARTITIONS[0]]["sha256"],
        "cutoff": config.SPLIT_CUTOFF,
        "embargo_minutes": config.EMBARGO_MINUTES,
        "sampling": "The model trains on all rows: no sample and no seed.",
    }


def read_baseline_lock(path: str | Path | None = None) -> dict:
    lock_path = Path(config.BASELINE_LOCK_PATH if path is None else path)
    if not lock_path.is_file():
        raise FileNotFoundError(f"baseline lock not found: {lock_path.name}")
    return dict(json.loads(lock_path.read_text()))


def compare(model_rmse: float, lock: dict) -> dict:
    """Compare a model RMSE with the locked baseline RMSE."""
    base = float(lock["baseline_rmse"])
    return {
        "model_rmse": float(model_rmse),
        "baseline_rmse": base,
        "improvement": base - float(model_rmse),
        "beats_baseline": float(model_rmse) < base,
    }


def _finite_number(value) -> float | None:
    """The value as a float if it is a real, finite number (not a bool); else None."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def gate(metrics: dict, lock: dict) -> dict:
    """Quality gate: pass only if the model RMSE is below the locked baseline RMSE.

    Fails closed: a missing or bad model RMSE, or a locked baseline that is missing
    or not above zero, is a fail. The RMSE the run measured for its own mean
    baseline is not used.
    """
    model_rmse = _finite_number(metrics.get("rmse"))
    base = _finite_number(lock.get("baseline_rmse"))
    if model_rmse is None:
        reason = "model rmse is missing or not a finite number"
    elif base is None or base <= 0:
        reason = "locked baseline rmse is missing or not above zero"
    else:
        outcome = compare(model_rmse, lock)
        reason = (
            "model rmse is below the baseline"
            if outcome["beats_baseline"]
            else "model rmse is not below the baseline"
        )
        return {**outcome, "passed": outcome["beats_baseline"], "reason": reason}
    return {
        "passed": False,
        "model_rmse": model_rmse,
        "baseline_rmse": base,
        "improvement": None,
        "reason": reason,
    }


def write_baseline_lock(path: str | Path | None = None) -> dict:
    """Compute the baseline on the configured raw file and write the lock file."""
    cleaned = data.clean(data.load_raw(config.RAW_DATA_PATH), keep_pickup=True)
    train_df, valid_df = split_time(
        cleaned, config.SPLIT_CUTOFF, config.EMBARGO_MINUTES
    )
    lock = {**build_lock(train_df, valid_df), **provenance()}
    target = Path(config.BASELINE_LOCK_PATH if path is None else path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(lock, indent=2) + "\n")
    return lock


def main(argv: list[str] | None = None) -> int:
    print(json.dumps(write_baseline_lock(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
