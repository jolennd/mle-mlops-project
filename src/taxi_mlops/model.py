"""Train, save, register and load the duration model."""

import json
from importlib import metadata
from pathlib import Path

import mlflow
import pandas as pd
import skops.io as sio
from mlflow import MlflowClient
from sklearn.pipeline import Pipeline

from taxi_mlops import config, data, features, verify_model
from taxi_mlops.pipeline import (
    fit_and_score,
    score_predictions,
    split_random,
    split_time,
)
from taxi_mlops.verify_model import ModelVerificationError


def train_model(
    train_df: pd.DataFrame, valid_df: pd.DataFrame
) -> tuple[Pipeline, dict]:
    """Fit on train only. Return the pipeline and the validation metrics."""
    result = fit_and_score(train_df, valid_df)
    pipeline = result.pop("pipeline")
    return pipeline, result


def metadata_path() -> Path:
    """The informational metadata file, next to the model file."""
    return Path(config.MODEL_PATH).with_name("model_metadata.json")


def _package_version() -> str:
    try:
        return metadata.version("mle-mlops-project")
    except metadata.PackageNotFoundError:
        return "unknown"


def read_artifact_metadata() -> dict:
    """Read the metadata file. Informational only: it is never used to load a model."""
    return json.loads(metadata_path().read_text())


def save_model(pipeline: Pipeline, metrics: dict | None = None) -> Path:
    """Write the pipeline in the skops format and its metadata file beside it.

    The metadata (feature schema, package version, metrics) is informational.
    Loading and verification never read it.
    """
    path = Path(config.MODEL_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    sio.dump(pipeline, path)
    info = {
        "feature_schema": {"features": list(features.FEATURES), "target": data.TARGET},
        "version": _package_version(),
        "metrics": {
            k: float(v)
            for k, v in (metrics or {}).items()
            if k in ("rmse", "rmse_mean_baseline")
        },
    }
    metadata_path().write_text(json.dumps(info, indent=2) + "\n")
    return path


def log_and_register(pipeline: Pipeline, metrics: dict, params: dict) -> str:
    """Log one run, register the model and point the alias at the new version.

    MLflow's process-wide settings are put back afterwards, also when the run fails.
    """
    tracking_uri = config.require_env("MLFLOW_TRACKING_URI")
    verify_model.check_tracking_uri(tracking_uri)
    with verify_model.mlflow_store(tracking_uri):
        mlflow.set_experiment(config.MODEL_REGISTRY_NAME)
        with mlflow.start_run():
            mlflow.log_params(params)
            mlflow.log_metric("rmse", float(metrics["rmse"]))
            info = mlflow.sklearn.log_model(
                pipeline,
                name="model",
                serialization_format="skops",
                registered_model_name=config.MODEL_REGISTRY_NAME,
            )
        version = str(info.registered_model_version)
        MlflowClient(
            tracking_uri, registry_uri=tracking_uri
        ).set_registered_model_alias(
            config.MODEL_REGISTRY_NAME, config.MODEL_ALIAS, version
        )
    return version


def _model_uri() -> str:
    return f"models:/{config.MODEL_REGISTRY_NAME}@{config.MODEL_ALIAS}"


def write_lock() -> dict:
    """Pin the model behind the alias: write name, alias, version and hash."""
    tracking_uri = config.require_env("MLFLOW_TRACKING_URI")
    local_dir = verify_model.download(_model_uri(), tracking_uri)
    sha = verify_model.model_sha256(local_dir)
    version = (
        MlflowClient(tracking_uri, registry_uri=tracking_uri)
        .get_model_version_by_alias(config.MODEL_REGISTRY_NAME, config.MODEL_ALIAS)
        .version
    )
    lock = {
        "model_name": config.MODEL_REGISTRY_NAME,
        "alias": config.MODEL_ALIAS,
        "version": str(version),
        "sha256": sha,
    }
    path = Path(config.MODEL_LOCK_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lock, indent=2) + "\n")
    return lock


def read_lock() -> dict:
    """Read the pinned model record from the lock file. Never loads a model."""
    lock_path = Path(config.MODEL_LOCK_PATH)
    if not lock_path.is_file():
        raise FileNotFoundError(f"lock file not found: {lock_path.name}")
    try:
        lock = dict(json.loads(lock_path.read_text()))
    except (ValueError, TypeError) as exc:
        raise ValueError("lock file is not valid JSON") from exc
    keys = ("model_name", "alias", "version", "sha256")
    return {k: lock.get(k) for k in keys}


def train_and_register(
    raw_df: pd.DataFrame,
    split: str = "time",
    cutoff: str | None = None,
    embargo_minutes: int | None = None,
    seed: int = 42,
) -> dict:
    """Clean, split, fit, save and register. Never writes the lock file."""
    cleaned = data.clean(raw_df, keep_pickup=True)
    if split == "time":
        train_df, valid_df = split_time(
            cleaned,
            config.SPLIT_CUTOFF if cutoff is None else cutoff,
            config.EMBARGO_MINUTES if embargo_minutes is None else embargo_minutes,
        )
    elif split == "random":
        train_df, valid_df = split_random(cleaned, seed=seed)
    else:
        raise ValueError(f"unknown split: {split}")
    fitted, metrics = train_model(train_df, valid_df)
    save_model(fitted, metrics)
    version = log_and_register(
        fitted,
        metrics,
        {"split": split, "rows_train": len(train_df), "rows_valid": len(valid_df)},
    )
    return {
        "split": split,
        "rows_train": len(train_df),
        "rows_valid": len(valid_df),
        "rmse": metrics["rmse"],
        "rmse_mean_baseline": metrics["rmse_mean_baseline"],
        "version": version,
    }


def _predict_values(loaded, df: pd.DataFrame) -> list[float]:
    typed = df.astype({"PULocationID": str, "DOLocationID": str})
    return [float(v) for v in loaded.predict(features.to_records(typed))]


def predict_batch(df: pd.DataFrame, output: str | Path | None = None) -> pd.DataFrame:
    """Predict with the verified production model. Optionally write CSV or parquet."""
    loaded, sha = load_production_model()
    result = df.copy()
    result["prediction"] = _predict_values(loaded, df)
    result["model_alias"] = config.MODEL_ALIAS
    result["model_sha256"] = sha
    if output is not None:
        out = Path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() == ".csv":
            result.to_csv(out, index=False)
        else:
            result.to_parquet(out, index=False)
    return result


def evaluate_production(raw_df: pd.DataFrame) -> dict:
    """Score the production model on raw labeled rows, next to a mean baseline."""
    cleaned = data.clean(raw_df)
    loaded, _ = load_production_model()
    scores = score_predictions(cleaned[data.TARGET], _predict_values(loaded, cleaned))
    return {**scores, "rows": len(cleaned)}


def load_production_model():
    """Load the model behind the alias, only if it matches the committed lock."""
    tracking_uri = config.require_env("MLFLOW_TRACKING_URI")
    lock_path = Path(config.MODEL_LOCK_PATH)
    if not lock_path.is_file():
        raise ModelVerificationError(f"Lock file not found: {lock_path.name}")
    try:
        sha = json.loads(lock_path.read_text()).get("sha256")
    except (ValueError, AttributeError) as exc:
        raise ModelVerificationError("Lock file is not valid JSON.") from exc
    if not isinstance(sha, str) or not sha.strip():
        raise ModelVerificationError("Lock file has no sha256.")
    return verify_model.verify_then_load(
        _model_uri(), expected_sha256=sha, tracking_uri=tracking_uri
    )
