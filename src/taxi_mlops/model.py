"""Train, save, register and load the duration model."""

import json
from pathlib import Path

import mlflow
import pandas as pd
import skops.io as sio
from mlflow import MlflowClient
from sklearn.pipeline import Pipeline

from taxi_mlops import config, verify_model
from taxi_mlops.pipeline import fit_and_score
from taxi_mlops.verify_model import ModelVerificationError


def train_model(
    train_df: pd.DataFrame, valid_df: pd.DataFrame
) -> tuple[Pipeline, dict]:
    """Fit on train only. Return the pipeline and the validation metrics."""
    result = fit_and_score(train_df, valid_df)
    pipeline = result.pop("pipeline")
    return pipeline, result


def save_model(pipeline: Pipeline) -> Path:
    """Write the pipeline to config.MODEL_PATH in the skops format."""
    path = Path(config.MODEL_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    sio.dump(pipeline, path)
    return path


def log_and_register(pipeline: Pipeline, metrics: dict, params: dict) -> str:
    """Log one run, register the model and point the alias at the new version."""
    tracking_uri = config.require_env("MLFLOW_TRACKING_URI")
    verify_model.check_tracking_uri(tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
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
    MlflowClient(tracking_uri).set_registered_model_alias(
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
        MlflowClient(tracking_uri)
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
