"""Project settings. Everything comes from the environment, with safe local defaults.

No secrets live here. The MLflow tracking URI has no default: it must be set.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"{name} is not set")
    return value


def _get(name: str, default: str) -> str:
    return os.environ.get(name) or default


# Time split (docs/00-project-brief.md, ADR 0001).
SPLIT_CUTOFF = _get("SPLIT_CUTOFF", "2024-01-25 00:00")
LABEL_HORIZON_MINUTES = int(_get("LABEL_HORIZON_MINUTES", "60"))
EMBARGO_MINUTES = int(_get("EMBARGO_MINUTES", "60"))

# Paths. Defaults sit under folders that git ignores.
RAW_DATA_PATH = Path(
    _get("RAW_DATA_PATH", str(REPO_ROOT / "data/raw/green_tripdata_2024-01.parquet"))
)
MODEL_PATH = Path(_get("MODEL_PATH", str(REPO_ROOT / "models/model.skops")))

# Model registry. The tracking URI is read with require_env("MLFLOW_TRACKING_URI").
MODEL_REGISTRY_NAME = _get("MODEL_REGISTRY_NAME", "green-taxi-ride-duration")
MODEL_ALIAS = _get("MODEL_ALIAS", "production")

# The approved model hash lives in this committed file, not in the environment.
MODEL_LOCK_PATH = Path(_get("MODEL_LOCK_PATH", str(REPO_ROOT / "model_lock.json")))
