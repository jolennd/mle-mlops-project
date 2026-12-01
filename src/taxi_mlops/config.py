"""Project settings. Everything comes from the environment, with safe local defaults.

No secrets live here. The MLflow tracking URI has no default: it must be set.
"""

import os
from pathlib import Path
from urllib.parse import urlsplit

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
# Training-mean baseline RMSE, committed (ADR 0009).
BASELINE_LOCK_PATH = Path(
    _get(
        "BASELINE_LOCK_PATH",
        str(REPO_ROOT / "reports/results/baseline_lock.json"),
    )
)
# Data drift report, written by the drift-report command (HTML).
DRIFT_REPORT_PATH = Path(
    _get(
        "DRIFT_REPORT_PATH",
        str(REPO_ROOT / "reports/monitoring/drift_2024-01_vs_2024-02.html"),
    )
)

# Synthetic drift report, written by drift-shift-demo. A fixed path: git ignores it.
DRIFT_SYNTHETIC_REPORT_PATH = (
    REPO_ROOT / "reports/monitoring/drift_synthetic_shift_2024-01_vs_2024-02.html"
)

# Download settings (docs/02-data-sources.md). The base URL must be https.
OFFICIAL_DOWNLOAD_BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"


def validate_https_url(url: str) -> str:
    """Return the URL if it is https with a host; raise ValueError otherwise."""
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        raise ValueError(f"download base URL must be https with a host, got: {url!r}")
    return url.rstrip("/")


DOWNLOAD_BASE_URL = validate_https_url(
    _get("DOWNLOAD_BASE_URL", OFFICIAL_DOWNLOAD_BASE_URL)
)
DOWNLOAD_FILE_PATTERN = _get(
    "DOWNLOAD_FILE_PATTERN", "green_tripdata_{partition}.parquet"
)
# Training month first, then the month used only as current data for drift monitoring.
PARTITIONS = tuple(_get("PARTITIONS", "2024-01,2024-02").split(","))
STAGING_DIR = Path(_get("STAGING_DIR", str(REPO_ROOT / "data/raw")))
# Recorded SHA-256, MD5 and size per partition, committed (docs/02-data-sources.md).
DATA_HASHES_PATH = Path(_get("DATA_HASHES_PATH", str(REPO_ROOT / "data_hashes.json")))

# Model registry. The tracking URI is read with require_env("MLFLOW_TRACKING_URI").
MODEL_REGISTRY_NAME = _get("MODEL_REGISTRY_NAME", "green-taxi-ride-duration")
MODEL_ALIAS = _get("MODEL_ALIAS", "production")

# The approved model hash lives in this committed file, not in the environment.
MODEL_LOCK_PATH = Path(_get("MODEL_LOCK_PATH", str(REPO_ROOT / "model_lock.json")))

# Prediction service (ADR 0010). Local only: the host must be loopback.
LOOPBACK_HOSTS = ("127.0.0.1", "::1")


def validate_loopback_host(host: str) -> str:
    """Return the host if it is the literal 127.0.0.1 or ::1; raise ValueError otherwise."""
    if host not in LOOPBACK_HOSTS:
        raise ValueError(f"API_HOST must be one of {LOOPBACK_HOSTS}, got: {host!r}")
    return host


def validate_port(value: str) -> int:
    """Return the port as an int if it is 1 to 65535; raise ValueError otherwise."""
    try:
        port = int(value)
    except ValueError:
        raise ValueError(f"API_PORT must be an integer, got: {value!r}") from None
    if not 1 <= port <= 65535:
        raise ValueError(f"API_PORT must be 1 to 65535, got: {port}")
    return port


API_HOST = validate_loopback_host(_get("API_HOST", "127.0.0.1"))
API_PORT = validate_port(_get("API_PORT", "8000"))
