"""MLflow keeps process-wide tracking and registry settings. These tests make sure a
test, or a training call, never leaves them pointing at another store.

Every store here is a temporary sqlite file. Nothing in this file touches the real
registry or the committed lock file.
"""

import os
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest

from taxi_mlops import config

pytestmark = pytest.mark.integration

# Filled by the probe test and read by the reset test, which runs after the setter test.
SEEN: dict[str, str] = {}


def make_frame(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    distance = rng.uniform(0.5, 10, n)
    return pd.DataFrame(
        {
            "PULocationID": rng.integers(1, 6, n).astype(str),
            "DOLocationID": rng.integers(1, 6, n).astype(str),
            "trip_distance": distance,
            "duration": (seed + 2) * distance + rng.normal(0, 0.5, n),
        }
    )


def sqlite_uri(path: Path) -> str:
    return f"sqlite:///{path}"


def is_inside(uri: str, folder: Path) -> bool:
    """True for a sqlite store whose file sits inside the given folder."""
    if not uri.startswith("sqlite:///"):
        return False
    path = Path(uri.removeprefix("sqlite:///")).resolve()
    return folder.resolve() in path.parents


@pytest.fixture(scope="module", autouse=True)
def contain_mlflow_settings():
    """Put the MLflow settings back after this module, whatever the tests did to them."""
    tracking, registry = mlflow.get_tracking_uri(), mlflow.get_registry_uri()
    yield
    mlflow.set_tracking_uri(tracking)
    mlflow.set_registry_uri(registry)


def test_loader_reads_the_store_it_is_pointed_at(tmp_path, monkeypatch):
    from taxi_mlops.model import (
        load_production_model,
        log_and_register,
        read_lock,
        train_model,
        write_lock,
    )

    monkeypatch.chdir(tmp_path)
    store_x, store_y = sqlite_uri(tmp_path / "x.db"), sqlite_uri(tmp_path / "y.db")
    lock_x, lock_y = tmp_path / "lock_x.json", tmp_path / "lock_y.json"

    # Store Y holds one model. Its hash is pinned in lock Y.
    monkeypatch.setenv("MLFLOW_TRACKING_URI", store_y)
    monkeypatch.setattr(config, "MODEL_LOCK_PATH", lock_y)
    pipeline_y, metrics_y = train_model(make_frame(60, 0), make_frame(20, 1))
    log_and_register(pipeline_y, metrics_y, {"model": "linear"})
    write_lock()

    # Store X holds a different model under the same name and alias.
    monkeypatch.setenv("MLFLOW_TRACKING_URI", store_x)
    monkeypatch.setattr(config, "MODEL_LOCK_PATH", lock_x)
    pipeline_x, metrics_x = train_model(make_frame(60, 5), make_frame(20, 6))
    log_and_register(pipeline_x, metrics_x, {"model": "linear"})
    write_lock()
    assert read_lock()["sha256"] != json_sha(lock_y), "the two stores must differ"

    # Pointed at Y with Y's lock, the loader must read Y, not the store used last.
    monkeypatch.setenv("MLFLOW_TRACKING_URI", store_y)
    monkeypatch.setattr(config, "MODEL_LOCK_PATH", lock_y)
    _, sha = load_production_model()

    assert sha == json_sha(lock_y)


def json_sha(path: Path) -> str:
    import json

    return json.loads(path.read_text())["sha256"]


def test_log_and_register_restores_the_previous_uris(tmp_path, monkeypatch):
    from taxi_mlops.model import log_and_register, train_model

    monkeypatch.chdir(tmp_path)
    previous = sqlite_uri(tmp_path / "previous.db")
    mlflow.set_tracking_uri(previous)
    mlflow.set_registry_uri(previous)
    before = (mlflow.get_tracking_uri(), mlflow.get_registry_uri())

    monkeypatch.setenv("MLFLOW_TRACKING_URI", sqlite_uri(tmp_path / "other.db"))
    pipeline, metrics = train_model(make_frame(60, 0), make_frame(20, 1))
    log_and_register(pipeline, metrics, {"model": "linear"})

    assert (mlflow.get_tracking_uri(), mlflow.get_registry_uri()) == before


# The next three tests depend on running in this order: probe, setter, reset.
# MLflow also writes the two environment variables when its URIs are set, so the
# reset has to cover them too.


def effective_settings() -> dict[str, str | None]:
    return {
        "tracking": mlflow.get_tracking_uri(),
        "registry": mlflow.get_registry_uri(),
        "tracking_env": os.environ.get("MLFLOW_TRACKING_URI"),
        "registry_env": os.environ.get("MLFLOW_REGISTRY_URI"),
    }


def test_isolation_probe_sees_a_throwaway_store(tmp_path):
    SEEN.update(effective_settings())
    uri = os.environ.get("MLFLOW_TRACKING_URI")

    assert uri, "MLFLOW_TRACKING_URI is not set during the test"
    # The guard gives each test its own store inside the test's own folder, so a
    # store left over from an earlier test, or the real one, does not pass.
    assert is_inside(uri, tmp_path), "the test does not use its own throwaway store"


def test_isolation_setter_changes_both_uris(tmp_path):
    store = sqlite_uri(tmp_path / "setter.db")
    mlflow.set_tracking_uri(store)
    mlflow.set_registry_uri(store)

    assert mlflow.get_tracking_uri() == store
    assert mlflow.get_registry_uri() == store


def test_isolation_uris_are_reset_for_the_next_test():
    if not SEEN:
        pytest.skip("run after the probe and setter tests")

    assert effective_settings() == SEEN
