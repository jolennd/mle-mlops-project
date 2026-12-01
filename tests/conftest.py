import os

import mlflow
import pytest

MLFLOW_ENV_NAMES = ("MLFLOW_TRACKING_URI", "MLFLOW_REGISTRY_URI")


def _unset_mlflow_settings(env):
    """Unset both MLflow settings, then put the two environment variables back."""
    mlflow.set_tracking_uri(None)
    mlflow.set_registry_uri(None)
    for name, value in env.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


@pytest.fixture(autouse=True)
def isolated_mlflow(request, tmp_path, monkeypatch):
    """Give each test its own MLflow store and clear any MLflow setting it leaves behind.

    The settings are unset before and after every test. Tests marked model read the
    real registry on purpose, so they keep the environment as it is.
    """
    env = {name: os.environ.get(name) for name in MLFLOW_ENV_NAMES}
    _unset_mlflow_settings(env)
    if request.node.get_closest_marker("model") is None:
        monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
        monkeypatch.delenv("MLFLOW_REGISTRY_URI", raising=False)
    yield
    _unset_mlflow_settings(env)


@pytest.fixture(scope="session")
def engine():
    """Test database engine. Needs sqlalchemy, so imports stay inside the fixture."""
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool

    url = os.environ.get("TEST_DB_CONN", "sqlite+pysqlite:///:memory:")
    kwargs = (
        {"poolclass": StaticPool, "connect_args": {"check_same_thread": False}}
        if url.startswith("sqlite")
        else {}
    )
    return create_engine(url, **kwargs)
