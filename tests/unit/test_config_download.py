"""Download settings in config.py: official host by default, https only."""

import importlib
from contextlib import contextmanager
from pathlib import Path

import pytest

from taxi_mlops import config

NAMES = [
    "DOWNLOAD_BASE_URL",
    "DOWNLOAD_FILE_PATTERN",
    "PARTITIONS",
    "STAGING_DIR",
    "DATA_HASHES_PATH",
]


@contextmanager
def reloaded_config(monkeypatch, **env):
    """Reload config with a clean download environment, then restore it."""
    for name in NAMES:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    try:
        yield importlib.reload(config)
    finally:
        monkeypatch.undo()
        importlib.reload(config)


def test_download_defaults_are_the_official_https_host(monkeypatch):
    with reloaded_config(monkeypatch) as cfg:
        assert cfg.DOWNLOAD_BASE_URL.startswith(
            "https://d37ci6vzurychx.cloudfront.net/"
        )
        assert cfg.PARTITIONS == ("2024-01", "2024-02")
        assert cfg.DOWNLOAD_FILE_PATTERN.format(partition="2024-01") == (
            "green_tripdata_2024-01.parquet"
        )
        assert cfg.STAGING_DIR == cfg.REPO_ROOT / "data" / "raw"
        assert cfg.DATA_HASHES_PATH == cfg.REPO_ROOT / "data_hashes.json"
        assert isinstance(cfg.STAGING_DIR, Path)


@pytest.mark.parametrize(
    "url",
    [
        "http://d37ci6vzurychx.cloudfront.net/trip-data",
        "ftp://example.org/trip-data",
        "file:///tmp/trip-data",
        "//example.org/trip-data",
        "d37ci6vzurychx.cloudfront.net/trip-data",
        "https://",
        "",
    ],
)
def test_validate_https_url_refuses_anything_but_https(url):
    with pytest.raises(ValueError, match="https"):
        config.validate_https_url(url)


def test_validate_https_url_accepts_https():
    assert config.validate_https_url("https://example.org/trip-data").startswith(
        "https://"
    )


def test_environment_with_http_base_url_is_refused(monkeypatch):
    refused = pytest.raises(ValueError, match="https")
    bad_env = reloaded_config(
        monkeypatch, DOWNLOAD_BASE_URL="http://example.org/trip-data"
    )
    with refused, bad_env:
        pass
